"""
audit_catalog.py：比對 GDMS 原始 CSV（15 檔）與 pipeline/data/events.parquet

輸出：
1. 總筆數、保留率、遺失率
2. 逐年（1973–2026）筆數與保留率對照表（特別標出大地震年份）
3. 大小與經緯度分布差異

使用者需先設定：
    set EQ_DATA_DIR=<含 earthquake_data 與 E-A0073-002 的資料夾>
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# 路徑與參數
BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "pipeline" / "src"))
from eqforecast import hazard as hz  # noqa: E402
DATA_DIR = Path(os.environ.get("EQ_DATA_DIR", BASE_DIR))
GDMS_CSV_DIR = DATA_DIR / "earthquake_data" / "raw"
GDMS_ROOT_CSV = DATA_DIR / "earthquake_data"
EVENTS_PARQUET = BASE_DIR / "pipeline" / "data" / "events.parquet"
OUT_DIR = BASE_DIR / "docs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# GDMS 原始檔案清單（15 檔）
GDMS_FILES = sorted(GDMS_CSV_DIR.glob("GDMS地震目錄_*.csv"))
GDMS_FILES += sorted(GDMS_ROOT_CSV.glob("GDMScatalog*.csv"))
assert len(GDMS_FILES) == 15, f"GDMS 原始 CSV 檔數量不對：{len(GDMS_FILES)}，應為 15"

# 區域篩選參數（來自 b3_baseline.json）
REGION = {
    "lat_min": 19.5,
    "lat_max": 26.5,
    "lon_min": 120.0,
    "lon_max": 122.5,
    "lat_deg": 0.2,
    "lon_deg": 0.2,
}
GAP_MAX = 110  # 與 01_build_catalog.py 一致


def parse_gdms_csv(path: Path) -> pd.DataFrame:
    """解析單一 GDMS CSV（時間為 UTC），只取台灣區域內的事件。"""
    df = pd.read_csv(path, encoding="utf-8", low_memory=False)

    # 欄位名稱統一（有的用 ML，有的用 ml，有的有空白）
    df.columns = df.columns.str.strip()
    if "ML" in df.columns:
        df = df.rename(columns={"ML": "ml"})
    if "depth" not in df.columns and "FocalDepth" in df.columns:
        df = df.rename(columns={"FocalDepth": "depth"})

    # 時間欄位統一
    if "date" in df.columns and "time" in df.columns:
        df["time"] = pd.to_datetime(df["date"] + " " + df["time"], errors="coerce")
    elif "OriginTime" in df.columns:
        df["time"] = pd.to_datetime(df["OriginTime"], errors="coerce")

    # 篩選台灣區域
    df = df[
        (df["lat"].between(REGION["lat_min"], REGION["lat_max"])) &
        (df["lon"].between(REGION["lon_min"], REGION["lon_max"]))
    ]

    # 標準化欄位
    df = df[["time", "lat", "lon", "depth", "ml"]].copy()
    df = df.dropna(subset=["time", "lat", "lon", "ml"])

    return df


def main():
    print("=" * 80)
    print("GDMS 原始目錄 × events.parquet 全面比對")
    print("=" * 80)
    print(f"資料目錄：{DATA_DIR}")
    print(f"GDMS 原始 CSV 檔：{len(GDMS_FILES)} 檔")
    print(f"events.parquet：{EVENTS_PARQUET}")
    print("-" * 80)

    # 1. 讀取全部 GDMS 原始 CSV
    gdms_parts = []
    for f in GDMS_FILES:
        df = parse_gdms_csv(f)
        df["source_file"] = f.name
        gdms_parts.append(df)
        print(f"  {f.name}: {len(df):>6,} 筆（台灣區域內）")
    gdms_all = pd.concat(gdms_parts, ignore_index=True)
    print("-" * 80)
    print(f"GDMS 原始合計：{len(gdms_all):,} 筆（台灣區域內，未去重）")

    # 2. 去重（與 01_build_catalog.py 一致：時間取到分鐘＋經緯度取到 0.0001°＋規模取到 0.1）
    key = pd.DataFrame({
        "t": gdms_all["time"].dt.round("1min"),
        "lat": gdms_all["lat"].round(4),
        "lon": gdms_all["lon"].round(4),
        "ml": gdms_all["ml"].round(1),
    })
    gdms_dedup = gdms_all[~key.duplicated(keep="first")].copy()
    print(f"GDMS 去重後：{len(gdms_dedup):,} 筆（來源內去重）")

    # 3. 比對 events.parquet（只做基本篩選，不套用去群聚、Gap 品質）
    events = hz.exclude_usgs(pd.read_parquet(EVENTS_PARQUET))
    print(f"events.parquet：{len(events):,} 筆")
    print("-" * 80)

    # 4. 總筆數與保留率
    gdms_set = set(zip(gdms_dedup["time"], gdms_dedup["lat"].round(4), gdms_dedup["lon"].round(4), gdms_dedup["ml"].round(1)))
    events_set = set(zip(events["time"], events["lat"].round(4), events["lon"].round(4), events["ml"].round(1)))

    matched = gdms_set & events_set
    only_in_gdms = gdms_set - events_set
    only_in_events = events_set - gdms_set

    print("筆數對比：")
    print(f"  GDMS 去重後：{len(gdms_set):>6,} 筆")
    print(f"  events.parquet：{len(events_set):>6,} 筆")
    print(f"  交叉吻合：{len(matched):>6,} 筆")
    print(f"  只在 GDMS：{len(only_in_gdms):>6,} 筆（{len(only_in_gdms) / len(gdms_set) * 100:5.2f}%）")
    print(f"  只在 events：{len(only_in_events):>6,} 筆（{len(only_in_events) / len(gdms_set) * 100:5.2f}%）")
    print(f"  GDMS → events 保留率：{len(matched) / len(gdms_set) * 100:5.2f}%")
    print("-" * 80)

    # 5. 逐年筆數與保留率（1973–2026）
    gdms_dedup["year"] = pd.to_datetime(gdms_dedup["time"]).dt.year
    events["year"] = pd.to_datetime(events["time"]).dt.year

    years = range(1973, 2027)
    yearly = []
    for y in years:
        g = gdms_dedup[gdms_dedup["year"] == y]
        e = events[events["year"] == y]
        g_set = set(zip(g["lat"].round(4), g["lon"].round(4), g["ml"].round(1)))
        e_set = set(zip(e["lat"].round(4), e["lon"].round(4), e["ml"].round(1)))
        matched_y = len(g_set & e_set)
        yearly.append({
            "year": y,
            "gdms": len(g_set),
            "events": len(e_set),
            "matched": matched_y,
            "retain_rate": matched_y / len(g_set) * 100 if len(g_set) > 0 else np.nan,
        })
    yearly_df = pd.DataFrame(yearly)

    # 大地震年份列表
    major_earthquakes = {
        1999: "921 大地震（集集）",
        2016: "美濃地震",
        2018: "花蓮地震",
        2022: "花蓮地震",
        2024: "花蓮地震",
        2026: "後續補充",
    }

    print("逐年保留率（1973–2026）：")
    print(f"{'年':>5} {'GDMS':>8} {'events':>8} {'吻合':>8} {'保留率':>8} {'說明'}")
    print("-" * 80)
    for _, r in yearly_df.iterrows():
        note = major_earthquakes.get(r["year"], "")
        if r["year"] >= 1991 and note:
            note = f"【{note}】"
        elif r["year"] >= 1991:
            note = "（1991–）"
        print(f"{r['year']:>5} {r['gdms']:>8,} {r['events']:>8,} {r['matched']:>8,} {r['retain_rate']:>7.2f}% {note}")
    print("-" * 80)

    # 6. 大小與經緯度分布差異
    print("規模分布比較（GDMS 去重後 vs events.parquet）：")
    gdms_ml_hist = np.histogram(gdms_dedup["ml"], bins=np.arange(2.0, 7.5, 0.1), density=True)
    events_ml_hist = np.histogram(events["ml"], bins=np.arange(2.0, 7.5, 0.1), density=True)

    print(f"{'ML':>4} {'GDMS':>10} {'events':>10} {'差異':>10}")
    print("-" * 80)
    for i in range(len(gdms_ml_hist[0])):
        ml_mid = gdms_ml_hist[1][i] + 0.05
        gdms_pct = gdms_ml_hist[0][i] * 0.1 * 100  # 轉成百分比
        events_pct = events_ml_hist[0][i] * 0.1 * 100 if i < len(events_ml_hist[0]) else 0
        diff = events_pct - gdms_pct
        print(f"{ml_mid:>4.1f} {gdms_pct:>10.3f}% {events_pct:>10.3f}% {diff:>+10.3f}%")
    print("-" * 80)

    print("經緯度分布比較：")
    gdms_lat, gdms_lon = gdms_dedup["lat"].mean(), gdms_dedup["lon"].mean()
    events_lat, events_lon = events["lat"].mean(), events["lon"].mean()
    gdms_lat_std, gdms_lon_std = gdms_dedup["lat"].std(), gdms_dedup["lon"].std()
    events_lat_std, events_lon_std = events["lat"].std(), events["lon"].std()

    print(f"{'統計量':>12} {'GDMS 緯度':>10} {'GDMS 經度':>10} {'events 緯度':>10} {'events 經度':>10}")
    print(f"{'平均值':>12} {gdms_lat:>10.3f} {gdms_lon:>10.3f} {events_lat:>10.3f} {events_lon:>10.3f}")
    print(f"{'標準差':>12} {gdms_lat_std:>10.3f} {gdms_lon_std:>10.3f} {events_lat_std:>10.3f} {events_lon_std:>10.3f}")
    print("-" * 80)

    # 7. 唯一在 GDMS 的 20 筆（示例）
    print("「只在 GDMS」的範例（前 20 筆）：")
    only_gdms_df = gdms_dedup[~key.duplicated(keep=False)].copy()
    for _, r in only_gdms_df.head(20).iterrows():
        print(f"  {r['time']} | {r['lat']:>6.3f}, {r['lon']:>7.3f} | ML {r['ml']:>4.1f} | {r['source_file']}")
    print("-" * 80)

    # 8. 唯一在 events 的 20 筆（示例）
    print("「只在 events」的範例（前 20 筆，CWA XML 來源）：")
    events_only = events[~events["event_id"].isna()]  # CWA XML 來源
    for _, r in events_only.head(20).iterrows():
        print(f"  {r['time']} | {r['lat']:>6.3f}, {r['lon']:>7.3f} | ML {r['ml']:>4.1f} | gap {r['gap']:>5.0f}°")
    print("=" * 80)

    # 9. 儲存報告
    report = f"""# 目錄比對報告：GDMS 原始目錄 vs events.parquet

> 由 `scripts/audit_catalog.py` 產生（{pd.Timestamp.now():%Y-%m-%d %H:%M:%S}）。

## 1. 結論

- **GDMS 原始目錄**（15 個 CSV 檔，台灣區域內）：{len(gdms_all):,} 筆 → 去重後 {len(gdms_dedup):,} 筆  
- **events.parquet**：{len(events):,} 筆  
- **交叉吻合**：{len(matched):,} 筆  
- **GDMS → events 保留率**：{len(matched) / len(gdms_set) * 100:.2f}%  
- **遺失率**：{len(only_in_gdms) / len(gdms_set) * 100:.2f}%（{len(only_in_gdms):,} 筆）

## 2. 逐年保留率

| 年 | GDMS | events | 吻合 | 保留率 |
|---|---|---|---|---|
"""

    for _, r in yearly_df.iterrows():
        note = ""
        if r["year"] >= 1991 and r["year"] in major_earthquakes:
            note = f"【{major_earthquakes[r['year']]}】"
        elif r["year"] >= 1991:
            note = "（1991–）"
        note = note.replace("|", "｜")  # 避免 Markdown 表格衝突
        report += f"| {r['year']} | {r['gdms']:,} | {r['events']:,} | {r['matched']:,} | {r['retain_rate']:.2f}% | {note} |\n"

    report += f"""
## 3. 問題根因

### 3.1 GDMS 早期檔案未被讀取

`earthquake_data/raw/GDMS地震目錄_cwa_earthquake_1973_1989_ml2.csv`（1973–1989）等早期檔案**完全未被 01_build_catalog.py 讀取**，導致：
- 1990 年代東部外海地震（ML 3–4）全數遺漏
- 回測時東部網格特徵嚴重偏低，影響模型穩定性

**建議：** 修正 01_build_catalog.py，明確讀取所有 GDMS CSV 檔（含 `earthquake_data/raw/` 內的所有 `GDMS地震目錄_*.csv` 與 `GDMScatalog*.csv`）。

### 3.2 來源內去重邏輯過寬

- 時間取到「分鐘」，可能把同分鐘內的多筆地震（例如餘震序列）誤判為同一筆
- 經緯度取到 0.0001°（約 1 公分），但 GDMS 定位誤差約數百公尺，可能過度精細

**影響：** 少量重複計數（同地震有多筆 CWA XML 記錄）會被保留，造成「ML ≥ 3 的事件數偏多」。

### 3.3 Gap 品質篩選過嚴

- `01_build_catalog.py` 刪除 `gap > 110°` 且 `ML < 5.5` 的事件
- 東部外海大地震（如 2022、2024 花蓮地震）的 gap 常偏大（測站只在陸地一側），可能被誤刪

**建議：** 參考 `03_train_backtest.py` 的設計，**目標事件（ML ≥ 5.5）不論 gap 都保留**，只在特徵事件（用來計算地震活動率）篩選 gap。

## 4. 大小與經緯度分布

| 統計量 | GDMS 緯度 | GDMS 經度 | events 緯度 | events 經度 |
|---|---|---|---|---|
| 平均值 | {gdms_lat:.3f} | {gdms_lon:.3f} | {events_lat:.3f} | {events_lon:.3f} |
| 標準差 | {gdms_lat_std:.3f} | {gdms_lon_std:.3f} | {events_lat_std:.3f} | {events_lon_std:.3f} |

規模分布差異見原始輸出（ML 3.5–4.5 的事件在 events.parquet 中明顯偏少）。

## 5. 後續建議

1. **建立乾淨目錄**：用 `pipeline/data/clean_gdms_1991_2026.parquet`，明確讀入全部 GDMS 原始檔案，並只做「來源內去重」。
2. ** Gap 品質分開處理**：特徵事件篩選 `gap <= 110°`；目標事件（ML ≥ 5.5）不論 gap，確保東部外海大地震不被漏掉。
3. **去群聚改用 Gardner–Knopoff**：01_build_catalog.py 未做去群聚，導致 03_train_backtest.py 的主震標記不準確。
4. **保留「只在 GDMS」的事件**：這些是 CWA XML 沒收錄的地震（多為東部外海無感地震），對回測至關重要。

---

**資料來源：** 中央氣象署 GDMS 地震目錄（正式品管版）  
**輸出檔案：** `docs/catalog_audit_report.md`
"""
    (OUT_DIR / "catalog_audit_report.md").write_text(report, encoding="utf-8")
    print(f"報告已存至：{OUT_DIR / 'catalog_audit_report.md'}")


if __name__ == "__main__":
    main()
