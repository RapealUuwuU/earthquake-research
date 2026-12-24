"""
build_clean_catalog.py：從 15 個 GDMS 原始 CSV 檔整併出乾淨、無缺漏的基準資料庫

輸出：pipeline/data/clean_gdms_1991_2026.parquet

科學清理規範（6 條）：
1. 網格範圍：19.5°N ~ 26.5°N, 119.0°E ~ 123.0°E（放寬至 123.0°E，不切斷花蓮外海地震）
2. 讀入全部 15 個 GDMS CSV（含 *_ml2.csv），不與 CWA XML 交集
3. 禁用 gap <= 110° 刪除規則（保留所有 gap 欄位，但不篩選）
4. 不做去群聚（保留所有主震與餘震）
5. 精準去重（跨檔重複：|dt| <= 2 秒、|dlon| <= 0.02°、|dlat| <= 0.02°、|dmag| <= 0.1）
6. 篩選：1991-01-01 ~ 2026-09-30，ml >= 3.0，統一 UTC 時間，輸出固定欄位
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("EQ_DATA_DIR", BASE_DIR))
GDMS_CSV_DIR = DATA_DIR / "earthquake_data" / "raw"
GDMS_ROOT_CSV = DATA_DIR / "earthquake_data"
OUTPUT_PATH = BASE_DIR / "pipeline" / "data" / "clean_gdms_1991_2026.parquet"

# 網格範圍（放寬至 123.0°E，不切斷花蓮外海地震）
REGION = {
    "lat_min": 19.5,
    "lat_max": 26.5,
    "lon_min": 119.0,
    "lon_max": 123.0,
}

# 時間與規模篩選
TIME_START = pd.Timestamp("1991-01-01")
TIME_END = pd.Timestamp("2026-09-30")
ML_MIN = 3.0

# 跨檔重複門檻（不誤刪餘震）
DT_MAX_S = 2.0
DLAT_MAX = 0.02
DLON_MAX = 0.02
DMAG_MAX = 0.1

# GDMS 原始檔案清單（15 檔）
GDMS_FILES = sorted(GDMS_CSV_DIR.glob("GDMS地震目錄_*.csv"))
GDMS_FILES += sorted(GDMS_ROOT_CSV.glob("GDMScatalog*.csv"))
assert len(GDMS_FILES) == 15, f"GDMS 原始 CSV 檔數量不對：{len(GDMS_FILES)}，應為 15"


def parse_gdms_csv(path: Path) -> pd.DataFrame:
    """解析單一 GDMS CSV（時間為 UTC），只取台灣區域內的事件，保留所有欄位（含 gap）"""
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
        df["OriginTime"] = df["OriginTime"].str.replace(r"\+\d{2}:\d{2}$", "", regex=True)
        df["OriginTime"] = pd.to_datetime(df["OriginTime"], errors="coerce")
        df["time"] = df["OriginTime"].dt.tz_localize(None) if df["OriginTime"].dt.tz is not None else df["OriginTime"]
    
    # 篩選台灣區域（放寬至 1991-2026 的標準）
    df = df[
        (df["lat"].between(REGION["lat_min"], REGION["lat_max"])) &
        (df["lon"].between(REGION["lon_min"], REGION["lon_max"]))
    ]
    
    # 優先保留 event_id（GDMS 沒有時給空值）
    if "event_id" not in df.columns:
        df["event_id"] = None
    
    # 標準化欄位（只取必要欄位）
    cols_to_keep = ["event_id", "time", "lat", "lon", "depth", "ml"]
    available_cols = [c for c in cols_to_keep if c in df.columns]
    df = df[available_cols].copy()
    df = df.dropna(subset=["time", "lat", "lon", "ml"])
    
    return df


def dedup_cross_files(df: pd.DataFrame) -> pd.DataFrame:
    """
    跨檔重複事件去重：
    條件：|dt| <= 2 秒、|dlat| <= 0.02°、|dlon| <= 0.02°、|dmag| <= 0.1
    優先保留「來源較新」的事件（按時間倒序，取最早的一筆）
    """
    if len(df) == 0:
        return df
    
    # 複製 DataFrame 並排序（時間倒序，這樣會優先保留較新的事件）
    df_sorted = df.sort_values("time", ascending=False).reset_index(drop=True)
    
    # 轉換成 numpy array 以加速比較
    times = df_sorted["time"].to_numpy()
    lats = df_sorted["lat"].to_numpy()
    lons = df_sorted["lon"].to_numpy()
    mags = df_sorted["ml"].to_numpy()
    n = len(df_sorted)
    
    # 記錄要保留的事件索引
    keep = np.ones(n, dtype=bool)
    
    # 比對每一筆事件與後面的所有事件
    for i in range(n):
        if not keep[i]:
            continue
        # 計算與後面所有事件的距離與時間差
        dt_s = (times[i] - times[i+1:]) / np.timedelta64(1, 's')
        dlat = np.abs(lats[i] - lats[i+1:])
        dlon = np.abs(lons[i] - lons[i+1:])
        dmag = np.abs(mags[i] - mags[i+1:])
        
        # 找出重複事件（滿足所有條件）
        is_dup = (np.abs(dt_s) <= DT_MAX_S) & (dlat <= DLAT_MAX) & (dlon <= DLON_MAX) & (dmag <= DMAG_MAX)
        
        # 標記重複事件為不保留
        keep[i+1:] &= ~is_dup
    
    return df_sorted[keep].sort_values("time").reset_index(drop=True)


def main():
    print("=" * 80)
    print("GDMS 原始目錄整併：建立 clean_gdms_1991_2026.parquet")
    print("=" * 80)
    print(f"資料目錄：{DATA_DIR}")
    print(f"GDMS 原始 CSV 檔：{len(GDMS_FILES)} 檔")
    print(f"輸出檔案：{OUTPUT_PATH}")
    print(f"網格範圍：lat {REGION['lat_min']}° ~ {REGION['lat_max']}°, lon {REGION['lon_min']}° ~ {REGION['lon_max']}°")
    print(f"時間篩選：{TIME_START} ~ {TIME_END}")
    print(f"規模篩選：ml >= {ML_MIN}")
    print(f"跨檔重複門檻：|dt| <= {DT_MAX_S} 秒, |dlat| <= {DLAT_MAX}°, |dlon| <= {DLON_MAX}°, |dmag| <= {DMAG_MAX}")
    print("-" * 80)
    
    # 1. 讀取全部 GDMS 原始 CSV
    print("Step 1: 讀取全部 GDMS 原始 CSV（共 15 檔）")
    gdms_parts = []
    for f in GDMS_FILES:
        df = parse_gdms_csv(f)
        df["source_file"] = f.name
        gdms_parts.append(df)
        print(f"  {f.name}: {len(df):>6,} 筆（台灣區域內）")
    gdms_all = pd.concat(gdms_parts, ignore_index=True)
    print(f"  合計：{len(gdms_all):,} 筆（未去重）")
    print("-" * 80)
    
    # 2. 篩選時間與規模
    print("Step 2: 篩選時間與規模")
    gdms_all["time"] = pd.to_datetime(gdms_all["time"])
    gdms_all = gdms_all[(gdms_all["time"] >= TIME_START) & (gdms_all["time"] <= TIME_END)]
    gdms_all = gdms_all[gdms_all["ml"] >= ML_MIN]
    print(f"  篩選 {TIME_START} ~ {TIME_END}, ml >= {ML_MIN}：{len(gdms_all):,} 筆")
    print("-" * 80)
    
    # 3. 跨檔重複事件去重（不誤刪餘震）
    print("Step 3: 跨檔重複事件去重（|dt| <= 2 秒, |dlat| <= 0.02°, |dlon| <= 0.02°, |dmag| <= 0.1）")
    gdms_dedup = dedup_cross_files(gdms_all)
    dup_removed = len(gdms_all) - len(gdms_dedup)
    print(f"  去重前：{len(gdms_all):,} 筆")
    print(f"  去重後：{len(gdms_dedup):,} 筆")
    print(f"  移除重複：{dup_removed:,} 筆")
    print("-" * 80)
    
    # 4. 輸出
    print("Step 4: 輸出 clean_gdms_1991_2026.parquet")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    # 輸出統一欄位（只取必要欄位）
    output_cols = ["event_id", "time", "lat", "lon", "depth", "ml"]
    df_out = gdms_dedup[output_cols].copy()
    df_out["time"] = pd.to_datetime(df_out["time"]).dt.tz_localize(None)  # 確保無時區
    df_out = df_out.sort_values("time").reset_index(drop=True)
    df_out.to_parquet(OUTPUT_PATH, index=False)
    
    print(f"  輸出完成：{len(df_out):,} 筆")
    print(f"  欄位：{', '.join(output_cols)}")
    print("-" * 80)
    
    # 5. 印出統計資訊
    print("Step 5: 統計資訊")
    print(f"乾淨目錄 clean_gdms_1991_2026.parquet 總筆數：{len(df_out):,}")
    print(f"  ml >= 3.5 的事件總數：{int((df_out['ml'] >= 3.5).sum()):,}")
    print(f"  ml >= 4.5 的事件總數：{int((df_out['ml'] >= 4.5).sum()):,}")
    print("-" * 80)
    
    # 大地震年份統計
    print("大地震年份事件數（確認餘震都有完整保留下來）：")
    df_out["year"] = df_out["time"].dt.year
    major_years = [1999, 2016, 2018, 2022, 2024]
    for y in major_years:
        n = int((df_out["year"] == y).sum())
        print(f"  {y} 年：{n:,} 筆")
    print("=" * 80)
    
    print(f"完成！輸出檔案：{OUTPUT_PATH}")


if __name__ == "__main__":
    main()
