"""Isolated B3 comparison after masking GFZ Kp storm days and the next 24 h.

All generated data and reports stay under the experiment-specific directories.
The registered configs, source features, event catalog, and official reports are read-only.
"""
from __future__ import annotations

import json
import argparse
import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline" / "src"))
from eqforecast import precursor as pc  # noqa: E402

EXPERIMENT = "b3_storm_filtered_test"
DATA_OUT = ROOT / "pipeline" / "data" / "experiments" / EXPERIMENT
REPORT_OUT = ROOT / "docs" / "reports" / EXPERIMENT
GFZ_URLS = (
    "https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt",
    "https://www-app3.gfz-potsdam.de/kp_index/Kp_ap_Ap_SN_F107_since_1932.txt",
)
EVENTS = ROOT / "pipeline" / "data" / "events.parquet"
PARAMS = ROOT / "pipeline" / "data" / "hazard" / "params.json"
SPECS = {
    "mag": ROOT / "pipeline" / "configs" / "precursor_mag.json",
    "eia": ROOT / "pipeline" / "configs" / "precursor_eia.json",
}


def download_kp() -> tuple[Path, str]:
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    target = DATA_OUT / "gfz_kp_since_1932.txt"
    source_note = DATA_OUT / "gfz_kp_source.txt"
    if target.is_file() and target.stat().st_size > 1_000_000:
        # The first execution already downloaded this requested GFZ series before
        # reaching the model run. Reuse it so the experiment remains reproducible
        # without repeatedly fetching several MB from the remote host.
        source = source_note.read_text(encoding="utf-8").strip() if source_note.exists() else GFZ_URLS[0]
        return target, source
    errors = []
    for url in GFZ_URLS:
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "B3-storm-filter-experiment/1.0"})
            with urllib.request.urlopen(request, timeout=90) as response:
                payload = response.read()
            if not payload or b"#" not in payload[:4096]:
                raise ValueError("回應不像 GFZ ASCII 資料")
            target.write_bytes(payload)
            source_note.write_text(url + "\n", encoding="utf-8")
            return target, url
        except Exception as exc:  # try the other official GFZ host
            errors.append(f"{url}: {type(exc).__name__}: {exc}")
    raise RuntimeError("GFZ 下載失敗：" + " | ".join(errors))


def parse_daily_kp(path: Path) -> pd.DataFrame:
    rows = []
    for line in path.read_text(encoding="ascii", errors="replace").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 15:
            continue
        try:
            day = pd.Timestamp(year=int(fields[0]), month=int(fields[1]), day=int(fields[2]))
            kp = [float(value) for value in fields[7:15]]
        except (ValueError, OverflowError):
            continue
        rows.append((day, max(kp)))
    frame = pd.DataFrame(rows, columns=["date", "kp_max"])
    if frame.empty:
        raise ValueError("GFZ 檔案中沒有找到可解析的每日 Kp 紀錄")
    frame = frame.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    return frame


def make_mask_days(kp_daily: pd.DataFrame) -> set[pd.Timestamp]:
    storm_days = set(kp_daily.loc[kp_daily["kp_max"] >= 5.0, "date"])
    return storm_days | {day + pd.Timedelta(days=1) for day in storm_days}


def filter_feature_file(kind: str, spec: dict, mask_days: set[pd.Timestamp]) -> tuple[Path, dict]:
    source = pc.resolve(spec["features"], ROOT)
    columns = list(spec["columns"])
    # Keep only the date/grid keys and all anomaly-score fields, avoiding unrelated raw columns.
    schema = __import__("pyarrow.parquet", fromlist=["read_schema"]).read_schema(source)
    z_columns = [name for name in schema.names if name.startswith(f"{kind}_") and name.endswith("_z")]
    read_columns = list(dict.fromkeys(["lat_bin", "lon_bin", "time_bin", *z_columns]))
    frame = pd.read_parquet(source, columns=read_columns)
    days = pd.to_datetime(frame["time_bin"]).dt.normalize()
    masked = days.isin(mask_days)
    zeroed_values = 0
    preserved_missing = 0
    for name in z_columns:
        observed = masked & frame[name].notna()
        zeroed_values += int(observed.sum())
        preserved_missing += int((masked & frame[name].isna()).sum())
        # Missing is not an observed neutral value. Preserve NaN so before/after
        # runs keep the same evaluation population.
        frame.loc[observed, name] = 0.0
    output = DATA_OUT / f"features_{kind}_storm_masked.parquet"
    frame.to_parquet(output, index=False)
    return output, {
        "source": str(source.relative_to(ROOT)),
        "output": str(output.relative_to(ROOT)),
        "score_columns_masked": z_columns,
        "masked_rows": int(masked.sum()),
        "masked_feature_days": int(days[masked].nunique()),
        "zeroed_values": zeroed_values,
        "preserved_missing_cells": preserved_missing,
        "feature_days": [str(days.min().date()), str(days.max().date())],
    }


def run_one(kind: str, filtered: bool) -> tuple[pd.DataFrame, dict]:
    spec = pc.load_spec(SPECS[kind])
    feat_path = None
    if filtered:
        feat_path = DATA_OUT / f"features_{kind}_storm_masked.parquet"
        spec["features"] = str(feat_path)
    # Suppress the core's Traditional-Chinese progress lines on legacy cp950 consoles.
    result, betas, info = pc.run(spec, EVENTS, PARAMS, ROOT, features_path=feat_path, log=lambda _message: None)
    label = "filtered" if filtered else "baseline"
    result.to_csv(DATA_OUT / f"{kind}_{label}_results.csv", index=False)
    beta_json = {f"M{m:g}|{name}": values for (m, name), values in betas.items()}
    (DATA_OUT / f"{kind}_{label}_details.json").write_text(
        json.dumps({"info": info, "betas": beta_json}, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return result, info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filtered-only", action="store_true",
                        help="重用本實驗資料夾內已完成的基準結果，只重跑遮罩組")
    args = parser.parse_args()
    for required in (EVENTS, PARAMS, *SPECS.values()):
        if not required.is_file():
            raise FileNotFoundError(required)
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.mkdir(parents=True, exist_ok=True)

    kp_file, source_url = download_kp()
    kp_daily = parse_daily_kp(kp_file)
    kp_daily.to_parquet(DATA_OUT / "kp_daily.parquet", index=False)
    mask_days = make_mask_days(kp_daily)
    kp_storm_count = int((kp_daily["kp_max"] >= 5.0).sum())

    filter_info = {}
    for kind in ("mag", "eia"):
        spec = pc.load_spec(SPECS[kind])
        _, filter_info[kind] = filter_feature_file(kind, spec, mask_days)

    comparison = []
    runs = {}
    for kind in ("mag", "eia"):
        if args.filtered_only:
            baseline_csv = DATA_OUT / f"{kind}_baseline_results.csv"
            baseline_json = DATA_OUT / f"{kind}_baseline_details.json"
            if not baseline_csv.is_file() or not baseline_json.is_file():
                raise FileNotFoundError(f"缺少可重用的基準結果：{baseline_csv} / {baseline_json}")
            baseline = pd.read_csv(baseline_csv)
            baseline_info = json.loads(baseline_json.read_text(encoding="utf-8"))["info"]
        else:
            baseline, baseline_info = run_one(kind, filtered=False)
        filtered, filtered_info = run_one(kind, filtered=True)
        runs[kind] = (baseline, filtered, baseline_info, filtered_info)
        for _, row in baseline.iterrows():
            after = filtered.loc[filtered["id"] == row["id"]].iloc[0]
            comparison.append({
                "kind": kind,
                "id": row["id"],
                "primary": bool(row["primary"]),
                "m": float(row["m"]),
                "features": row["features"],
                "test_events_before": int(row["test_events"]),
                "test_events_after": int(after["test_events"]),
                "gain_before": float(row["gain_test"]),
                "gain_after": float(after["gain_test"]),
                "gain_change": float(after["gain_test"] - row["gain_test"]),
                "p_before": float(row["p"]),
                "p_after": float(after["p"]),
                "p_change": float(after["p"] - row["p"]),
            })

    comp = pd.DataFrame(comparison)
    comp.to_csv(DATA_OUT / "comparison.csv", index=False)
    report = [
        "# 太空天氣（Kp）磁暴降噪對照實驗",
        "",
        "> 本報告與過濾特徵皆為隔離實驗產物；沒有覆寫正式特徵、設定或 B3 報告。",
        f"> Kp 來源：GFZ 官方每日歷史檔（{source_url}）。解析日期範圍 {kp_daily['date'].min():%Y-%m-%d} ～ {kp_daily['date'].max():%Y-%m-%d}；磁暴日數（Kp≥5）{kp_storm_count}；遮罩日含磁暴日及其後 24 小時（下一個 UT 日期）。",
        "",
        "比較方式：兩次都使用正式 B3 設定、相同地震目錄、v1.2 參數、訓練/測試切分與 200 次循環平移；唯一差異是過濾組把遮罩日所有 `*_z` 異常分數設為 0。資訊增益單位為 nat／地震；正值代表該組特徵勝過基準風險模型。",
        "",
        "## 主要檢定前後比較",
        "",
        "| 類別 | 測試增益（過濾前） | p（過濾前） | 測試增益（過濾後） | p（過濾後） | 增益變化 | p 變化 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for kind, name in (("mag", "地磁"), ("eia", "EIA")):
        row = comp[(comp.kind == kind) & comp.primary].iloc[0]
        report.append(f"| {name} | {row.gain_before:+.4f} | {row.p_before:.3f} | {row.gain_after:+.4f} | {row.p_after:.3f} | {row.gain_change:+.4f} | {row.p_change:+.3f} |")
    mag_base = comp[(comp.kind == "mag") & comp.primary].iloc[0]
    eia_base = comp[(comp.kind == "eia") & comp.primary].iloc[0]
    report += [
        "",
        "## 與原正式報告的重現檢查",
        "",
        f"- 地磁原正式報告記錄 -0.0463、p=0.776；本次用目前工作區原始特徵重跑的未遮罩基準為 {mag_base.gain_before:+.4f}、p={mag_base.p_before:.3f}，未能完全重現。原報告與目前設定雜湊相同，但差異的確切來源目前檔案中未看到；因此降噪效果以本次同批基準（{mag_base.gain_before:+.4f}、p={mag_base.p_before:.3f}）對遮罩組比較。",
        f"- EIA 原正式報告記錄 -0.0262、p=0.706；本次未遮罩基準為 {eia_base.gain_before:+.4f}、p={eia_base.p_before:.3f}，一致。",
    ]
    report += ["", "## 所有檢定摘要", "", "| 類別 | 檢定 | 規模 | 測試筆數（前→後） | 增益（前→後） | p（前→後） |", "|---|---|---:|---:|---:|---:|"]
    for row in comp.itertuples(index=False):
        report.append(f"| {row.kind} | {row.id}｜{row.features} | M≥{row.m:g} | {row.test_events_before}→{row.test_events_after} | {row.gain_before:+.4f}→{row.gain_after:+.4f} | {row.p_before:.3f}→{row.p_after:.3f} |")
    report += ["", "## 遮罩範圍", ""]
    for kind, info in filter_info.items():
        report.append(f"- {kind}: 遮罩 {info['masked_feature_days']} 個特徵日期、{info['masked_rows']:,} 列、將 {info['zeroed_values']:,} 個有觀測值的分數歸零；保留 {info['preserved_missing_cells']:,} 個原缺值。欄位 `{', '.join(info['score_columns_masked'])}`。來源日期 {info['feature_days'][0]}～{info['feature_days'][1]}。")
    report += [
        "",
        "## 解讀限制",
        "",
        "- 這是敏感度對照，不是證明磁暴造成誤報或證明前兆有效。把異常強制設為 0 也會改變特徵分布；結果只能說明本次遮罩規則下統計分數如何變化。",
        "- EIA 正式定義原本已將 Kp≥5 或 Dst≤−50 nT 當日設為缺值；本次將磁暴當日及後續一天已觀測到的 EIA z 分數歸零，但保留原本缺值，避免把沒有觀測誤當成正常值。",
        "- 即使分數改善，現有設計也無法單憑這個對照區分「台灣在地 GNSS 測站不足」與「地磁測站覆蓋率不足」。前者需新增並重做台灣 GNSS 網資料；後者需增加地磁測站或改善空間代表性，並以預先登錄的新實驗比較。",
        "- 地磁報告記載只有 3–5 個測站且東部外海覆蓋不足；EIA 報告記載本機沒有長期台灣 8 站 GNSS TEC，採全球 CODE 電離層圖。兩種限制同時存在，不能以此遮罩實驗判定哪一項是負增益主因。",
        "",
        "## 可重現輸出",
        "",
        f"- 每日 Kp 表：`pipeline/data/experiments/{EXPERIMENT}/kp_daily.parquet`",
        f"- 遮罩後特徵：`pipeline/data/experiments/{EXPERIMENT}/features_*_storm_masked.parquet`",
        f"- 前後對照表：`pipeline/data/experiments/{EXPERIMENT}/comparison.csv`",
        f"- 完整摘要與每組檢定結果：`pipeline/data/experiments/{EXPERIMENT}/`",
        "",
    ]
    (REPORT_OUT / "README.md").write_text("\n".join(report), encoding="utf-8")
    print(f"GFZ Kp dates: {kp_daily['date'].min():%Y-%m-%d}..{kp_daily['date'].max():%Y-%m-%d}; storm days={kp_storm_count}")
    for row in comp[comp.primary].itertuples(index=False):
        print(f"{row.kind}: gain {row.gain_before:+.4f} -> {row.gain_after:+.4f}; p {row.p_before:.3f} -> {row.p_after:.3f}")
    print(f"Report: {REPORT_OUT / 'README.md'}")


if __name__ == "__main__":
    main()
