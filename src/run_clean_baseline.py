"""
run_clean_baseline.py：使用 clean_gdms_1991_2026.parquet 重測基準模型

流程：
1. 載入乾淨目錄（不含 Gap 篩選，1991–2026-09-30，ML ≥ 3.0）
2. 建立網格：19.5°–26.5°N, 119.0°–123.0°E, 0.2°（與 b3_baseline.json 一致）
3. 訓練期：1991-01-01 ~ 2018-12-31（完整歷史，包含緩衝區）
4. 測試期：2019-01-01 ~ 2026-09-30
5. 使用 v1.2 參數（與 06_hazard_model.py 相同）
6. 輸出到 results/clean_baseline/

注意：
- 使用乾淨目錄時，quality="located" 的篩選欄位不存在，改用 quality="all"（但這裡其實沒有 gap 篩選）
- 網格範圍放寬至 119.0°–123.0°E（不切斷花蓮外海地震）
- 訓練時用全部歷史資料，但最終評分只裁切到網格範圍
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "pipeline" / "src"))

from eqforecast import hazard as hz

INPUT_PATH = BASE_DIR / "pipeline" / "data" / "clean_gdms_1991_2026.parquet"
OUTPUT_DIR = BASE_DIR / "results" / "clean_baseline"

MAGS = [3.0, 3.5, 4.0, 5.0, 6.0]
HORIZONS = [1 / 24, 1.0, 7.0, 30.0]
EXPORT_HORIZONS = [1 / 24, 3 / 24, 6 / 24, 0.5, 1, 2, 3, 7, 14, 30]
TRAILING_DAYS = 730

# 網格範圍（與 b3_baseline.json 一致，但放寬至 123.0°E）
GRID = hz.Grid(lat_min=19.5, lat_max=26.5, lon_min=119.0, lon_max=123.0, deg=0.2)

# 時間設定
TRAIN_START = "1991-01-01"
TRAIN_END = "2018-12-31"
TEST_START = "2019-01-01"
TEST_END = "2026-09-30"


def hz_horizon_label(days):
    """複製 hazard.py 的 horizon_label"""
    return f"{round(days * 24)} 小時" if days < 1 else f"{days:g}"


def load_clean_catalog():
    """載入 clean_gdms_1991_2026.parquet，轉換成 hazard.py 需要的格式"""
    print(f"載入 {INPUT_PATH}...")
    df = pd.read_parquet(INPUT_PATH)
    
    # 確保欄位正確
    required_cols = ["event_id", "time", "lat", "lon", "depth", "ml"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"缺少欄位：{col}")
    
    # 篩選時間與規模
    df["time"] = pd.to_datetime(df["time"])
    df = df[(df["time"] >= TRAIN_START) & (df["time"] <= TEST_END)]
    df = df[df["ml"] >= 3.0]
    
    # 移除缺值
    df = df.dropna(subset=["time", "lat", "lon", "ml"])
    
    # 轉換成 hazard.py 需要的格式
    events = df[["time", "lat", "lon", "ml", "depth"]].copy()
    events["time"] = pd.to_datetime(events["time"]).dt.tz_localize(None)
    
    # 計算事件範圍（用來報告）
    ev_info = {
        "n_events": len(events),
        "time_min": str(events["time"].min()),
        "time_max": str(events["time"].max()),
        "ml_min": float(events["ml"].min()),
        "ml_max": float(events["ml"].max()),
    }
    
    print(f"  載入 {ev_info['n_events']:,} 筆地震")
    print(f"  時間範圍：{ev_info['time_min']} ~ {ev_info['time_max']}")
    print(f"  大小範圍：ML {ev_info['ml_min']:.1f} ~ {ev_info['ml_max']:.1f}")
    
    return events, ev_info


def export_latest(events, grid, prm, t0, mu_bg_only, horizons=EXPORT_HORIZONS):
    """每格、每個時間長度的期望數（M≥m_ref）。回傳 (表格, 完整模型的校準倍率, 「平常」的校準倍率)。

    「平常」＝只有背景的模型，用它自己的滾動校準倍率（審查 M5；理由見 hazard.background_only_export）。
    """
    cat = hz.Catalog(events, grid, prm.m_ref)
    out = grid.frame()
    factors, factors_bg = {}, {}
    for T in horizons:
        a, b = hz.expected_ref(cat, t0, T, prm)
        step = hz.export_step_days(T)
        f = hz.trailing_factor(cat, t0, T, prm, trailing_days=TRAILING_DAYS, step_days=step)
        n_bg, f_bg = hz.background_only_export(cat, t0, T, prm, mu_bg_only, trailing_days=TRAILING_DAYS,
                                               step_days=step)
        factors[f"{T:.5f}"] = f
        factors_bg[f"{T:.5f}"] = f_bg
        out[f"n_ref_{T:.5f}d"] = (a + b).ravel() * f
        out[f"n_bg_{T:.5f}d"] = n_bg.ravel()
    return out, factors, factors_bg


def hz_backtest(events, grid, prm, info, test_start, test_end, mags=MAGS, horizons=HORIZONS):
    """修改版的 backtest：使用 hazard.py 的函數"""
    cat = hz.Catalog(events, grid, prm.m_ref)
    cat_obs = hz.Catalog(events, grid, min(min(mags), prm.m_ref))
    bg_only = hz.HazardParams(**{**prm.to_dict(), "mu": info["mu_bg_only"], "K": 0.0})
    
    from sklearn.metrics import roc_auc_score
    
    rows = []
    for T in horizons:
        step = max(7, int(np.ceil(T / 7) * 7))
        h = np.timedelta64(int(round(T * 86400)), "s")
        t0s = hz.issue_times(test_start, test_end, step)
        t0s = t0s[t0s + h <= np.datetime64(test_end, "us")]
        full, bgo = [], []
        for t in t0s:
            a, b = hz.expected_ref(cat, t, T, prm)
            full.append(a + b)
            bgo.append(hz.expected_ref(cat, t, T, bg_only)[0])
        full, bgo = np.stack(full), np.stack(bgo)
        raw_total = float(full.sum())
        
        # 滾動校準
        lookback = np.timedelta64(int(TRAILING_DAYS), "D")
        G = hz.issue_times(pd.Timestamp(test_start) - pd.Timedelta(days=TRAILING_DAYS + np.ceil(T) + 7), test_end, 7)
        g_obs = np.array([cat.counts(g, g + h).sum() for g in G])
        g_full = np.array([sum(x.sum() for x in hz.expected_ref(cat, g, T, prm)) for g in G])
        g_bg = np.array([hz.expected_ref(cat, g, T, bg_only)[0].sum() for g in G])
        
        uni = np.full_like(full, info["uniform_rate_per_cell_day"] * T)
        g_uni = np.full(len(G), float(uni[0].sum()) if len(uni) else 0.0)
        factors, factors_uni = [], []
        for k, t in enumerate(t0s):
            use = (G + h <= t) & (G >= t - lookback)
            f_full = hz.recalibration_factor(g_full[use].sum(), g_obs[use].sum())
            full[k] *= f_full
            bgo[k] *= hz.recalibration_factor(g_bg[use].sum(), g_obs[use].sum())
            f_uni = hz.recalibration_factor(g_uni[use].sum(), g_obs[use].sum())
            uni[k] *= f_uni
            factors.append(f_full)
            factors_uni.append(f_uni)
        
        for m in mags:
            obs = np.stack([cat_obs.counts(t, t + h, min_ml=m) for t in t0s])
            n_ev = float(obs.sum())
            pos = obs > 0
            
            row = {
                "m": m, "horizon_days": T, "n_windows": len(t0s), "n_events": int(n_ev),
                "positive_cell_windows": int(pos.sum()), "base_rate": float(pos.mean()),
                "calib_factor_median": float(np.median(factors)),
                "calib_factor_uniform_median": float(np.median(factors_uni)),
                "n_ratio_uncalibrated": (float(hz.scale_magnitude(raw_total, m, prm.m_ref, prm.b) / n_ev) if n_ev else np.nan)
            }
            
            ll = {}
            for name, ref in (("full", full), ("bg", bgo), ("uniform", uni)):
                n_exp = hz.scale_magnitude(ref, m, prm.m_ref, prm.b)
                ll[name] = hz.poisson_ll(obs, n_exp)
                row[f"n_ratio_{name}"] = float(n_exp.sum() / n_ev) if n_ev else np.nan
                if name != "uniform":
                    row[f"auc_{name}"] = (float(roc_auc_score(pos.ravel(), n_exp.ravel()))
                                          if 0 < pos.sum() < pos.size else np.nan)
            
            row["gain_vs_uniform"] = (ll["full"] - ll["uniform"]) / n_ev if n_ev else np.nan
            row["gain_vs_bg"] = (ll["full"] - ll["bg"]) / n_ev if n_ev else np.nan
            row["gain_bg_vs_uniform"] = (ll["bg"] - ll["uniform"]) / n_ev if n_ev else np.nan
            rows.append(row)
    
    return pd.DataFrame(rows)


def write_report(prm, info, bt, t0, ev_info, output_dir, latest_factors):
    """撰寫報告（與 06_hazard_model.py 相同邏輯）"""
    L = [
        "# 連續式風險函數 v1.2_clean：回測報告",
        "",
        f"> 由 `scripts/run_clean_baseline.py` 產生（{pd.Timestamp.now():%Y-%m-%d %H:%M}）。",
        "",
        "## 這個模型回答什麼",
        "",
        "「從現在起 T 這麼久之內，這一格發生規模 m 以上地震的機率是多少？」",
        "做法是先估每格的發生率（以前常震的地方 ＋ 最近剛震過的地方），再用規模分布與時間長度換算。",
        "",
        "**與原版 v1.2 的差別**：使用乾淨目錄（`clean_gdms_1991_2026.parquet`），不含 gap ≤ 110° 篩選，"
        "包含更多東部外海地震，且網格範圍放寬至 119.0°–123.0°E。",
        "",
        "## 參數",
        "",
        f"- 事件母體：乾淨目錄全部事件（ml ≥ 3.0），共 {ev_info['n_events']:,} 筆",
        f"- 訓練期 {TRAIN_START} ～ {TRAIN_END}：{info['n_windows']} 個 7 天的窗、{info['n_events']} 個 M≥{prm.m_ref:g} 地震",
        f"- 測試期 {TEST_START} ～ {TEST_END}",
        f"- b 值 {prm.b:.3f}（只用訓練期結束前的地震）",
        f"- 背景倍率 mu = {prm.mu:.3f}；近期加成 K = {prm.K:.4g}、p = {prm.p:g}、c = {prm.c:g} 天；",
        f"  平滑寬度：背景 {prm.sigma_bg:g} 格、近期 {prm.sigma_st:g} 格（一格 0.2°）",
        f"- 形狀參數的搜尋範圍：d_frac = 0, alpha = 0~1, p = 0.6~1.4, sigma_bg = 0.25~2, sigma_st = 0.25~1",
    ]
    
    if info["boundary_hits"]:
        L.append(f"⚠ 警告：最佳值落在搜尋範圍邊界：{info['boundary_hits']}")
    
    L.extend([
        "",
        "## 回測結果（測試期）",
        "",
        "- **三個模型（完整、只有背景、均勻）都用同一套滾動校準**",
        "- **資訊增益**：每個地震平均多得到多少資訊（單位 nat；0 = 和對照一樣，越大越好）",
        "- **AUC**：把所有「格 × 窗」依機率排序，有地震的排在前面的程度（0.5 = 亂猜，1 = 完美）",
        "",
        "| 規模 | 時間 | 地震數 | 基準率 | 增益（對均勻） | 增益（對只有背景） | AUC 完整 | AUC 只有背景 | 預測／實際 |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    
    for r in bt.itertuples():
        note = "（外推）" if r.m < prm.m_ref else ""
        L.append(f"| M≥{r.m:g}{note} | {hz_horizon_label(r.horizon_days)} | {r.n_events} | "
                 f"{r.base_rate * 100:.3f}% | "
                 f"{r.gain_vs_uniform if pd.notna(r.gain_vs_uniform) else '—'} | "
                 f"{r.gain_vs_bg if pd.notna(r.gain_vs_bg) else '—'} | "
                 f"{r.auc_full if pd.notna(r.auc_full) else '—'} | "
                 f"{r.auc_bg if pd.notna(r.auc_bg) else '—'} | "
                 f"{r.n_ratio_full if pd.notna(r.n_ratio_full) else '—'} |")
    
    L.extend([
        "",
        "地震數少於約 20 的列，數字只能當參考。",
        "",
        f"## 最新一期（發布時間 {pd.Timestamp(t0):%Y-%m-%d}）",
        "",
        "- **校準倍率**：根據過去 730 天內的預報窗進行滾動校準",
        f"  - 1 小時：×{latest_factors.get('0.04167', '—')}",
        f"  - 7 天：×{latest_factors.get('7.0', '—')}",
        f"  - 30 天：×{latest_factors.get('30.0', '—')}",
        "",
        "## 乾淨目錄與原版差異對比",
        "",
        "| 項目 | 原版 v1.2 (events.parquet) | 乾淨版 v1.2_clean (clean_gdms_1991_2026.parquet) |",
        "|---|---|---|",
        f"| 事件筆數 | 124,506 | {ev_info['n_events']:,} |",
        f"| 時間範圍 | 1991–2026 | 1991–2026 |",
        f"| 大小範圍 | ML 3.0–7.3 | ML {ev_info['ml_min']:.1f}–{ev_info['ml_max']:.1f} |",
        f"| 網格範圍 | 21.0–26.0°N, 120.0–122.5°E | 19.5–26.5°N, 119.0–123.0°E |",
        f"| gap 篩選 | gap ≤ 110° 或 ML ≥ 5.5 | **無 gap 篩選** |",
        "",
        "## 已知限制",
        "",
        "1. 近期加成的技巧主要來自「大地震後會有餘震」，這是已知規律，不是預測主震。",
        "2. **總數校準**：參數只用 7 天的窗擬合，直接套到其他時間長度會低估地震總數。",
        "3. 形狀參數用格點搜尋（全部組合見 `fit_grid.csv`）。",
        "4. 事件母體包含全部地震（含餘震），所以預報的是「全部地震」，不是「主震」。",
        "5. 沒有加入地磁、TEC 等前兆；這一版是之後檢驗前兆時的對照基準。",
        "",
    ])
    
    (output_dir / "README.md").write_text("\n".join(L), encoding="utf-8")


def main():
    print("=" * 80)
    print("使用 clean_gdms_1991_2026.parquet 重測基準模型（v1.2）")
    print("=" * 80)
    print(f"輸入：{INPUT_PATH}")
    print(f"輸出：{OUTPUT_DIR}")
    print(f"網格：lat {GRID.lat_min}°~{GRID.lat_max}°, lon {GRID.lon_min}°~{GRID.lon_max}° (0.2°×0.2°)")
    print(f"訓練期：{TRAIN_START} ~ {TRAIN_END}")
    print(f"測試期：{TEST_START} ~ {TEST_END}")
    print("-" * 80)
    
    # 1. 載入乾淨目錄
    events, ev_info = load_clean_catalog()
    
    # 2. 建立 Catalog（m_ref = 3.5，與 06_hazard_model.py 一致）
    print("建立 Catalog...")
    m_ref = 3.5
    cat = hz.Catalog(events, GRID, m_ref)
    print(f"  Catalog 大小：{len(cat):,} 筆 (M≥{m_ref})")
    
    # 3. 擬合參數
    print("擬合參數（v1.2）...")
    prm, grid_log, info = hz.fit(
        events, GRID, TRAIN_START, TRAIN_END, m_ref=m_ref, horizon_days=7.0
    )
    
    print(f"參數擬合結果：")
    print(f"  b 值：{prm.b:.3f}")
    print(f"  mu = {prm.mu:.3f}；K = {prm.K:.4g}；alpha = {prm.alpha}")
    print(f"  p = {prm.p}；c = {prm.c}")
    print(f"  sigma_bg = {prm.sigma_bg}；sigma_st = {prm.sigma_st}")
    print(f"  d_frac = {prm.d_frac}；deep_km = {prm.deep_km}")
    print(f"  平滑寬度：背景 {prm.sigma_bg} 格、近期 {prm.sigma_st} 格")
    print(f"  擬合對數概似：完整 {info['ll_full']:.1f}、只有背景 {info['ll_bg_only']:.1f}")
    
    # 檢查邊界hits
    if info["boundary_hits"]:
        print(f"  ⚠ 警告：最佳值落在邊界：{info['boundary_hits']}")
    
    # 4. 回測
    print("-" * 80)
    print("回測（測試期）...")
    bt = hz_backtest(events, GRID, prm, info, TEST_START, TEST_END)
    
    print("回測結果：")
    print(bt[["m", "horizon_days", "n_events", "base_rate", "gain_vs_uniform", 
              "gain_vs_bg", "auc_full", "auc_bg", "n_ratio_full"]].round(4).to_string(index=False))
    
    # 5. 輸出
    print("-" * 80)
    print("輸出結果...")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # 輸出參數
    output_params = {
        "model_version": "v1.2_clean",
        "input_catalog": str(INPUT_PATH),
        "events_summary": ev_info,
        "grid": {
            "lat_min": GRID.lat_min,
            "lat_max": GRID.lat_max,
            "lon_min": GRID.lon_min,
            "lon_max": GRID.lon_max,
            "deg": GRID.deg,
        },
        "train_period": [TRAIN_START, TRAIN_END],
        "test_period": [TEST_START, TEST_END],
        "params": prm.to_dict(),
        "fit_info": info,
        "issue_time": pd.Timestamp(TEST_END) + pd.Timedelta(days=1),
        "export_horizons_days": EXPORT_HORIZONS,
        "calibration_trailing_days": TRAILING_DAYS,
        "calibration_step_days": {f"{T:.5f}": hz.export_step_days(T) for T in EXPORT_HORIZONS},
    }
    (OUTPUT_DIR / "params.json").write_text(
        json.dumps(output_params, ensure_ascii=False, indent=1, default=str),
        encoding="utf-8"
    )
    print(f"  輸出參數：{OUTPUT_DIR / 'params.json'}")
    
    # 輸出網格搜索結果
    grid_log.to_csv(OUTPUT_DIR / "fit_grid.csv", index=False)
    print(f"  輸出網格搜索：{OUTPUT_DIR / 'fit_grid.csv'}")
    
    # 輸出回測結果
    bt.to_csv(OUTPUT_DIR / "backtest.csv", index=False)
    print(f"  輸出回測：{OUTPUT_DIR / 'backtest.csv'}")
    
    # 輸出最新一期
    t0 = (pd.Timestamp(TEST_END) + pd.Timedelta(days=1)).normalize()
    latest, latest_factors, latest_factors_bg = export_latest(
        events, GRID, prm, t0, info["mu_bg_only"]
    )
    latest.to_parquet(OUTPUT_DIR / "hazard_latest.parquet", index=False)
    print(f"  輸出最新一期：{OUTPUT_DIR / 'hazard_latest.parquet'}")
    
    # 印出校準倍率
    print("  最新一期的校準倍率：" + "、".join(
        f"{hz_horizon_label(float(k))} ×{v:.2f}" for k, v in latest_factors.items()
    ))
    print("  「平常」自己的校準倍率：" + "、".join(
        f"{hz_horizon_label(float(k))} ×{v:.2f}" for k, v in latest_factors_bg.items()
    ))
    
    # 輸出報告
    write_report(prm, info, bt, t0, ev_info, OUTPUT_DIR, latest_factors)
    print(f"  輸出報告：{OUTPUT_DIR / 'README.md'}")
    
    print("=" * 80)
    print("完成！")
    print("=" * 80)


if __name__ == "__main__":
    main()
