"""比較不同 fault_sigma 的 CSEP 空間檢定（S-test）結果。

用法：
    python scripts/compare_fault_sigma.py

會對 sigma = 0, 10, 15, 20, 30, 50 km 各跑一次完整 pyCSEP 評估，
輸出一張比較表格，包含 S-test delta_S（是否通過）、D_cell、IGPE 等指標。

輸出：
    pipeline/data/fault_sigma_compare/metrics.json   各 sigma 的詳細指標
    pipeline/data/fault_sigma_compare/REPORT.md      人類可讀的比較報告
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "pipeline" / "src"))
from eqforecast import hazard as hz

# ─────────────────────────── 設定 ───────────────────────────
EVENTS_PATH = BASE_DIR / "pipeline" / "data" / "events.parquet"
PRIOR_PATH = BASE_DIR / "pipeline" / "data" / "spatial_prior.parquet"
OUT_DIR = BASE_DIR / "pipeline" / "data" / "fault_sigma_compare"

SIGMAS = [0.0, 10.0, 15.0, 20.0, 30.0, 50.0]  # km；0.0 = 不使用斷層先驗（基線）

TRAIN_START = "1991-01-01"
TRAIN_END = "2018-12-31"
TEST_START = "2019-01-01"
TEST_END = "2026-09-30"

M_EVAL = 3.5          # 評估規模門檻
T = 7.0               # 預報窗長度（天）
STEP = 7              # 發布間隔（天，不重疊）
TRAILING_DAYS = 730   # 滾動校準回看天數
N_SIM = 300           # S-test 蒙地卡羅模擬次數（較少以跑得快；正式可改 500）

# ─────────────────────────── 輔助 ───────────────────────────


def load_events():
    df = hz.exclude_usgs(pd.read_parquet(EVENTS_PATH))
    df["time"] = pd.to_datetime(df["time"])
    # 只用定位良好的事件（與 hazard.load_events("located") 一致）
    if "use_for_features" in df.columns:
        df = df[df["use_for_features"].astype(bool)]
    df = df.dropna(subset=["time", "lat", "lon", "ml"])
    df = df.sort_values("time").reset_index(drop=True)
    return df[["time", "lat", "lon", "ml"]].copy()


def load_fault_prior(grid):
    """讀取 spatial_prior.parquet，與 grid 對齊，缺值用最大距離填補。"""
    if not PRIOR_PATH.exists():
        raise SystemExit(
            "找不到 %s，請先跑 pipeline/src/spatial_prior.py" % str(PRIOR_PATH)
        )
    df = pd.read_parquet(PRIOR_PATH)
    gf = grid.frame()
    merged = gf.merge(df, left_on=["lat_bin", "lon_bin"],
                      right_on=["lat", "lon"], how="left")
    n_missing = int(merged["dist_to_fault_km"].isna().sum())
    if n_missing:
        merged["dist_to_fault_km"] = merged["dist_to_fault_km"].fillna(
            merged["dist_to_fault_km"].max()
        )
        print("⚠ %d 格未對到斷層先驗，已以最大距離填補" % n_missing)
    prior = merged["dist_to_fault_km"].to_numpy(float).reshape(grid.shape)
    print("斷層先驗：%d 格，距離中位數 %.1f km" % (len(df), np.nanmedian(prior)))
    return prior


def fit_params(events, grid, sigma, fault_prior=None):
    """對訓練期擬合 HazardParams，回傳 prm 與 mu_bg_only。"""
    base = hz.HazardParams(m_ref=3.5, fault_sigma=sigma)
    fp = fault_prior if sigma > 0 else None
    prm, grid_log, info = hz.fit(
        events, grid, TRAIN_START, TRAIN_END, m_ref=3.5, horizon_days=7.0,
        base=base, fault_prior=fp,
    )
    return prm, info["mu_bg_only"]


def run_pycsep(events, grid, prm, mu_bg_only, fault_prior=None):
    """跑一次完整 pyCSEP 評估，回傳指標 dict。"""
    cat = hz.Catalog(events, grid, prm.m_ref)
    cat_obs = hz.Catalog(events, grid, M_EVAL)
    bg_only = hz.HazardParams(
        **{**prm.to_dict(), "mu": mu_bg_only, "K": 0.0}
    )

    # 測試期發布時間
    t0s = hz.issue_times(TEST_START, TEST_END, STEP)
    h = np.timedelta64(int(round(T * 86400)), "s")
    t0s = t0s[t0s + h <= np.datetime64(TEST_END, "us")]
    print("  測試期 %d 個 %.0f 天窗（%s ~ %s）" % (len(t0s), T, TEST_START, TEST_END))

    # 每個窗的期望數（full 與 bg_only），含滾動校準
    full_raw, bg_raw = [], []
    for t in t0s:
        a, b = hz.expected_ref(cat, t, T, prm, fault_prior=fault_prior)
        full_raw.append(a + b)
        bg_raw.append(hz.expected_ref(cat, t, T, bg_only,
                                      fault_prior=fault_prior)[0])
    full_raw = np.stack(full_raw)
    bg_raw = np.stack(bg_raw)

    # 滾動校準（與 evaluate_pycsep.py 一致）
    lookback = np.timedelta64(TRAILING_DAYS, "D")
    G = hz.issue_times(
        pd.Timestamp(TEST_START)
        - pd.Timedelta(days=TRAILING_DAYS + int(np.ceil(T)) + 7),
        TEST_END, 7,
    )
    g_obs = np.array([cat.counts(g, g + h).sum() for g in G])
    g_full = np.array([
        sum(x.sum() for x in hz.expected_ref(cat, g, T, prm,
                                             fault_prior=fault_prior))
        for g in G
    ])
    g_bg = np.array([
        hz.expected_ref(cat, g, T, bg_only,
                        fault_prior=fault_prior)[0].sum() for g in G
    ])

    full = full_raw.copy()
    bgo = bg_raw.copy()
    for k, t in enumerate(t0s):
        use = (G + h <= t) & (G >= t - lookback)
        full[k] *= hz.recalibration_factor(g_full[use].sum(), g_obs[use].sum())
        bgo[k] *= hz.recalibration_factor(g_bg[use].sum(), g_obs[use].sum())

    exp_full = hz.scale_magnitude(full, M_EVAL, prm.m_ref, prm.b)
    exp_bg = hz.scale_magnitude(bgo, M_EVAL, prm.m_ref, prm.b)
    obs = np.stack([cat_obs.counts(t, t + h, min_ml=M_EVAL) for t in t0s])

    # ── 散逸度 D 與計數校準 ──
    lam_w = exp_full.sum(axis=(1, 2))
    n_w = obs.sum(axis=(1, 2))
    d_win = float(np.mean((n_w - lam_w) ** 2 / np.maximum(lam_w, 1e-12)))
    d_cell_02 = float(np.mean((obs - exp_full) ** 2
                              / np.maximum(exp_full, 1e-12)))

    # ── N-test：總數概似 ──
    n_tot = int(n_w.sum())
    lam_tot = float(lam_w.sum())
    ratio = n_tot / lam_tot if lam_tot > 0 else np.nan
    q_pois_tot = float(stats.poisson.cdf(n_tot, lam_tot))

    # ── S-test：空間檢定（蒙地卡羅） ──
    rng = np.random.default_rng(42)
    s_obs = 0.0
    s_sims = np.zeros(N_SIM)
    for k in range(len(t0s)):
        nt = int(obs[k].sum())
        if nt <= 0:
            continue
        p = exp_full[k].ravel() + 1e-15
        p = p / p.sum()
        e_norm = nt * p
        o_flat = obs[k].ravel()
        s_obs += float(np.sum(o_flat * np.log(e_norm)
                              - e_norm - gammaln(o_flat + 1.0)))
        sim_o = rng.multinomial(nt, p, size=N_SIM)
        s_sims += np.sum(sim_o * np.log(e_norm)
                         - e_norm - gammaln(sim_o + 1.0), axis=1)
    s_quantile = float(np.mean(s_sims <= s_obs))

    # ── IGPE：對背景模型的資訊增益 ──
    n_ev_tot = float(obs.sum())
    ll_full = hz.poisson_ll(obs, exp_full)
    ll_bg = hz.poisson_ll(obs, exp_bg)
    igpe_vs_bg = (ll_full - ll_bg) / n_ev_tot if n_ev_tot else np.nan

    return {
        "sigma": prm.fault_sigma,
        "n_windows": len(t0s),
        "n_obs": n_tot,
        "n_exp": lam_tot,
        "ratio": ratio,
        "q_pois_tot": q_pois_tot,
        "d_win": d_win,
        "d_cell_02": d_cell_02,
        "s_test_delta_S": s_quantile,
        "s_test_pass": 0.025 <= s_quantile <= 0.975,
        "igpe_vs_bg": igpe_vs_bg,
        "ll_full": ll_full,
        "ll_bg": ll_bg,
    }


def write_report(results):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    lines = []
    lines.append("# fault_sigma 敏感度比較報告（CSEP 空間檢定）")
    lines.append("")
    lines.append("- 訓練期：%s ~ %s" % (TRAIN_START, TRAIN_END))
    lines.append("- 測試期：%s ~ %s" % (TEST_START, TEST_END))
    lines.append("- 評估規模：ML ≥ %.1f，預報窗 %.0f 天（不重疊）" % (M_EVAL, T))
    lines.append("- S-test 蒙地卡羅模擬：%d 次" % N_SIM)
    lines.append("- 及格區間：delta_S ∈ [0.025, 0.975]")
    lines.append("")
    lines.append("| fault_sigma (km) | 窗數 | 觀測數 | 期望總數 | Obs/Exp | S-test delta_S | S-test | D_cell (0.2°) | IGPE (nat/ev) |")
    lines.append("|---|---:|---:|---:|---:|---:|---|---:|---:|")
    for r in results:
        mark = "PASS" if r["s_test_pass"] else "FAIL"
        lines.append(
            "| %6.1f | %4d | %5d | %9.1f | %6.2f | %11.4f | %s | %9.2f | %+9.4f |"
            % (r["sigma"], r["n_windows"], r["n_obs"], r["n_exp"],
               r["ratio"], r["s_test_delta_S"], mark,
               r["d_cell_02"], r["igpe_vs_bg"])
        )
    lines.append("")
    lines.append("## 說明")
    lines.append("- S-test delta_S：0.025–0.975 為通過，表示模型空間分配與觀測一致。delta_S = 0.0000 表示嚴重失敗。")
    lines.append("- D_cell：格網層級離散度，越低表示空間預測與觀測越吻合。")
    lines.append("- IGPE：對「只有背景」模型的資訊增益，正值表示斷層先驗有幫助。")
    lines.append("")
    lines.append("## 建議")
    lines.append("選擇 delta_S 最靠近 0.5（居中通過）且 D_cell 較低的 sigma 作為正式參數。")

    report = "\n".join(lines)
    (OUT_DIR / "REPORT.md").write_text(report, encoding="utf-8")
    # 安全輸出：避免 cp950 終端機無法編碼 ≥ 等字元
    safe_report = report.encode("utf-8", errors="replace").decode("utf-8")
    print("\n" + safe_report)


def main():
    events = load_events()
    print("事件：%d 筆（%s ~ %s）" % (
        len(events), events["time"].min(), events["time"].max()
    ))

    grid = hz.Grid()  # 21–26°N, 119–123°E, 0.2°
    fault_prior = load_fault_prior(grid)

    results = []
    for sigma in SIGMAS:
        print("\n=== fault_sigma = %.1f km ===" % sigma)
        prm, mu_bg_only = fit_params(
            events, grid, sigma,
            fault_prior=fault_prior if sigma > 0 else None,
        )
        print("  訓練期擬合：b=%.3f mu=%.3f K=%.4g alpha=%.1f p=%.1f" % (
            prm.b, prm.mu, prm.K, prm.alpha, prm.p
        ))
        r = run_pycsep(events, grid, prm, mu_bg_only,
                       fault_prior=fault_prior if sigma > 0 else None)
        results.append(r)
        print("  S-test delta_S = %.4f %s | D_cell = %.2f | IGPE = %+.4f" % (
            r["s_test_delta_S"], "PASS" if r["s_test_pass"] else "FAIL",
            r["d_cell_02"], r["igpe_vs_bg"]
        ))

    write_report(results)
    print("\n報告與指標已輸出至 %s" % str(OUT_DIR))


if __name__ == "__main__":
    main()
