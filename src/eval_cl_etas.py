"""CL-ETAS S-test 評估：baseline vs cl_only vs all_four（含 CL）。

固定形狀參數（不做格點搜尋），只用 MLE 估 mu/K/b，比較 CSEP 空間檢定。
訓練期 1991-2018，測試期 2019-01-01 ~ 2026-09-30（404 個 7 天窗），ML>=3.5。

用法：
    python scripts/eval_cl_etas.py

輸出：
    pipeline/data/cl_etas_eval/metrics.json
    pipeline/data/cl_etas_eval/REPORT.md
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
from eqforecast.cl_etas import CL_ETASModel, CL_ETASParams

EVENTS_PATH = BASE_DIR / "pipeline" / "data" / "events.parquet"
PRIOR_PATH = BASE_DIR / "pipeline" / "data" / "spatial_prior.parquet"
OUT_DIR = BASE_DIR / "pipeline" / "data" / "cl_etas_eval"

TRAIN_START = "1991-01-01"
TRAIN_END = "2018-12-31"
TEST_START = "2019-01-01"
TEST_END = "2026-09-30"
M_EVAL = 3.5
T = 7.0
STEP = 7
TRAILING_DAYS = 730
N_SIM = 200

# (name, use_fault, fault_sigma, use_mc, use_aniso, sigma_aniso, use_stai, tb, use_cl)
COMBOS = [
    ("baseline", False, 0.0, False, False, 0.0, False, 0.0, False),
    ("cl_only", False, 0.0, False, False, 0.0, False, 0.0, True),
    ("all_four_cl", True, 15.0, True, True, 2.0, True, 0.5, True),
]


def load_events():
    df = hz.exclude_usgs(pd.read_parquet(EVENTS_PATH))
    df["time"] = pd.to_datetime(df["time"])
    if "use_for_features" in df.columns:
        df = df[df["use_for_features"].astype(bool)]
    df = df.dropna(subset=["time", "lat", "lon", "ml"])
    return df.sort_values("time").reset_index(drop=True)[["time", "lat", "lon", "ml", "depth"]].copy()


def load_priors(grid):
    df = pd.read_parquet(PRIOR_PATH)
    gf = grid.frame()
    merged = gf.merge(df, left_on=["lat_bin", "lon_bin"], right_on=["lat", "lon"], how="left")
    merged["dist_to_fault_km"] = merged["dist_to_fault_km"].fillna(merged["dist_to_fault_km"].max())
    merged["fault_strike_deg"] = merged["fault_strike_deg"].fillna(90.0)
    prior = merged["dist_to_fault_km"].to_numpy(float).reshape(grid.shape)
    strike = merged["fault_strike_deg"].to_numpy(float).reshape(grid.shape)
    return prior, strike


def load_mc_weight(grid):
    import mc_mask
    tab = mc_mask.load_mc_table()
    if tab is None:
        return None
    mask_df = mc_mask.build_mc_mask(pd.Timestamp(TRAIN_END), grid, tab, b_value=1.0, m_ref=3.5)
    gf = grid.frame()
    merged = gf.merge(mask_df, left_on=["lat_bin", "lon_bin"], right_on=["lat", "lon"], how="left")
    merged["mc_weight"] = merged["mc_weight"].fillna(1.0)
    return merged["mc_weight"].to_numpy(float).reshape(grid.shape)


def fit_fixed(events, grid, base, fault_prior=None, mc_weight=None, strike_deg_grid=None, tb_days=0.0):
    """固定形狀參數，只 MLE 估 b/mu/K，回傳 prm 與 info（含 mu_bg_only）。"""
    cat = hz.Catalog(events, grid, base.m_ref)
    n_before = cat.before(np.datetime64(TRAIN_END, "us"))
    m_ref_for_b = 4.5 if base.m_ref <= 4.0 else base.m_ref
    b = hz.estimate_b(cat.ml[:n_before], base.m_ref, m_ref_for_b=m_ref_for_b)
    t0s = hz.issue_times(TRAIN_START, TRAIN_END, STEP)
    h_win = np.timedelta64(int(round(T * 86400)), "s")
    t0s = t0s[t0s + h_win <= np.datetime64(TRAIN_END, "us")]
    obs = np.stack([cat.counts(t, t + h_win) for t in t0s])
    bg = np.stack([hz.background_rate(cat, t, base.sigma_bg, base.floor_frac,
                                       fault_prior=fault_prior, fault_sigma=base.fault_sigma,
                                       mc_weight=mc_weight) * T for t in t0s])
    st = np.stack([hz.short_term(cat, t, T, base.alpha, base.c, base.p, base.sigma_st,
                                  base.lookback_days, base.m_ref, base.d_frac, base.deep_km,
                                  base.young_days, base.boost_amp,
                                  sigma_aniso=base.sigma_aniso, strike_deg_grid=strike_deg_grid,
                                  tb_days=tb_days) for t in t0s])
    mu, k, ll = hz.fit_mu_k(obs, bg, st)
    mu_bg, _, ll_bg = hz.fit_mu_k(obs, bg, np.zeros_like(obs), with_short_term=False)
    prm = hz.HazardParams(m_ref=base.m_ref, b=b, mu=mu, K=k, alpha=base.alpha, c=base.c,
                          p=base.p, sigma_bg=base.sigma_bg, sigma_st=base.sigma_st,
                          d_frac=base.d_frac, deep_km=base.deep_km,
                          young_days=base.young_days, boost_amp=base.boost_amp,
                          floor_frac=base.floor_frac, lookback_days=base.lookback_days,
                          fault_sigma=base.fault_sigma, sigma_aniso=base.sigma_aniso,
                          tb_days=base.tb_days)
    return prm, {"mu_bg_only": mu_bg, "ll_full": ll, "ll_bg_only": ll_bg, "n_events": int(obs.sum())}


def run_pycsep(events, grid, prm, mu_bg_only, fault_prior=None, mc_weight=None,
               strike_deg_grid=None, tb_days=0.0, cl_etas_model=None):
    cat = hz.Catalog(events, grid, prm.m_ref)
    cat_obs = hz.Catalog(events, grid, M_EVAL)
    bg_only = hz.HazardParams(**{**prm.to_dict(), "mu": mu_bg_only, "K": 0.0})

    t0s = hz.issue_times(TEST_START, TEST_END, STEP)
    h = np.timedelta64(int(round(T * 86400)), "s")
    t0s = t0s[t0s + h <= np.datetime64(TEST_END, "us")]
    print(f"  Test: {len(t0s)} x 7-day windows")

    kw = dict(fault_prior=fault_prior, mc_weight=mc_weight,
              strike_deg_grid=strike_deg_grid, tb_days=tb_days, cl_etas_model=cl_etas_model)
    full_raw, bg_raw = [], []
    for t in t0s:
        a, b = hz.expected_ref(cat, t, T, prm, **kw)
        full_raw.append(a + b)
        bg_raw.append(hz.expected_ref(cat, t, T, bg_only, **kw)[0])
    full_raw = np.stack(full_raw); bg_raw = np.stack(bg_raw)

    lookback = np.timedelta64(TRAILING_DAYS, "D")
    G = hz.issue_times(pd.Timestamp(TEST_START) - pd.Timedelta(days=TRAILING_DAYS + int(np.ceil(T)) + 7), TEST_END, 7)
    g_obs = np.array([cat.counts(g, g + h).sum() for g in G])
    g_full = np.array([sum(x.sum() for x in hz.expected_ref(cat, g, T, prm, **kw)) for g in G])
    g_bg = np.array([hz.expected_ref(cat, g, T, bg_only, **kw)[0].sum() for g in G])

    full = full_raw.copy(); bgo = bg_raw.copy()
    for k, t in enumerate(t0s):
        use = (G + h <= t) & (G >= t - lookback)
        full[k] *= hz.recalibration_factor(g_full[use].sum(), g_obs[use].sum())
        bgo[k] *= hz.recalibration_factor(g_bg[use].sum(), g_obs[use].sum())

    exp_full = hz.scale_magnitude(full, M_EVAL, prm.m_ref, prm.b)
    exp_bg = hz.scale_magnitude(bgo, M_EVAL, prm.m_ref, prm.b)
    obs = np.stack([cat_obs.counts(t, t + h, min_ml=M_EVAL) for t in t0s])

    lam_w = exp_full.sum(axis=(1, 2)); n_w = obs.sum(axis=(1, 2))
    d_cell = float(np.mean((obs - exp_full) ** 2 / np.maximum(exp_full, 1e-12)))
    n_tot = int(n_w.sum()); lam_tot = float(lam_w.sum())
    q_pois = float(stats.poisson.cdf(n_tot, lam_tot))

    rng = np.random.default_rng(42)
    s_obs = 0.0; s_sims = np.zeros(N_SIM)
    for k in range(len(t0s)):
        nt = int(obs[k].sum())
        if nt <= 0:
            continue
        p = exp_full[k].ravel() + 1e-15; p = p / p.sum()
        e_norm = nt * p
        s_obs += float(np.sum(obs[k].ravel() * np.log(e_norm) - e_norm - gammaln(obs[k].ravel() + 1.0)))
        sim_o = rng.multinomial(nt, p, size=N_SIM)
        s_sims += np.sum(sim_o * np.log(e_norm) - e_norm - gammaln(sim_o + 1.0), axis=1)
    delta_s = float(np.mean(s_sims <= s_obs))

    n_ev = float(obs.sum())
    igpe = (hz.poisson_ll(obs, exp_full) - hz.poisson_ll(obs, exp_bg)) / n_ev if n_ev else np.nan
    return {"n_windows": len(t0s), "n_obs": n_tot, "n_exp": lam_tot,
            "ratio_obs_exp": n_tot / lam_tot if lam_tot > 0 else np.nan,
            "q_poisson_total": q_pois, "d_cell_02": d_cell,
            "s_test_delta_S": delta_s, "s_test_pass": 0.025 <= delta_s <= 0.975,
            "igpe_vs_bg": igpe}


def main():
    global OUT_DIR
    model_type = "ridge" if "--ridge" in sys.argv else "convlstm"
    OUT_DIR = OUT_DIR.parent / (OUT_DIR.name + ("_ridge" if model_type == "ridge" else "_convlstm"))
    print(f"CL model type: {model_type} (output: {OUT_DIR})")
    events = load_events()
    print(f"Events(located): {len(events):,}")
    grid = hz.Grid()
    fault_prior, strike_grid = load_priors(grid)
    mc_weight = load_mc_weight(grid)

    # CL-ETAS 模型只 fit 一次（預設形狀參數），三個組合共用
    ce_prm = CL_ETASParams(
        m_ref=3.5, mu=1.0, K=0.1, alpha=0.8, c=0.01, p=1.1,
        sigma_bg=1.0, sigma_st=0.5, floor_frac=0.05, lookback_days=365.0,
        cl_lookback_days=30.0, cl_spatial_radius_deg=0.5, cl_l2=1.0, cl_enable=True,
        cl_model_type=model_type, cl_epochs=30,
    )
    cl_model = CL_ETASModel(ce_prm)
    print("Fitting CL-ETAS residual model (train 1991-2018, monthly windows)...")
    cl_model.fit(events, grid, TRAIN_START, TRAIN_END)
    print("CL-ETAS fit done")

    results = []
    for (name, use_fp, fs, use_mc, use_aniso, sa, use_stai, tb, use_cl) in COMBOS:
        print(f"\n=== {name} ===")
        base = hz.HazardParams(m_ref=3.5,
                               fault_sigma=fs if use_fp else 0.0,
                               sigma_aniso=sa if use_aniso else 0.0,
                               tb_days=tb if use_stai else 0.0,
                               sigma_bg=1.0, sigma_st=0.5, alpha=0.4, p=1.1,
                               d_frac=0.0, deep_km=0.0, young_days=0.0, boost_amp=1.0,
                               floor_frac=0.05, lookback_days=365.0)
        fp = fault_prior if use_fp else None
        sg = strike_grid if use_aniso else None
        mw = mc_weight if use_mc else None
        td = tb if use_stai else 0.0
        cm = cl_model if use_cl else None

        prm, info = fit_fixed(events, grid, base, fault_prior=fp, mc_weight=mw,
                              strike_deg_grid=sg, tb_days=td)
        print(f"  fit: b={prm.b:.3f} mu={prm.mu:.3f} K={prm.K:.4g} ll={info['ll_full']:.1f}")
        r = run_pycsep(events, grid, prm, info["mu_bg_only"], fault_prior=fp, mc_weight=mw,
                       strike_deg_grid=sg, tb_days=td, cl_etas_model=cm)
        r.update({"combo": name, "use_cl_etas": use_cl, "b": prm.b, "mu": prm.mu, "K": prm.K})
        results.append(r)
        mark = "PASS" if r["s_test_pass"] else "FAIL"
        print(f"  S-test delta_S={r['s_test_delta_S']:.4f} {mark} | D_cell={r['d_cell_02']:.2f} | IGPE={r['igpe_vs_bg']:+.4f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# CL-ETAS S-test Evaluation", "",
             f"- Train: {TRAIN_START} ~ {TRAIN_END} (fixed shape params, MLE mu/K/b only)",
             f"- Test: {TEST_START} ~ {TEST_END}, ML>={M_EVAL}, 7-day windows",
             f"- S-test MC: {N_SIM} sims, pass range [0.025, 0.975]", "",
             "| Combo | CL-ETAS | Obs | Exp | Obs/Exp | S-test delta_S | S-test | D_cell | IGPE |",
             "|---|---:|---:|---:|---:|---:|---|---:|---:|"]
    for r in results:
        mark = "PASS" if r["s_test_pass"] else "FAIL"
        lines.append(f"| {r['combo']} | {int(r['use_cl_etas'])} | {r['n_obs']} | {r['n_exp']:.1f} | "
                     f"{r['ratio_obs_exp']:.2f} | {r['s_test_delta_S']:.4f} | {mark} | {r['d_cell_02']:.2f} | {r['igpe_vs_bg']:+.4f} |")
    report = "\n".join(lines)
    (OUT_DIR / "REPORT.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()
