"""極簡版組合比較：只有 2 個組合，fit() 不做參數搜尋（每個參數固定 1 值）。"""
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

EVENTS_PATH = BASE_DIR / "pipeline" / "data" / "events.parquet"
PRIOR_PATH = BASE_DIR / "pipeline" / "data" / "spatial_prior.parquet"
OUT_DIR = BASE_DIR / "pipeline" / "data" / "extreme_quick"

TRAIN_START = "2000-01-01"
TRAIN_END = "2018-12-31"
TEST_START = "2019-01-01"
TEST_END = "2026-09-30"

M_EVAL = 3.5
T = 7.0
STEP = 7
TRAILING_DAYS = 730
N_SIM = 100

# 只有 2 個組合：baseline vs all_four
COMBOS = [
    ("baseline",           False, 0.0,  False, False, 0.0, False, 0.0),
    ("all_four",           True,  15.0, True,  True,  2.0, True,  0.5),
]


def load_events():
    df = hz.exclude_usgs(pd.read_parquet(EVENTS_PATH))
    df["time"] = pd.to_datetime(df["time"])
    if "use_for_features" in df.columns:
        df = df[df["use_for_features"].astype(bool)]
    df = df.dropna(subset=["time", "lat", "lon", "ml"])
    df = df.sort_values("time").reset_index(drop=True)
    return df[["time", "lat", "lon", "ml"]].copy()


def load_fault_prior(grid):
    df = pd.read_parquet(PRIOR_PATH)
    gf = grid.frame()
    merged = gf.merge(df, left_on=["lat_bin", "lon_bin"], right_on=["lat", "lon"], how="left")
    merged["dist_to_fault_km"] = merged["dist_to_fault_km"].fillna(merged["dist_to_fault_km"].max())
    merged["fault_strike_deg"] = merged["fault_strike_deg"].fillna(90.0)
    prior = merged["dist_to_fault_km"].to_numpy(float).reshape(grid.shape)
    strike = merged["fault_strike_deg"].to_numpy(float).reshape(grid.shape)
    return prior, strike


def load_mc_weight(grid, ref_date, b_value=1.0, m_ref=3.5):
    import mc_mask
    tab = mc_mask.load_mc_table()
    if tab is None:
        return None
    mask_df = mc_mask.build_mc_mask(ref_date, grid, tab, b_value=b_value, m_ref=m_ref)
    gf = grid.frame()
    merged = gf.merge(mask_df, left_on=["lat_bin", "lon_bin"], right_on=["lat", "lon"], how="left")
    merged["mc_weight"] = merged["mc_weight"].fillna(1.0)
    return merged["mc_weight"].to_numpy(float).reshape(grid.shape)


def fit_fixed(events, grid, base, fault_prior=None, mc_weight=None, strike_deg_grid=None, tb_days=None):
    """固定參數 fit，不做搜尋：每個參數只用 base 中的值。"""
    cat = hz.Catalog(events, grid, base.m_ref)
    n_before = cat.before(np.datetime64(TRAIN_END, "us"))
    m_ref_for_b = 4.5 if base.m_ref <= 4.0 else base.m_ref
    b = hz.estimate_b(cat.ml[:n_before], base.m_ref, m_ref_for_b=m_ref_for_b)

    t0s = hz.issue_times(TRAIN_START, TRAIN_END, STEP)
    h_win = np.timedelta64(int(round(T * 86400)), "s")
    t0s = t0s[t0s + h_win <= np.datetime64(TRAIN_END, "us")]
    obs = np.stack([cat.counts(t, t + h_win) for t in t0s])

    # 背景項：固定 sigma_bg，算出每個窗的 bg
    bg = np.stack([hz.background_rate(cat, t, base.sigma_bg, base.floor_frac,
                                       fault_prior=fault_prior, fault_sigma=base.fault_sigma,
                                       mc_weight=mc_weight) * T for t in t0s])

    # 近期項：固定所有形狀參數
    st = np.stack([hz.short_term(cat, t, T, base.alpha, base.c, base.p, base.sigma_st,
                                  base.lookback_days, base.m_ref, base.d_frac, base.deep_km,
                                  base.young_days, base.boost_amp,
                                  sigma_aniso=base.sigma_aniso, strike_deg_grid=strike_deg_grid,
                                  tb_days=tb_days or 0.0) for t in t0s])

    # MLE 估 mu, K
    mu, k, ll = hz.fit_mu_k(obs, bg, st)

    # 背景模型 mu_bg
    bgp = hz.HazardParams(**{**base.to_dict(), "mu": 0.0, "K": 0.0})
    mu_bg, _, ll_bg = hz.fit_mu_k(obs, bg, np.zeros_like(obs), with_short_term=False)

    prm = hz.HazardParams(m_ref=base.m_ref, b=b, mu=mu, K=k, alpha=base.alpha, c=base.c,
                          p=base.p, sigma_bg=base.sigma_bg, sigma_st=base.sigma_st,
                          d_frac=base.d_frac, deep_km=base.deep_km,
                          young_days=base.young_days, boost_amp=base.boost_amp,
                          floor_frac=base.floor_frac, lookback_days=base.lookback_days,
                          fault_sigma=base.fault_sigma, sigma_aniso=base.sigma_aniso,
                          tb_days=base.tb_days)

    info = {"n_windows": int(len(t0s)), "n_events": int(obs.sum()),
            "ll_full": ll, "ll_bg_only": ll_bg, "mu_bg_only": mu_bg}
    return prm, info


def run_pycsep(events, grid, prm, fault_prior=None, mc_weight=None, strike_deg_grid=None, tb_days=None):
    cat = hz.Catalog(events, grid, prm.m_ref)
    cat_obs = hz.Catalog(events, grid, M_EVAL)
    bg_only = hz.HazardParams(**{**prm.to_dict(), "mu": 0.0, "K": 0.0})

    t0s = hz.issue_times(TEST_START, TEST_END, STEP)
    h = np.timedelta64(int(round(T * 86400)), "s")
    t0s = t0s[t0s + h <= np.datetime64(TEST_END, "us")]
    n_windows = len(t0s)
    print(f"  Test period: {n_windows} x {T:.0f} day windows")

    full_raw, bg_raw = [], []
    for t in t0s:
        a, b = hz.expected_ref(cat, t, T, prm, fault_prior=fault_prior,
                               mc_weight=mc_weight, strike_deg_grid=strike_deg_grid,
                               tb_days=tb_days)
        full_raw.append(a + b)
        bg_raw.append(hz.expected_ref(cat, t, T, bg_only, fault_prior=fault_prior,
                                      mc_weight=mc_weight, strike_deg_grid=strike_deg_grid,
                                      tb_days=tb_days)[0])
    full_raw = np.stack(full_raw)
    bg_raw = np.stack(bg_raw)

    lookback = np.timedelta64(TRAILING_DAYS, "D")
    G = hz.issue_times(
        pd.Timestamp(TEST_START) - pd.Timedelta(days=TRAILING_DAYS + int(np.ceil(T)) + 7),
        TEST_END, 7,
    )
    g_obs = np.array([cat.counts(g, g + h).sum() for g in G])
    g_full = np.array([sum(x.sum() for x in hz.expected_ref(cat, g, T, prm,
                                                             fault_prior=fault_prior,
                                                             mc_weight=mc_weight,
                                                             strike_deg_grid=strike_deg_grid,
                                                             tb_days=tb_days)) for g in G])
    g_bg = np.array([hz.expected_ref(cat, g, T, bg_only, fault_prior=fault_prior,
                                     mc_weight=mc_weight, strike_deg_grid=strike_deg_grid,
                                     tb_days=tb_days)[0].sum() for g in G])

    full = full_raw.copy()
    bgo = bg_raw.copy()
    for k, t in enumerate(t0s):
        use = (G + h <= t) & (G >= t - lookback)
        full[k] *= hz.recalibration_factor(g_full[use].sum(), g_obs[use].sum())
        bgo[k] *= hz.recalibration_factor(g_bg[use].sum(), g_obs[use].sum())

    exp_full = hz.scale_magnitude(full, M_EVAL, prm.m_ref, prm.b)
    exp_bg = hz.scale_magnitude(bgo, M_EVAL, prm.m_ref, prm.b)
    obs = np.stack([cat_obs.counts(t, t + h, min_ml=M_EVAL) for t in t0s])

    lam_w = exp_full.sum(axis=(1, 2))
    n_w = obs.sum(axis=(1, 2))
    d_cell_02 = float(np.mean((obs - exp_full) ** 2 / np.maximum(exp_full, 1e-12)))

    n_tot = int(n_w.sum())
    lam_tot = float(lam_w.sum())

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
        s_obs += float(np.sum(o_flat * np.log(e_norm) - e_norm - gammaln(o_flat + 1.0)))
        sim_o = rng.multinomial(nt, p, size=N_SIM)
        s_sims += np.sum(sim_o * np.log(e_norm) - e_norm - gammaln(sim_o + 1.0), axis=1)
    s_quantile = float(np.mean(s_sims <= s_obs))

    n_ev_tot = float(obs.sum())
    ll_full = hz.poisson_ll(obs, exp_full)
    ll_bg = hz.poisson_ll(obs, exp_bg)
    igpe_vs_bg = (ll_full - ll_bg) / n_ev_tot if n_ev_tot else np.nan

    return {
        "n_windows": n_windows, "n_obs": n_tot, "n_exp": lam_tot,
        "d_cell_02": d_cell_02,
        "s_test_delta_S": s_quantile, "s_test_pass": 0.025 <= s_quantile <= 0.975,
        "igpe_vs_bg": igpe_vs_bg, "ll_full": ll_full, "ll_bg": ll_bg,
    }


def main():
    events = load_events()
    print(f"Events: {len(events):,}")
    grid = hz.Grid()
    fault_prior, strike_deg_grid = load_fault_prior(grid)
    mc_weight = load_mc_weight(grid, pd.Timestamp("2018-12-31"))

    results = []
    for name, use_fp, fs, use_mc, use_aniso, sa, use_stai, tb in COMBOS:
        print(f"\n=== {name} ===")
        base = hz.HazardParams(m_ref=3.5,
                               fault_sigma=fs if use_fp else 0.0,
                               sigma_aniso=sa if use_aniso else 0.0,
                               tb_days=tb if use_stai else 0.0,
                               sigma_bg=1.0, sigma_st=0.5, alpha=0.4, p=1.1,
                               d_frac=0.0, deep_km=0.0, young_days=0.0, boost_amp=1.0,
                               floor_frac=0.05, lookback_days=365.0)

        fp = fault_prior if use_fp else None
        sg = strike_deg_grid if use_aniso else None
        mw = mc_weight if use_mc else None
        td = tb if use_stai else 0.0

        prm, info = fit_fixed(events, grid, base, fault_prior=fp, mc_weight=mw,
                              strike_deg_grid=sg, tb_days=td)
        print(f"  fit: b={prm.b:.3f} mu={prm.mu:.3f} K={prm.K:.4g} alpha={prm.alpha} p={prm.p}")

        r = run_pycsep(events, grid, prm, fault_prior=fp, mc_weight=mw,
                       strike_deg_grid=sg, tb_days=td)
        r["combo"] = name
        results.append(r)

        mark = "PASS" if r['s_test_pass'] else "FAIL"
        print(f"  S-test delta_S = {r['s_test_delta_S']:.4f} {mark} | D_cell = {r['d_cell_02']:.2f} | IGPE = {r['igpe_vs_bg']:+.4f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["| Combo | S-test delta_S | S-test | D_cell | IGPE |",
             "|---|---:|---|---:|---:|"]
    for r in results:
        mark = "PASS" if r["s_test_pass"] else "FAIL"
        lines.append(f"| {r['combo']} | {r['s_test_delta_S']:.4f} | {mark} | {r['d_cell_02']:.2f} | {r['igpe_vs_bg']:+.4f} |")
    report = "\n".join(lines)
    (OUT_DIR / "REPORT.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()
