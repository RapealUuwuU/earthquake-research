"""Exhaustive combination comparison for full backtest (CSEP spatial test).

Compares four optimizations:
  1. Fault spatial prior (--use-fault-prior)
  2. Mc spatial mask (--use-mc-mask)
  3. Anisotropic spatial kernel (--use-aniso)
  4. ETASI blind time (--use-stai)

Usage:
    python scripts/compare_combinations.py [--quick]

--quick uses shorter training period (2000-2010) for quick logic check.

Outputs:
    pipeline/data/combination_compare/metrics.json
    pipeline/data/combination_compare/REPORT.md
"""
import json
import sys
from pathlib import Path
import itertools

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
OUT_DIR = BASE_DIR / "pipeline" / "data" / "combination_compare_v2"

TRAIN_START = "1991-01-01"
TRAIN_END = "2018-12-31"
TEST_START = "2019-01-01"
TEST_END = "2026-09-30"

M_EVAL = 3.5
T = 7.0
STEP = 7
TRAILING_DAYS = 730
N_SIM = 300  # S-test Monte Carlo simulations

# Four optimizations: (name, use_fault_prior, fault_sigma, use_mc_mask, use_aniso, sigma_aniso, use_stai, tb_days)
COMBOS = [
    ("baseline",           False, 0.0,  False, False, 0.0, False, 0.0),
    ("fault_prior_only",   True,  15.0, False, False, 0.0, False, 0.0),
    ("aniso_only",         False, 0.0,  False, True,  2.0, False, 0.0),
    ("all_four",           True,  15.0, True,  True,  2.0, True,  0.5),
]

# ─────────────────────────── Helpers ───────────────────────────


def load_events():
    df = hz.exclude_usgs(pd.read_parquet(EVENTS_PATH))
    df["time"] = pd.to_datetime(df["time"])
    if "use_for_features" in df.columns:
        df = df[df["use_for_features"].astype(bool)]
    df = df.dropna(subset=["time", "lat", "lon", "ml"])
    df = df.sort_values("time").reset_index(drop=True)
    return df[["time", "lat", "lon", "ml"]].copy()


def load_fault_prior(grid):
    if not PRIOR_PATH.exists():
        raise SystemExit(f"Missing {PRIOR_PATH}, run pipeline/src/spatial_prior.py first")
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


def run_pycsep(events, grid, prm, fault_prior=None, mc_weight=None, strike_deg_grid=None, tb_days=None):
    """Run full pyCSEP evaluation, return metrics dict."""
    cat = hz.Catalog(events, grid, prm.m_ref)
    cat_obs = hz.Catalog(events, grid, M_EVAL)
    bg_only = hz.HazardParams(**{**prm.to_dict(), "mu": 0.0, "K": 0.0})

    # Test period issue times
    t0s = hz.issue_times(TEST_START, TEST_END, STEP)
    h = np.timedelta64(int(round(T * 86400)), "s")
    t0s = t0s[t0s + h <= np.datetime64(TEST_END, "us")]
    n_windows = len(t0s)
    print(f"  Test period: {n_windows} x {T:.0f} day windows ({TEST_START} ~ {TEST_END})")

    # Expected counts for each window (full and bg_only), with rolling calibration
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

    # Rolling calibration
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

    # ── Dispersion D ──
    lam_w = exp_full.sum(axis=(1, 2))
    n_w = obs.sum(axis=(1, 2))
    d_win = float(np.mean((n_w - lam_w) ** 2 / np.maximum(lam_w, 1e-12)))
    d_cell_02 = float(np.mean((obs - exp_full) ** 2 / np.maximum(exp_full, 1e-12)))

    # ── N-test ──
    n_tot = int(n_w.sum())
    lam_tot = float(lam_w.sum())
    ratio = n_tot / lam_tot if lam_tot > 0 else np.nan
    q_pois_tot = float(stats.poisson.cdf(n_tot, lam_tot))

    # ── S-test (Monte Carlo) ──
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

    # ── IGPE ──
    n_ev_tot = float(obs.sum())
    ll_full = hz.poisson_ll(obs, exp_full)
    ll_bg = hz.poisson_ll(obs, exp_bg)
    igpe_vs_bg = (ll_full - ll_bg) / n_ev_tot if n_ev_tot else np.nan

    return {
        "n_windows": n_windows,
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


def fit_and_evaluate(events, grid, fault_prior, strike_deg_grid, mc_weight, combo):
    """Run fit() + pyCSEP for one combination."""
    name, use_fp, fs, use_mc, use_aniso, sa, use_stai, tb = combo

    base = hz.HazardParams(m_ref=3.5,
                           fault_sigma=fs if use_fp else 0.0,
                           sigma_aniso=sa if use_aniso else 0.0,
                           tb_days=tb if use_stai else 0.0)

    fp = fault_prior if use_fp else None
    sg = strike_deg_grid if use_aniso else None
    mw = mc_weight if use_mc else None
    td = tb if use_stai else None

    print(f"\n=== {name} ===")
    print(f"  fault_prior={use_fp}(sigma={fs})  mc_mask={use_mc}  aniso={use_aniso}(sigma={sa})  stai={use_stai}(tb={tb})")

    prm, grid_log, info = hz.fit(
        events, grid, TRAIN_START, TRAIN_END, m_ref=3.5, horizon_days=7.0,
        base=base, fault_prior=fp, mc_weight=mw,
        strike_deg_grid=sg, tb_days=td,
    )
    print(f"  fit: b={prm.b:.3f} mu={prm.mu:.3f} K={prm.K:.4g} alpha={prm.alpha} p={prm.p} "
          f"sigma_bg={prm.sigma_bg:.2f} sigma_st={prm.sigma_st:.2f} fault_sigma={prm.fault_sigma}")

    r = run_pycsep(events, grid, prm, fault_prior=fp, mc_weight=mw,
                   strike_deg_grid=sg, tb_days=td)
    r["combo"] = name
    r["use_fault_prior"] = use_fp
    r["fault_sigma"] = fs
    r["use_mc_mask"] = use_mc
    r["use_aniso"] = use_aniso
    r["sigma_aniso"] = sa
    r["use_stai"] = use_stai
    r["tb_days"] = tb
    r["b"] = prm.b
    r["mu"] = prm.mu
    r["K"] = prm.K
    r["alpha"] = prm.alpha
    r["p"] = prm.p
    r["sigma_bg"] = prm.sigma_bg
    r["sigma_st"] = prm.sigma_st

    mark = "PASS" if r['s_test_pass'] else "FAIL"
    print(f"  S-test delta_S = {r['s_test_delta_S']:.4f} {mark} | D_cell = {r['d_cell_02']:.2f} | IGPE = {r['igpe_vs_bg']:+.4f}")
    return r


def write_report(results):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    lines = []
    lines.append("# Exhaustive Combination Comparison Report (CSEP Spatial Test)")
    lines.append("")
    lines.append(f"- Train period: {TRAIN_START} ~ {TRAIN_END}")
    lines.append(f"- Test period: {TEST_START} ~ {TEST_END}")
    lines.append(f"- Target: ML >= {M_EVAL}, forecast window {T} days (non-overlapping)")
    lines.append(f"- S-test Monte Carlo: {N_SIM} simulations")
    lines.append(f"- Pass range: delta_S in [0.025, 0.975]")
    lines.append("")
    lines.append("| Combo | Fault Prior | Mc Mask | Aniso | STAI | Windows | Obs | S-test delta_S | S-test | D_cell | IGPE |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|")
    for r in results:
        mark = "PASS" if r["s_test_pass"] else "FAIL"
        lines.append(
            f"| {r['combo']:12s} | {int(r['use_fault_prior'])} | {int(r['use_mc_mask'])} | "
            f"{int(r['use_aniso'])} | {int(r['use_stai'])} | {r['n_windows']:>4} | {r['n_obs']:>5} | "
            f"{r['s_test_delta_S']:>11.4f} | {mark} | {r['d_cell_02']:>8.2f} | {r['igpe_vs_bg']:>+8.4f} |"
        )
    lines.append("")
    lines.append("## Notes")
    lines.append("- S-test delta_S: 0.025-0.975 = PASS, model spatial distribution matches observations.")
    lines.append("- D_cell: cell-level dispersion, lower is better.")
    lines.append("- IGPE: information gain vs background-only model, positive means optimization helps.")
    lines.append("")
    lines.append("## Recommendation")
    lines.append("Choose the combo with delta_S closest to 0.5 (centered PASS) and lowest D_cell.")

    report = "\n".join(lines)
    (OUT_DIR / "REPORT.md").write_text(report, encoding="utf-8")
    print("\n" + report)


def main():
    quick = "--quick" in sys.argv
    if quick:
        print("! Quick mode: using shorter training period (logic check only, not official result)")
        global TRAIN_START, TRAIN_END
        TRAIN_START = "2000-01-01"
        TRAIN_END = "2010-01-01"

    events = load_events()
    print(f"Events: {len(events):,} ({events['time'].min():%Y-%m-%d} ~ {events['time'].max():%Y-%m-%d})")

    grid = hz.Grid()  # 21-26N, 119-123E, 0.2 deg
    fault_prior, strike_deg_grid = load_fault_prior(grid)
    print(f"Fault prior: {fault_prior.size} cells, distance median {np.nanmedian(fault_prior):.1f} km")

    mc_weight = load_mc_weight(grid, pd.Timestamp("2018-12-31"))
    if mc_weight is not None:
        n_non_one = int((mc_weight != 1.0).sum())
        print(f"Mc mask: {n_non_one} cells with mc_weight != 1.0")
    else:
        print("Mc mask: not available (feature_min_ml_by_year.csv not found)")

    results = []
    for combo in COMBOS:
        r = fit_and_evaluate(events, grid, fault_prior, strike_deg_grid, mc_weight, combo)
        results.append(r)

    write_report(results)
    print(f"\nReport and metrics saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
