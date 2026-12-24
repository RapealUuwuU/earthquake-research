"""A2: Direct ConvLSTM count prediction evaluation.

Trains DirectCLModel (daily-stride samples, Poisson loss) on 1991-2018,
evaluates on 2019-2026 weekly windows: baseline ETAS vs direct vs blend.
Reports S-test/D_cell/IGPE on all / post30d / post7d subsets.

Usage:
    python scripts/eval_direct_cl.py

Output: pipeline/data/direct_cl_eval/REPORT.md, metrics.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "pipeline" / "src"))
sys.path.insert(0, str(BASE_DIR / "scripts"))
from eqforecast import hazard as hz
from eqforecast.cl_direct import DirectCLModel
import eval_cl_etas as ec
import eval_post_mainshock as pm

OUT_DIR = BASE_DIR / "pipeline" / "data" / "direct_cl_eval"
TEST_START, TEST_END = ec.TEST_START, ec.TEST_END
T, STEP, TRAILING_DAYS = ec.T, ec.STEP, ec.TRAILING_DAYS


def evaluate_provider(events, grid, prm, mu_bg_only, provider, main_times):
    """provider(t0)->raw ML>=3.5 rate map. Applies each model's own rolling recalibration."""
    cat = hz.Catalog(events, grid, prm.m_ref)
    cat_obs = hz.Catalog(events, grid, ec.M_EVAL)
    bg_only = hz.HazardParams(**{**prm.to_dict(), "mu": mu_bg_only, "K": 0.0})

    def etas_bg(t):
        return hz.expected_ref(cat, t, T, bg_only)[0]

    t0s = hz.issue_times(TEST_START, TEST_END, STEP)
    h = np.timedelta64(int(round(T * 86400)), "s")
    t0s = t0s[t0s + h <= np.datetime64(TEST_END, "us")]

    full_raw = np.stack([provider(t) for t in t0s])
    bg_raw = np.stack([etas_bg(t) for t in t0s])

    lookback = np.timedelta64(TRAILING_DAYS, "D")
    G = hz.issue_times(pd.Timestamp(TEST_START) - pd.Timedelta(days=TRAILING_DAYS + int(np.ceil(T)) + 7), TEST_END, 7)
    g_obs = np.array([cat.counts(g, g + h).sum() for g in G])
    g_full = np.array([provider(g).sum() for g in G])
    g_bg = np.array([etas_bg(g).sum() for g in G])

    full = full_raw.copy(); bgo = bg_raw.copy()
    for k, t in enumerate(t0s):
        use = (G + h <= t) & (G >= t - lookback)
        full[k] *= hz.recalibration_factor(g_full[use].sum(), g_obs[use].sum())
        bgo[k] *= hz.recalibration_factor(g_bg[use].sum(), g_obs[use].sum())

    # provider rates are already ML>=3.5 counts; ETAS provider returns ML>=m_ref with m_ref=3.5
    exp_full = np.asarray(full, float)
    exp_bg = np.asarray(bgo, float)
    obs = np.stack([cat_obs.counts(t, t + h, min_ml=ec.M_EVAL) for t in t0s])

    results = {}
    for label, days in (("post30d", 30), ("post7d", 7), ("all", None)):
        if days is None:
            mask = np.ones(len(t0s), dtype=bool)
        else:
            lo = t0s - np.timedelta64(days, "D")
            mask = np.array([np.any((main_times >= l) & (main_times < t)) for l, t in zip(lo, t0s)])
        results[label] = pm.subset_metrics(exp_full, exp_bg, obs, mask, label)
    return results


def main():
    events = ec.load_events()
    print(f"Events(located): {len(events):,}")
    grid = hz.Grid()
    main_ev = events[(events["ml"] >= 5.5) & events["lat"].between(21.0, 26.0) & events["lon"].between(119.0, 123.0)]
    main_times = main_ev["time"].to_numpy("datetime64[us]")
    print(f"Mainshocks ML>=5.5: {len(main_times)} (test period: "
          f"{int(((main_times >= np.datetime64(TEST_START, 'us')) & (main_times < np.datetime64(TEST_END, 'us'))).sum())})")

    # Baseline ETAS prm (fixed shape, MLE mu/K/b) - same as eval_cl_etas baseline
    base = hz.HazardParams(m_ref=3.5, sigma_bg=1.0, sigma_st=0.5, alpha=0.4, p=1.1,
                           d_frac=0.0, deep_km=0.0, young_days=0.0, boost_amp=1.0,
                           floor_frac=0.05, lookback_days=365.0)
    prm, info = ec.fit_fixed(events, grid, base)
    print(f"ETAS fit: b={prm.b:.3f} mu={prm.mu:.3f} K={prm.K:.4g} ll={info['ll_full']:.1f}")
    cat = hz.Catalog(events, grid, prm.m_ref)

    def etas_provider(t):
        a, b = hz.expected_ref(cat, t, T, prm)
        return a + b

    # Direct ConvLSTM (trained once)
    direct = DirectCLModel(m_ref=3.5, lookback_days=30, horizon_days=7, stride_days=3,
                           hidden1=16, hidden2=8, epochs=8, lr=1e-3, batch_size=32,
                           cache_dir=str(BASE_DIR / "pipeline" / "data" / "cl_direct_cache"))
    print("Training DirectCLModel (1991-2018, stride=3d, hidden16/8, epochs=8)...")
    direct.fit(events, grid, ec.TRAIN_START, ec.TRAIN_END)
    print("Direct fit done")

    def direct_provider(t):
        return direct.predict_rate(t)

    def blend_provider(t):
        return 0.5 * (etas_provider(t) + direct_provider(t))

    combos = [("baseline", etas_provider), ("direct", direct_provider), ("blend", blend_provider)]
    results = []
    for name, provider in combos:
        print(f"\n=== {name} ===")
        r = evaluate_provider(events, grid, prm, info["mu_bg_only"], provider, main_times)
        r["combo"] = name
        results.append(r)
        for lab in ("post30d", "post7d", "all"):
            s = r[lab]; mark = "PASS" if s["s_test_pass"] else "FAIL"
            print(f"  [{lab}] win={s['n_windows']} obs={s['n_obs']} delta_S={s['s_test_delta_S']:.4f} {mark} "
                  f"D_cell={s['d_cell_02']:.2f} IGPE={s['igpe_vs_bg']:+.4f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# Direct ConvLSTM Evaluation (A2)", "",
             f"- Train: {ec.TRAIN_START} ~ {ec.TRAIN_END} (stride 3d samples, Poisson loss, 2-layer ConvLSTM 16/8, epochs=8)",
             f"- Test: {TEST_START} ~ {TEST_END}, ML>={ec.M_EVAL}, 7-day windows", ""]
    for lab in ("post30d", "post7d", "all"):
        lines.append(f"## {lab}")
        lines.append("")
        lines.append("| Combo | Windows | Obs | Exp | Obs/Exp | S-test delta_S | S-test | D_cell | IGPE |")
        lines.append("|---|---:|---:|---:|---:|---:|---|---:|---:|")
        for r in results:
            s = r[lab]; mark = "PASS" if s["s_test_pass"] else "FAIL"
            lines.append(f"| {r['combo']} | {s['n_windows']} | {s['n_obs']} | {s['n_exp']:.1f} | "
                         f"{s['ratio_obs_exp']:.2f} | {s['s_test_delta_S']:.4f} | {mark} | {s['d_cell_02']:.2f} | {s['igpe_vs_bg']:+.4f} |")
        lines.append("")
    report = "\n".join(lines)
    (OUT_DIR / "REPORT.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()
