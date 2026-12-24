"""A1: Post-mainshock conditional evaluation (aligns with CL-ETAS literature).

Literature CL-ETAS passed CSEP tests on aftershock sequences following
M>=7 mainshocks. Here we restrict evaluation to 7-day forecast windows
issued within 30 days after an ML>=5.5 mainshock (secondary: within 7 days),
and forecast ML>=3.5 counts. Training period and calibration are unchanged.

Usage:
    python scripts/eval_post_mainshock.py

Output: pipeline/data/post_mainshock_eval/REPORT.md, metrics.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "pipeline" / "src"))
sys.path.insert(0, str(BASE_DIR / "scripts"))
from eqforecast import hazard as hz
from eqforecast.cl_etas import CL_ETASModel, CL_ETASParams
import eval_cl_etas as ec  # reuse load_events/load_priors/load_mc_weight/fit_fixed

OUT_DIR = BASE_DIR / "pipeline" / "data" / "post_mainshock_eval"
TRAIN_START, TRAIN_END = ec.TRAIN_START, ec.TRAIN_END
TEST_START, TEST_END = ec.TEST_START, ec.TEST_END
M_EVAL, T, STEP, TRAILING_DAYS, N_SIM = ec.M_EVAL, ec.T, ec.STEP, ec.TRAILING_DAYS, 200
MAIN_ML = 5.5

# (name, use_fault, fs, use_mc, use_aniso, sa, use_stai, tb, cl_kind)  cl_kind: None/ridge/convlstm
COMBOS = [
    ("baseline", False, 0.0, False, False, 0.0, False, 0.0, None),
    ("cl_ridge", False, 0.0, False, False, 0.0, False, 0.0, "ridge"),
    ("cl_convlstm", False, 0.0, False, False, 0.0, False, 0.0, "convlstm"),
    ("all_cl_convlstm", True, 15.0, True, True, 2.0, True, 0.5, "convlstm"),
]


def subset_metrics(exp_full, exp_bg, obs, mask, label):
    e = exp_full[mask]; o = obs[mask]; eb = exp_bg[mask]
    d_cell = float(np.mean((o - e) ** 2 / np.maximum(e, 1e-12))) if e.size else np.nan
    n_obs = int(o.sum()); n_exp = float(e.sum())
    rng = np.random.default_rng(42)
    s_obs = 0.0; s_sims = np.zeros(N_SIM)
    for k in range(len(e)):
        nt = int(o[k].sum())
        if nt <= 0:
            continue
        p = e[k].ravel() + 1e-15; p = p / p.sum()
        e_norm = nt * p
        s_obs += float(np.sum(o[k].ravel() * np.log(e_norm) - e_norm - gammaln(o[k].ravel() + 1.0)))
        sim_o = rng.multinomial(nt, p, size=N_SIM)
        s_sims += np.sum(sim_o * np.log(e_norm) - e_norm - gammaln(sim_o + 1.0), axis=1)
    delta_s = float(np.mean(s_sims <= s_obs)) if e.size else np.nan
    igpe = (hz.poisson_ll(o, e) - hz.poisson_ll(o, eb)) / max(float(o.sum()), 1.0)
    return {"subset": label, "n_windows": int(mask.sum()), "n_obs": n_obs, "n_exp": n_exp,
            "ratio_obs_exp": n_obs / n_exp if n_exp > 0 else np.nan,
            "d_cell_02": d_cell, "s_test_delta_S": delta_s,
            "s_test_pass": bool(0.025 <= delta_s <= 0.975), "igpe_vs_bg": igpe}


def run_eval(events, grid, prm, mu_bg_only, main_times, kw):
    cat = hz.Catalog(events, grid, prm.m_ref)
    cat_obs = hz.Catalog(events, grid, M_EVAL)
    bg_only = hz.HazardParams(**{**prm.to_dict(), "mu": mu_bg_only, "K": 0.0})
    t0s = hz.issue_times(TEST_START, TEST_END, STEP)
    h = np.timedelta64(int(round(T * 86400)), "s")
    t0s = t0s[t0s + h <= np.datetime64(TEST_END, "us")]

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

    out = {}
    for label, days in (("post30d", 30), ("post7d", 7), ("all", None)):
        if days is None:
            mask = np.ones(len(t0s), dtype=bool)
        else:
            lo = t0s - np.timedelta64(days, "D")
            mask = np.array([np.any((main_times >= l) & (main_times < t)) for l, t in zip(lo, t0s)])
        out[label] = subset_metrics(exp_full, exp_bg, obs, mask, label)
    out["_n_mainshocks_test"] = int(((main_times >= np.datetime64(TEST_START, "us"))
                                     & (main_times < np.datetime64(TEST_END, "us"))).sum())
    return out


def main():
    events = ec.load_events()
    print(f"Events(located): {len(events):,}")
    grid = hz.Grid()
    fault_prior, strike_grid = ec.load_priors(grid)
    mc_weight = ec.load_mc_weight(grid)

    main_ev = events[(events["ml"] >= MAIN_ML)
                     & events["lat"].between(21.0, 26.0) & events["lon"].between(119.0, 123.0)]
    main_times = main_ev["time"].to_numpy("datetime64[us]")
    print(f"Mainshocks ML>={MAIN_ML} (all period): {len(main_times)}")

    cl_models = {}
    for kind in ("ridge", "convlstm"):
        ce_prm = CL_ETASParams(m_ref=3.5, mu=1.0, K=0.1, alpha=0.8, c=0.01, p=1.1,
                               sigma_bg=1.0, sigma_st=0.5, floor_frac=0.05, lookback_days=365.0,
                               cl_lookback_days=30.0, cl_l2=1.0, cl_enable=True,
                               cl_model_type=kind, cl_epochs=30)
        m = CL_ETASModel(ce_prm)
        print(f"Fitting CL model: {kind} ...")
        m.fit(events, grid, TRAIN_START, TRAIN_END)
        cl_models[kind] = m
        print(f"  {kind} fit done")

    results = []
    for (name, use_fp, fs, use_mc, use_aniso, sa, use_stai, tb, cl_kind) in COMBOS:
        print(f"\n=== {name} ===")
        base = hz.HazardParams(m_ref=3.5, fault_sigma=fs if use_fp else 0.0,
                               sigma_aniso=sa if use_aniso else 0.0,
                               tb_days=tb if use_stai else 0.0,
                               sigma_bg=1.0, sigma_st=0.5, alpha=0.4, p=1.1,
                               d_frac=0.0, deep_km=0.0, young_days=0.0, boost_amp=1.0,
                               floor_frac=0.05, lookback_days=365.0)
        fp = fault_prior if use_fp else None
        sg = strike_grid if use_aniso else None
        mw = mc_weight if use_mc else None
        td = tb if use_stai else 0.0
        cm = cl_models.get(cl_kind) if cl_kind else None
        prm, info = ec.fit_fixed(events, grid, base, fault_prior=fp, mc_weight=mw,
                                 strike_deg_grid=sg, tb_days=td)
        print(f"  fit: b={prm.b:.3f} mu={prm.mu:.3f} K={prm.K:.4g}")
        kw = dict(fault_prior=fp, mc_weight=mw, strike_deg_grid=sg, tb_days=td, cl_etas_model=cm)
        r = run_eval(events, grid, prm, info["mu_bg_only"], main_times, kw)
        r["combo"] = name
        results.append(r)
        for lab in ("post30d", "post7d", "all"):
            s = r[lab]
            mark = "PASS" if s["s_test_pass"] else "FAIL"
            print(f"  [{lab}] win={s['n_windows']} obs={s['n_obs']} delta_S={s['s_test_delta_S']:.4f} {mark} "
                  f"D_cell={s['d_cell_02']:.2f} IGPE={s['igpe_vs_bg']:+.4f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# Post-Mainshock Conditional Evaluation (A1)", "",
             f"- Train: {TRAIN_START} ~ {TRAIN_END} (fixed shape params)",
             f"- Test: {TEST_START} ~ {TEST_END}, ML>={M_EVAL}, 7-day windows",
             f"- Mainshocks ML>={MAIN_ML} in test period: {results[0]['_n_mainshocks_test']}",
             "- Primary subset: window issued within 30d after a mainshock; secondary: within 7d",
             f"- S-test MC: {N_SIM} sims, pass range [0.025, 0.975]", ""]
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
