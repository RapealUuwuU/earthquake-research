import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "pipeline" / "src"))
from eqforecast import hazard as hz

INPUT_PATH = BASE_DIR / "pipeline" / "data" / "clean_gdms_1991_2026.parquet"
OUT_DIR = BASE_DIR / "results" / "clean_baseline"

meta = json.loads((OUT_DIR / "params.json").read_text(encoding="utf-8"))
prm = hz.HazardParams(**meta["params"])
info = meta["fit_info"]
gcfg = meta["grid"]
grid = hz.Grid(
    lat_min=gcfg["lat_min"],
    lat_max=gcfg["lat_max"],
    lon_min=gcfg["lon_min"],
    lon_max=gcfg["lon_max"],
    deg=gcfg["deg"],
)
train_start, train_end = meta["train_period"]
test_start, test_end = meta["test_period"]
trailing_days = int(meta.get("calibration_trailing_days", 730))

df = pd.read_parquet(INPUT_PATH)
df["time"] = pd.to_datetime(df["time"])
df = df[(df["time"] >= train_start) & (df["time"] <= test_end)]
df = df[df["ml"] >= 3.0].dropna(subset=["time", "lat", "lon", "ml"])
events = df[["time", "lat", "lon", "ml", "depth"]].copy()
events["time"] = pd.to_datetime(events["time"]).dt.tz_localize(None)

m_eval = 3.5
T = 7.0
step = 7
h = np.timedelta64(int(round(T * 86400)), "s")
cat = hz.Catalog(events, grid, prm.m_ref)
cat_obs = hz.Catalog(events, grid, m_eval)
bg_only = hz.HazardParams(**{**prm.to_dict(), "mu": info["mu_bg_only"], "K": 0.0})

t0s = hz.issue_times(test_start, test_end, step)
t0s = t0s[t0s + h <= np.datetime64(test_end, "us")]

full_raw, bg_raw = [], []
for t in t0s:
    a, b = hz.expected_ref(cat, t, T, prm)
    full_raw.append(a + b)
    bg_raw.append(hz.expected_ref(cat, t, T, bg_only)[0])
full_raw = np.stack(full_raw)
bg_raw = np.stack(bg_raw)

lookback = np.timedelta64(trailing_days, "D")
G = hz.issue_times(
    pd.Timestamp(test_start) - pd.Timedelta(days=trailing_days + int(np.ceil(T)) + 7),
    test_end,
    7,
)
g_obs = np.array([cat.counts(g, g + h).sum() for g in G])
g_full = np.array([sum(x.sum() for x in hz.expected_ref(cat, g, T, prm)) for g in G])
g_bg = np.array([hz.expected_ref(cat, g, T, bg_only)[0].sum() for g in G])

full = full_raw.copy()
bgo = bg_raw.copy()
for k, t in enumerate(t0s):
    use = (G + h <= t) & (G >= t - lookback)
    full[k] *= hz.recalibration_factor(g_full[use].sum(), g_obs[use].sum())
    bgo[k] *= hz.recalibration_factor(g_bg[use].sum(), g_obs[use].sum())

exp_full = hz.scale_magnitude(full, m_eval, prm.m_ref, prm.b)
exp_bg = hz.scale_magnitude(bgo, m_eval, prm.m_ref, prm.b)
obs = np.stack([cat_obs.counts(t, t + h, min_ml=m_eval) for t in t0s])

m55_times = events.loc[events["ml"] >= 5.5, "time"].values.astype("datetime64[us]")
pre_14d = np.timedelta64(14, "D")
is_post_seq = np.array([np.any((m55_times >= t - pre_14d) & (m55_times < t)) for t in t0s])
is_in_week = np.array([np.any((m55_times >= t) & (m55_times < t + h)) for t in t0s])
is_any_seq = is_post_seq | is_in_week
is_bg_win = ~is_any_seq

exp_01 = np.repeat(np.repeat(exp_full / 4.0, 2, axis=1), 2, axis=2)
grid_01 = hz.Grid(
    lat_min=gcfg["lat_min"],
    lat_max=gcfg["lat_max"],
    lon_min=gcfg["lon_min"],
    lon_max=gcfg["lon_max"],
    deg=0.1,
)
cat_obs_01 = hz.Catalog(events, grid_01, m_eval)
obs_01 = np.stack([cat_obs_01.counts(t, t + h, min_ml=m_eval) for t in t0s])

def calc_metrics(mask, label):
    e_sub = exp_full[mask]
    o_sub = obs[mask]
    e01_sub = exp_01[mask]
    o01_sub = obs_01[mask]
    lam_w = e_sub.sum(axis=(1, 2))
    n_w = o_sub.sum(axis=(1, 2))

    d_win = float(np.mean((n_w - lam_w) ** 2 / np.maximum(lam_w, 1e-12)))
    d_cell_02 = float(np.mean((o_sub - e_sub) ** 2 / np.maximum(e_sub, 1e-12)))
    d_cell_01 = float(np.mean((o01_sub - e01_sub) ** 2 / np.maximum(e01_sub, 1e-12)))

    n_tot = int(n_w.sum())
    lam_tot = float(lam_w.sum())
    ratio = n_tot / lam_tot if lam_tot > 0 else np.nan
    q_pois_tot = float(stats.poisson.cdf(n_tot, lam_tot))

    lo_p = stats.poisson.ppf(0.025, lam_w)
    hi_p = stats.poisson.ppf(0.975, lam_w)
    cov_pois = float(np.mean((n_w >= lo_p) & (n_w <= hi_p)))

    def nbd_nll(log_k):
        k_val = np.exp(log_k)
        p_val = k_val / (k_val + lam_w)
        return -float(np.sum(stats.nbinom.logpmf(n_w, k_val, p_val)))
    res = minimize_scalar(nbd_nll, bounds=(-5.0, 10.0), method="bounded")
    k_hat = float(np.exp(res.x))
    p_hat = k_hat / (k_hat + lam_w)
    lo_nb = stats.nbinom.ppf(0.025, k_hat, p_hat)
    hi_nb = stats.nbinom.ppf(0.975, k_hat, p_hat)
    cov_nbd = float(np.mean((n_w >= lo_nb) & (n_w <= hi_nb)))
    ll_pois = float(np.sum(stats.poisson.logpmf(n_w, lam_w)))
    ll_nbd = -float(res.fun)

    return {
        "label": label,
        "n_win": int(mask.sum()),
        "n_obs": n_tot,
        "n_exp": lam_tot,
        "ratio": ratio,
        "d_win": d_win,
        "d_cell_02": d_cell_02,
        "d_cell_01": d_cell_01,
        "q_pois_tot": q_pois_tot,
        "cov_pois": cov_pois,
        "k_nbd": k_hat,
        "cov_nbd": cov_nbd,
        "dll_nbd": ll_nbd - ll_pois,
    }

rows = [
    calc_metrics(np.ones(len(t0s), dtype=bool), "All Windows (2019-2026/09)"),
    calc_metrics(is_bg_win, "Background Windows (No M>=5.5)"),
    calc_metrics(is_post_seq, "Post-Mainshock Seq (M>=5.5 in -14d..0d)"),
    calc_metrics(is_in_week, "Mainshock Initiation (M>=5.5 in 0d..+7d)"),
]

rng = np.random.default_rng(42)
n_sim = 500
s_obs = 0.0
s_sims = np.zeros(n_sim)
for k in range(len(t0s)):
    nt = int(obs[k].sum())
    if nt <= 0:
        continue
    p = exp_full[k].ravel() + 1e-15
    p = p / p.sum()
    e_norm = nt * p
    o_flat = obs[k].ravel()
    s_obs += float(np.sum(o_flat * np.log(e_norm) - e_norm - gammaln(o_flat + 1.0)))
    sim_o = rng.multinomial(nt, p, size=n_sim)
    s_sims += np.sum(sim_o * np.log(e_norm) - e_norm - gammaln(sim_o + 1.0), axis=1)
s_quantile = float(np.mean(s_sims <= s_obs))

n_ev_tot = float(obs.sum())
ll_full = hz.poisson_ll(obs, exp_full)
ll_bg = hz.poisson_ll(obs, exp_bg)
igpe_vs_bg = (ll_full - ll_bg) / n_ev_tot

lines = [
    "# pyCSEP Evaluation Report: Clean Baseline v1.2_clean",
    "",
    f"- Test period: {test_start} ~ {test_end} ({len(t0s)} non-overlapping 7-day windows)",
    f"- Target: ML >= {m_eval} ({int(n_ev_tot)} events)",
    f"- Native grid: 0.2 deg (35x20 = 700 cells); Downscaled grid: 0.1 deg (70x40 = 2800 cells, rate conserved)",
    "",
    "## 1. Dispersion D & Count Calibration (All vs Background vs Sequence)",
    "",
    "| Subset | Windows | Obs N | Exp Lambda | Obs/Exp | D_window | D_cell (0.2) | D_cell (0.1) | Pois 95% Cov | NBD k | NBD 95% Cov | dLL (NBD-Pois) |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for r in rows:
    lines.append(
        f"| {r['label']} | {r['n_win']} | {r['n_obs']} | {r['n_exp']:.1f} | {r['ratio']:.2f} | "
        f"{r['d_win']:.2f} | {r['d_cell_02']:.2f} | {r['d_cell_01']:.2f} | "
        f"{r['cov_pois']*100:.1f}% | {r['k_nbd']:.3f} | {r['cov_nbd']*100:.1f}% | {r['dll_nbd']:+.1f} |"
    )

lines.extend([
    "",
    "## 2. CSEP Spatial S-test & Information Gain",
    "",
    f"- Spatial S-test observed log-likelihood: {s_obs:.1f}",
    f"- Spatial S-test quantile delta_S: {s_quantile:.4f} (pass range: [0.025, 0.975])",
    f"- Information Gain vs Background-only (IGPE): {igpe_vs_bg:+.4f} nat/event",
])

report = "\n".join(lines)
(OUT_DIR / "pycsep_report.md").write_text(report, encoding="utf-8")
print("\n" + "=" * 80)
print(report)
print("=" * 80)
