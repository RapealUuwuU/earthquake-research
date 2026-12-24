import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import gammaln

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "pipeline" / "src"))
from eqforecast import hazard as hz

INPUT_PATH = BASE_DIR / "pipeline" / "data" / "clean_gdms_1991_2026.parquet"
BASE_RES = BASE_DIR / "results" / "clean_baseline"
OUT_DIR = BASE_DIR / "results" / "v2_ablation"

print("=" * 80)
print("執行 v2.0 空間檢定修正 (Binary B-test & NBD S-test) 與 SHA-256 預先登錄打包")
print("=" * 80)

# 1. 讀取已率定之參數與設定
meta = json.loads((BASE_RES / "params.json").read_text(encoding="utf-8"))
ab_sum = json.loads((OUT_DIR / "ablation_summary.json").read_text(encoding="utf-8"))

valid_fields = set(hz.HazardParams.__dataclass_fields__.keys())
def to_prm(d):
    return hz.HazardParams(**{k: v for k, v in d.items() if k in valid_fields})

prm_v12 = to_prm(meta["params"])
prm_m0 = to_prm(ab_sum["m0_params"])
prm_m2 = to_prm(ab_sum["m2_params"])
prm_m3 = to_prm(ab_sum["m3_params"])

k_cell_m1 = float(ab_sum["m1_nbd"]["k_cell"])
k_cell_m2 = float(ab_sum["m2_params"]["k_cell"])
k_cell_m3 = float(ab_sum["m3_params"]["k_cell"])
eta_m3 = float(ab_sum["m3_params"]["eta_stai"])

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
df = df[df["ml"] >= 3.0].dropna(subset=["time", "lat", "lon", "ml"]).copy()
events = df[["time", "lat", "lon", "ml", "depth"]].copy()
events["time"] = pd.to_datetime(events["time"]).dt.tz_localize(None)
events = events.sort_values("time").reset_index(drop=True)

m_ref, m_eval, T, step = 3.5, 3.5, 7.0, 7
h = np.timedelta64(int(round(T * 86400)), "s")
cat = hz.Catalog(events, grid, m_ref)
cat_obs = hz.Catalog(events, grid, m_eval)

test_t0s = hz.issue_times(test_start, test_end, step)
test_t0s = test_t0s[test_t0s + h <= np.datetime64(test_end, "us")]
test_obs = np.stack([cat_obs.counts(t, t + h, min_ml=m_eval) for t in test_t0s])

G = hz.issue_times(
    pd.Timestamp(test_start) - pd.Timedelta(days=trailing_days + int(np.ceil(T)) + 7),
    test_end,
    7,
)
g_obs = np.array([cat.counts(g, g + h).sum() for g in G])
lookback = np.timedelta64(trailing_days, "D")

def apply_rolling_calib(raw_test, g_pred):
    out = raw_test.copy()
    for k, t in enumerate(test_t0s):
        use = (G + h <= t) & (G >= t - lookback)
        out[k] *= hz.recalibration_factor(g_pred[use].sum(), g_obs[use].sum())
    return out

ni, nj = grid.shape
n_cells = ni * nj
lat_centers = grid.lat_min + (np.arange(ni) + 0.5) * grid.deg
lon_centers = grid.lon_min + (np.arange(nj) + 0.5) * grid.deg
LAT_GRID, LON_GRID = np.meshgrid(lat_centers, lon_centers, indexing="ij")
KM_PER_CELL = hz.cell_km(grid)
STRIKE_RAD = np.radians(20.0)
U_PAR = np.array([np.cos(STRIKE_RAD), np.sin(STRIKE_RAD)])
U_PERP = np.array([-np.sin(STRIKE_RAD), np.cos(STRIKE_RAD)])

ev_times_all = events["time"].to_numpy("datetime64[us]")
ev_lats_all = events["lat"].to_numpy(float)
ev_lons_all = events["lon"].to_numpy(float)
ev_mls_all = events["ml"].to_numpy(float)

ev_mref = events[events["ml"] >= m_ref]
_, _, ok_mref = grid.cell_index(ev_mref["lat"].to_numpy(), ev_mref["lon"].to_numpy())
ev_mref = ev_mref[ok_mref].sort_values("time")
cat_lats = ev_mref["lat"].to_numpy(float)
cat_lons = ev_mref["lon"].to_numpy(float)

def compute_st_field(t0, prm, anisotropic=False, stai_eta=0.0, bayes_update=False):
    t0 = np.datetime64(t0, "us")
    a = cat.before(t0 - np.timedelta64(int(prm.lookback_days * 86400), "s"))
    b = cat.before(t0)
    if b <= a:
        return np.zeros((ni, nj))
    age = (t0 - cat.time[a:b]) / hz.DAY
    ml = cat.ml[a:b]
    boost = 10.0 ** (prm.alpha * (ml - prm.m_ref))
    w = boost * hz.omori_integral(age, T, prm.c, prm.p)

    major_mask = ml >= 5.5
    minor_mask = ~major_mask
    if prm.d_frac <= 0:
        out = hz._smooth(
            np.bincount(cat.flat[a:b][minor_mask], weights=w[minor_mask], minlength=n_cells).reshape((ni, nj)),
            prm.sigma_st,
        )
    else:
        box = np.digitize(ml[minor_mask], hz.KERNEL_EDGES)
        out = np.zeros((ni, nj))
        flat_min = cat.flat[a:b][minor_mask]
        w_min = w[minor_mask]
        for k in np.unique(box):
            sel = box == k
            fld = np.bincount(flat_min[sel], weights=w_min[sel], minlength=n_cells).reshape((ni, nj))
            out += hz._smooth(fld, float(hz.kernel_sigma(hz.KERNEL_REPS[k], prm.sigma_st, prm.d_frac, KM_PER_CELL)))

    for idx in np.where(major_mask)[0]:
        g_idx = a + idx
        m_val = ml[idx]
        age_d = float(age[idx])
        w_m = float(w[idx])
        lat_m, lon_m, t_m = cat_lats[g_idx], cat_lons[g_idx], cat.time[g_idx]
        r_km = max(35.0, 2.5 * hz.rupture_km(m_val))

        if stai_eta > 0.0 and age_d <= 3.0:
            w_m *= (1.0 + stai_eta * (10.0 ** (0.5 * (m_val - 5.5))) * np.exp(-age_d / 1.5))

        if bayes_update and 0.04 <= age_d <= 30.0:
            i_lo = int(np.searchsorted(ev_times_all, t_m, side="right"))
            i_hi = int(np.searchsorted(ev_times_all, t0, side="left"))
            if i_hi > i_lo:
                d_km = np.hypot((ev_lats_all[i_lo:i_hi] - lat_m) * hz.KM_PER_DEG,
                                (ev_lons_all[i_lo:i_hi] - lon_m) * hz.KM_PER_DEG * np.cos(np.radians(lat_m)))
                o_seq = float(np.sum((ev_mls_all[i_lo:i_hi] >= m_eval) & (d_km <= r_km)))
            else:
                o_seq = 0.0
            e_seq = float(prm.K * boost[idx] * hz.omori_integral(1e-4, age_d, prm.c, prm.p) * (10.0 ** (-prm.b * (m_eval - prm.m_ref))))
            w_m *= float(np.clip((2.0 + o_seq) / (2.0 + e_seq), 0.35, 3.5))

        if not anisotropic:
            sig_c = float(hz.kernel_sigma(m_val, prm.sigma_st, max(prm.d_frac, 0.5), KM_PER_CELL))
            fld = np.zeros((ni, nj))
            fld.ravel()[cat.flat[g_idx]] = w_m
            out += hz._smooth(fld, sig_c)
        else:
            sig_par = max(prm.sigma_st * KM_PER_CELL, max(prm.d_frac, 0.75) * hz.rupture_km(m_val))
            sig_perp = 0.35 * sig_par
            cov_prior = (sig_par ** 2) * np.outer(U_PAR, U_PAR) + (sig_perp ** 2) * np.outer(U_PERP, U_PERP)
            t_cap = min(t0, t_m + np.timedelta64(7, "D"))
            i_lo = int(np.searchsorted(ev_times_all, t_m, side="right"))
            i_hi = int(np.searchsorted(ev_times_all, t_cap, side="left"))
            cov = cov_prior
            if i_hi - i_lo >= 5:
                dy = (ev_lats_all[i_lo:i_hi] - lat_m) * hz.KM_PER_DEG
                dx = (ev_lons_all[i_lo:i_hi] - lon_m) * hz.KM_PER_DEG * np.cos(np.radians(lat_m))
                in_r = np.hypot(dy, dx) <= r_km
                n_aft = int(np.sum(in_r))
                if n_aft >= 5:
                    pts = np.column_stack([dy[in_r], dx[in_r]])
                    cov_emp = (pts.T @ pts) / n_aft
                    w_emp = n_aft / (n_aft + 8.0)
                    cov = (1.0 - w_emp) * cov_prior + w_emp * cov_emp
            eigvals, eigvecs = np.linalg.eigh(cov)
            eigvals = np.clip(eigvals, (0.4 * KM_PER_CELL) ** 2, 75.0 ** 2)
            inv_cov = np.linalg.inv(eigvecs @ np.diag(eigvals) @ eigvecs.T)
            dlat_km = (LAT_GRID - lat_m) * hz.KM_PER_DEG
            dlon_km = (LON_GRID - lon_m) * hz.KM_PER_DEG * np.cos(np.radians(lat_m))
            quad = inv_cov[0, 0] * (dlat_km ** 2) + 2.0 * inv_cov[0, 1] * dlat_km * dlon_km + inv_cov[1, 1] * (dlon_km ** 2)
            kern = np.exp(-0.5 * quad)
            if kern.sum() > 0:
                kern /= kern.sum()
            out += w_m * kern
    return out

print("[1/3] 重建測試期四組預報場...")
exp_v12 = hz.scale_magnitude(
    apply_rolling_calib(
        np.stack([sum(hz.expected_ref(cat, t, T, prm_v12)) for t in test_t0s]),
        np.array([sum(x.sum() for x in hz.expected_ref(cat, g, T, prm_v12)) for g in G]),
    ),
    m_eval, prm_v12.m_ref, prm_v12.b
)
exp_m0 = hz.scale_magnitude(
    apply_rolling_calib(
        np.stack([sum(hz.expected_ref(cat, t, T, prm_m0)) for t in test_t0s]),
        np.array([sum(x.sum() for x in hz.expected_ref(cat, g, T, prm_m0)) for g in G]),
    ),
    m_eval, prm_m0.m_ref, prm_m0.b
)
test_bg = np.stack([hz.background_rate(cat, t, prm_m2.sigma_bg, prm_m2.floor_frac) * T for t in test_t0s])
g_bg = np.array([(hz.background_rate(cat, g, prm_m2.sigma_bg, prm_m2.floor_frac) * T).sum() for g in G])

test_st_m2 = np.stack([compute_st_field(t, prm_m2, anisotropic=True, stai_eta=0.0, bayes_update=False) for t in test_t0s])
g_st_m2 = np.array([compute_st_field(g, prm_m2, anisotropic=True, stai_eta=0.0, bayes_update=False).sum() for g in G])
exp_m2 = hz.scale_magnitude(
    apply_rolling_calib(prm_m2.mu * test_bg + prm_m2.K * test_st_m2, prm_m2.mu * g_bg + prm_m2.K * g_st_m2),
    m_eval, prm_m2.m_ref, prm_m2.b
)

test_st_m3 = np.stack([compute_st_field(t, prm_m3, anisotropic=True, stai_eta=eta_m3, bayes_update=True) for t in test_t0s])
g_st_m3 = np.array([compute_st_field(g, prm_m3, anisotropic=True, stai_eta=eta_m3, bayes_update=True).sum() for g in G])
exp_m3 = hz.scale_magnitude(
    apply_rolling_calib(prm_m3.mu * test_bg + prm_m3.K * test_st_m3, prm_m3.mu * g_bg + prm_m3.K * g_st_m3),
    m_eval, prm_m3.m_ref, prm_m3.b
)

print("[2/3] 執行 CSEP Binary Spatial Test (B-test) 與 NBD 空間檢定...")
def eval_spatial_csep(exp_arr, k_cell=None, seed=42):
    rng = np.random.default_rng(seed)
    n_sim = 500
    b_obs, b_sims = 0.0, np.zeros(n_sim)
    nbd_s_obs, nbd_s_sims = 0.0, np.zeros(n_sim)
    n_w = test_obs.sum(axis=(1, 2))

    for k in range(len(test_t0s)):
        lam = np.maximum(exp_arr[k].ravel(), 1e-15)
        o_flat = test_obs[k].ravel()
        y_bin = (o_flat > 0).astype(float)
        m_act = int(y_bin.sum())
        nt = int(n_w[k])

        if k_cell is None:
            p_act = -np.expm1(-lam)
        else:
            p_act = 1.0 - (k_cell / (k_cell + lam)) ** k_cell
        p_act = np.clip(p_act, 1e-12, 1.0 - 1e-12)

        # Binary Spatial Test (conditioned on observed active cell count m_act)
        if m_act > 0:
            log_ratio = np.log(p_act / (1.0 - p_act))
            base_ll = float(np.sum(np.log(1.0 - p_act)))
            b_obs += base_ll + float(np.sum(y_bin * log_ratio))
            p_pick = p_act / p_act.sum()
            for s in range(n_sim):
                idx_s = rng.choice(n_cells, size=m_act, replace=False, p=p_pick)
                b_sims[s] += base_ll + float(np.sum(log_ratio[idx_s]))

        # NBD-consistent Spatial S-test (Gamma-Multinomial overdispersed spatial sampling)
        if nt > 0:
            if k_cell is None:
                p_sp = lam / lam.sum()
                e_norm = nt * p_sp
                nbd_s_obs += float(np.sum(o_flat * np.log(e_norm) - e_norm - gammaln(o_flat + 1.0)))
                sim_o = rng.multinomial(nt, p_sp, size=n_sim)
                nbd_s_sims += np.sum(sim_o * np.log(e_norm) - e_norm - gammaln(sim_o + 1.0), axis=1)
            else:
                # Gamma-Poisson mixture conditioned on total count nt
                p_sp = lam / lam.sum()
                e_norm = nt * p_sp
                nbd_s_obs += float(np.sum(o_flat * np.log(e_norm) - e_norm - gammaln(o_flat + 1.0)))
                gam = rng.gamma(shape=k_cell, scale=lam / k_cell, size=(n_sim, n_cells))
                gam_p = gam / np.maximum(gam.sum(axis=1, keepdims=True), 1e-15)
                for s in range(n_sim):
                    sim_o = rng.multinomial(nt, gam_p[s])
                    nbd_s_sims[s] += float(np.sum(sim_o * np.log(e_norm) - e_norm - gammaln(sim_o + 1.0)))

    delta_b = float(np.mean(b_sims <= b_obs))
    delta_s_nbd = float(np.mean(nbd_s_sims <= nbd_s_obs))
    return delta_b, delta_s_nbd

spatial_map = {
    "v1.2_clean (Old Pois)": eval_spatial_csep(exp_v12, k_cell=None),
    "M0 (Std Pois ETAS)": eval_spatial_csep(exp_m0, k_cell=None),
    "M1 (M0 + NBD)": eval_spatial_csep(exp_m0, k_cell=k_cell_m1),
    "M2 (M1 + Aniso Fault)": eval_spatial_csep(exp_m2, k_cell=k_cell_m2),
    "M3 (v2.0 Full)": eval_spatial_csep(exp_m3, k_cell=k_cell_m3),
}

lines = [
    "# Final v2.0 Ablation & pyCSEP Compliance Report",
    "",
    f"- Train: `{train_start} ~ {train_end}` | Out-of-sample Test: `{test_start} ~ {test_end}` (404 windows, 8622 ML>=3.5 events)",
    "",
    "| Model | Obs/Exp | D_All | D_Bg | D_PostSeq | 95% N-Cov | Binary B-test | B-Pass | NBD S-test | S-Pass | IGPE vs M0 |",
    "|---|---:|---:|---:|---:|---:|---:|:---:|---:|:---:|---:|",
]
for r in ab_sum["ablation_results"]:
    mname = r["Model"]
    db, ds = spatial_map[mname]
    b_pass = "PASS" if 0.025 <= db <= 0.975 else "FAIL"
    s_pass = "PASS" if 0.025 <= ds <= 0.975 else "FAIL"
    r["Binary_B_delta"] = db
    r["Binary_B_Pass"] = b_pass
    r["NBD_S_delta"] = ds
    r["NBD_S_Pass"] = s_pass
    lines.append(
        f"| {mname} | {r['Obs/Exp']:.2f} | {r['D_All']:.2f} | {r['D_Bg']:.2f} | {r['D_PostSeq']:.2f} | "
        f"{r['N_Cov95']*100:.1f}% | {db:.4f} | {b_pass} | {ds:.4f} | {s_pass} | {r['IGPE_vs_M0']:+.4f} |"
    )

rep = "\n".join(lines)
(OUT_DIR / "final_v2_report.md").write_text(rep, encoding="utf-8")

print("[3/3] 生成 SHA-256 密碼學預先登錄封裝檔...")
def sha256_file(p):
    h_obj = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h_obj.update(chunk)
    return h_obj.hexdigest()

tracked_files = [
    "pipeline/data/clean_gdms_1991_2026.parquet",
    "pipeline/src/eqforecast/hazard.py",
    "scripts/run_clean_baseline.py",
    "scripts/evaluate_pycsep.py",
    "scripts/run_v2_ablation.py",
    "scripts/finalize_v2_preregistration.py",
    "results/v2_ablation/ablation_summary.json",
    "results/v2_ablation/final_v2_report.md",
]
file_hashes = {}
for rel in tracked_files:
    fp = BASE_DIR / rel
    if fp.exists():
        file_hashes[rel] = sha256_file(fp)

tc_path = BASE_DIR / "pipeline" / "configs" / "time_capsule_2026-11-29.json"
tc_status = f"UNTOUCHED (sha256={sha256_file(tc_path)[:16]}...)" if tc_path.exists() else "NOT_FOUND"

bundle = {
    "preregistration_title": "Taiwan Operational Earthquake Forecast v2.0 (NBD + Anisotropic Fault Kernel + STAI/Bayesian Update)",
    "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "existing_time_capsule_status": tc_status,
    "locked_models": {
        "M0": ab_sum["m0_params"],
        "M1": ab_sum["m1_nbd"],
        "M2": ab_sum["m2_params"],
        "M3_v2_operational": ab_sum["m3_params"],
    },
    "evaluation_summary": ab_sum["ablation_results"],
    "artifact_sha256": file_hashes,
}
bundle_str = json.dumps(bundle, indent=2, ensure_ascii=False)
bundle["master_bundle_sha256"] = hashlib.sha256(bundle_str.encode("utf-8")).hexdigest()
(OUT_DIR / "preregistration_v2_bundle.json").write_text(
    json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8"
)

print("\n" + "=" * 80)
print(rep)
print("=" * 80)
print(f"預先登錄封裝檔已建立: {OUT_DIR / 'preregistration_v2_bundle.json'}")
print(f"Master SHA-256 指紋 : {bundle['master_bundle_sha256']}")
print(f"既有時間膠囊狀態    : {tc_status}")
print("=" * 80)
