import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize, minimize_scalar
from scipy.special import gammaln

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "pipeline" / "src"))
from eqforecast import hazard as hz

INPUT_PATH = BASE_DIR / "pipeline" / "data" / "clean_gdms_1991_2026.parquet"
BASE_DIR_RES = BASE_DIR / "results" / "clean_baseline"
OUT_DIR = BASE_DIR / "results" / "v2_ablation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

t_start_all = time.time()
print("=" * 80)
print("啟動 v2.0 嵌套消融實驗 (v1.2_clean vs M0 -> M1 -> M2 -> M3)")
print("=" * 80)

# 1. 載入乾淨目錄與網格設定
meta = json.loads((BASE_DIR_RES / "params.json").read_text(encoding="utf-8"))
prm_v12 = hz.HazardParams(**meta["params"])
info_v12 = meta["fit_info"]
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

m_ref = 3.5
m_eval = 3.5
T = 7.0
step = 7
h = np.timedelta64(int(round(T * 86400)), "s")

cat = hz.Catalog(events, grid, m_ref)
cat_all3 = hz.Catalog(events, grid, 3.0)
cat_obs = hz.Catalog(events, grid, m_eval)

# 2. 率定 M0（放寬 p 上限至 2.0 並開啟規模相依破裂半徑 d_frac）
print("[1/5] 正在訓練期 (1991-2018) 率定 M0 參數...")
prm_m0, _, info_m0 = hz.fit(
    events,
    grid,
    train_start,
    train_end,
    m_ref=m_ref,
    horizon_days=T,
    alphas=(0.2, 0.4, 0.6, 0.8, 1.0),
    ps=(1.0, 1.2, 1.4, 1.6, 1.8, 2.0),
    sigmas_st=(0.25, 0.5),
    sigmas_bg=(0.5, 1.0),
    d_fracs=(0.0, 0.5, 1.0),
    deep_kms=(0.0,),
)
print(f"  M0 最佳參數: mu={prm_m0.mu:.3f}, K={prm_m0.K:.4f}, alpha={prm_m0.alpha}, p={prm_m0.p}, d_frac={prm_m0.d_frac}")

# 準備訓練期與測試期時間窗
train_t0s = hz.issue_times(train_start, train_end, step)
train_t0s = train_t0s[train_t0s + h <= np.datetime64(train_end, "us")]
train_obs = np.stack([cat_obs.counts(t, t + h, min_ml=m_eval) for t in train_t0s])

test_t0s = hz.issue_times(test_start, test_end, step)
test_t0s = test_t0s[test_t0s + h <= np.datetime64(test_end, "us")]
test_obs = np.stack([cat_obs.counts(t, t + h, min_ml=m_eval) for t in test_t0s])

# 滾動校準時間軸 G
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

# 3. 預先建立 M2 / M3 所需的斷層各向異性核與序列動態產率計算器
ni, nj = grid.shape
n_cells = ni * nj
lat_centers = grid.lat_min + (np.arange(ni) + 0.5) * grid.deg
lon_centers = grid.lon_min + (np.arange(nj) + 0.5) * grid.deg
LAT_GRID, LON_GRID = np.meshgrid(lat_centers, lon_centers, indexing="ij")
KM_PER_CELL = hz.cell_km(grid)
KM_LAT = grid.deg * hz.KM_PER_DEG
KM_LON = grid.deg * hz.KM_PER_DEG * np.cos(np.radians(0.5 * (grid.lat_min + grid.lat_max)))

# 台灣主要構造走向先驗 (N20E)
STRIKE_RAD = np.radians(20.0)
U_PAR = np.array([np.cos(STRIKE_RAD), np.sin(STRIKE_RAD)])
U_PERP = np.array([-np.sin(STRIKE_RAD), np.cos(STRIKE_RAD)])

ev_times_all = events["time"].to_numpy("datetime64[us]")
ev_lats_all = events["lat"].to_numpy(float)
ev_lons_all = events["lon"].to_numpy(float)
ev_mls_all = events["ml"].to_numpy(float)

# 預先提取所有 M>=5.5 主震索引，加速運算
cat_lats = np.zeros(len(cat))
cat_lons = np.zeros(len(cat))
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

    # 小規模事件：標準向量化平滑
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

    # M>=5.5 主震：套用各向異性橢圓核 + STAI 補償 + 線上貝氏產率更新
    major_indices = np.where(major_mask)[0]
    for idx in major_indices:
        g_idx = a + idx
        m_val = ml[idx]
        age_d = float(age[idx])
        w_m = float(w[idx])
        lat_m = cat_lats[g_idx]
        lon_m = cat_lons[g_idx]
        t_m = cat.time[g_idx]
        r_km = max(35.0, 2.5 * hz.rupture_km(m_val))

        # (A) M3: 短期餘震不完整性 (STAI) 補償
        if stai_eta > 0.0 and age_d <= 3.0:
            w_m *= (1.0 + stai_eta * (10.0 ** (0.5 * (m_val - 5.5))) * np.exp(-age_d / 1.5))

        # (B) M3: 線上共軛貝氏產率更新 (僅使用 t_m 到 t0 之間已觀測之序列)
        if bayes_update and 0.04 <= age_d <= 30.0:
            i_lo = int(np.searchsorted(ev_times_all, t_m, side="right"))
            i_hi = int(np.searchsorted(ev_times_all, t0, side="left"))
            if i_hi > i_lo:
                sub_ml = ev_mls_all[i_lo:i_hi]
                sub_lat = ev_lats_all[i_lo:i_hi]
                sub_lon = ev_lons_all[i_lo:i_hi]
                d_km = np.hypot((sub_lat - lat_m) * hz.KM_PER_DEG, (sub_lon - lon_m) * hz.KM_PER_DEG * np.cos(np.radians(lat_m)))
                o_seq = float(np.sum((sub_ml >= m_eval) & (d_km <= r_km)))
            else:
                o_seq = 0.0
            e_seq = float(prm.K * boost[idx] * hz.omori_integral(1e-4, age_d, prm.c, prm.p) * (10.0 ** (-prm.b * (m_eval - prm.m_ref))))
            gamma_seq = float(np.clip((2.0 + o_seq) / (2.0 + e_seq), 0.35, 3.5))
            w_m *= gamma_seq

        if not anisotropic:
            sig_c = float(hz.kernel_sigma(m_val, prm.sigma_st, max(prm.d_frac, 0.5), KM_PER_CELL))
            fld = np.zeros((ni, nj))
            fld.ravel()[cat.flat[g_idx]] = w_m
            out += hz._smooth(fld, sig_c)
        else:
            sig_par = max(prm.sigma_st * KM_PER_CELL, max(prm.d_frac, 0.75) * hz.rupture_km(m_val))
            sig_perp = 0.35 * sig_par
            cov_prior = (sig_par ** 2) * np.outer(U_PAR, U_PAR) + (sig_perp ** 2) * np.outer(U_PERP, U_PERP)

            # 嚴格使用 t0 之前的早期餘震更新共變異數橢圓軸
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
            cov_clean = eigvecs @ np.diag(eigvals) @ eigvecs.T
            inv_cov = np.linalg.inv(cov_clean)

            dlat_km = (LAT_GRID - lat_m) * hz.KM_PER_DEG
            dlon_km = (LON_GRID - lon_m) * hz.KM_PER_DEG * np.cos(np.radians(lat_m))
            quad = (
                inv_cov[0, 0] * (dlat_km ** 2)
                + 2.0 * inv_cov[0, 1] * dlat_km * dlon_km
                + inv_cov[1, 1] * (dlon_km ** 2)
            )
            kern = np.exp(-0.5 * quad)
            ksum = kern.sum()
            if ksum > 0:
                kern /= ksum
            out += w_m * kern

    return out

# 4. 依序建構並率定 v1.2_clean, M0, M1, M2, M3
print("[2/5] 計算 v1.2_clean 與 M0 預報序列...")
exp_v12_raw = np.stack([sum(hz.expected_ref(cat, t, T, prm_v12)) for t in test_t0s])
g_v12 = np.array([sum(x.sum() for x in hz.expected_ref(cat, g, T, prm_v12)) for g in G])
exp_v12 = hz.scale_magnitude(apply_rolling_calib(exp_v12_raw, g_v12), m_eval, prm_v12.m_ref, prm_v12.b)

exp_m0_raw = np.stack([sum(hz.expected_ref(cat, t, T, prm_m0)) for t in test_t0s])
g_m0 = np.array([sum(x.sum() for x in hz.expected_ref(cat, g, T, prm_m0)) for g in G])
exp_m0 = hz.scale_magnitude(apply_rolling_calib(exp_m0_raw, g_m0), m_eval, prm_m0.m_ref, prm_m0.b)

print("[3/5] 率定 M1 (負二項分佈 NBD 過度離散參數)...")
tr_m0_ref = np.stack([sum(hz.expected_ref(cat, t, T, prm_m0)) for t in train_t0s])
tr_m0_eval = hz.scale_magnitude(tr_m0_ref, m_eval, prm_m0.m_ref, prm_m0.b)

def fit_nbd_k_cell(obs_arr, exp_arr):
    o = obs_arr.ravel()
    e = np.maximum(exp_arr.ravel(), 1e-12)
    def nll(log_k):
        k = np.exp(log_k)
        return -float(np.sum(gammaln(o + k) - gammaln(k) - gammaln(o + 1.0) + k * np.log(k / (k + e)) + o * np.log(e / (k + e))))
    res = minimize_scalar(nll, bounds=(-4.0, 8.0), method="bounded")
    return float(np.exp(res.x))

def fit_nbd_k_win(obs_arr, exp_arr):
    o = obs_arr.sum(axis=(1, 2))
    e = np.maximum(exp_arr.sum(axis=(1, 2)), 1e-12)
    def nll(log_k):
        k = np.exp(log_k)
        return -float(np.sum(stats.nbinom.logpmf(o, k, k / (k + e))))
    res = minimize_scalar(nll, bounds=(-4.0, 8.0), method="bounded")
    return float(np.exp(res.x))

k_cell_m1 = fit_nbd_k_cell(train_obs, tr_m0_eval)
k_win_m1 = fit_nbd_k_win(train_obs, tr_m0_eval)
print(f"  M1 訓練期 NBD 參數: k_cell={k_cell_m1:.4f}, k_win={k_win_m1:.4f}")

print("[4/5] 建構並率定 M2 (斷層橢圓核) 與 M3 (STAI + 線上貝氏產率)...")
tr_bg = np.stack([hz.background_rate(cat, t, prm_m0.sigma_bg, prm_m0.floor_frac) * T for t in train_t0s])
tr_st_m2 = np.stack([compute_st_field(t, prm_m0, anisotropic=True, stai_eta=0.0, bayes_update=False) for t in train_t0s])
mu_m2, K_m2, _ = hz.fit_mu_k(train_obs, tr_bg, hz.scale_magnitude(tr_st_m2, m_eval, prm_m0.m_ref, prm_m0.b))
prm_m2 = hz.HazardParams(**{**prm_m0.to_dict(), "mu": mu_m2, "K": K_m2})
tr_m2_eval = hz.scale_magnitude(prm_m2.mu * tr_bg + prm_m2.K * tr_st_m2, m_eval, prm_m2.m_ref, prm_m2.b)
k_cell_m2 = fit_nbd_k_cell(train_obs, tr_m2_eval)
k_win_m2 = fit_nbd_k_win(train_obs, tr_m2_eval)

test_bg = np.stack([hz.background_rate(cat, t, prm_m2.sigma_bg, prm_m2.floor_frac) * T for t in test_t0s])
test_st_m2 = np.stack([compute_st_field(t, prm_m2, anisotropic=True, stai_eta=0.0, bayes_update=False) for t in test_t0s])
g_bg = np.array([(hz.background_rate(cat, g, prm_m2.sigma_bg, prm_m2.floor_frac) * T).sum() for g in G])
g_st_m2 = np.array([compute_st_field(g, prm_m2, anisotropic=True, stai_eta=0.0, bayes_update=False).sum() for g in G])
exp_m2 = hz.scale_magnitude(
    apply_rolling_calib(prm_m2.mu * test_bg + prm_m2.K * test_st_m2, prm_m2.mu * g_bg + prm_m2.K * g_st_m2),
    m_eval,
    prm_m2.m_ref,
    prm_m2.b,
)

# 在訓練期挑選 M3 最佳 STAI 補償係數 eta
best_eta, best_ll_m3, best_prm_m3, best_tr_m3 = 0.0, -1e18, prm_m2, tr_m2_eval
for eta_cand in (0.0, 0.25, 0.5, 0.75, 1.0):
    tr_st_c = np.stack([compute_st_field(t, prm_m0, anisotropic=True, stai_eta=eta_cand, bayes_update=True) for t in train_t0s])
    mu_c, K_c, _ = hz.fit_mu_k(train_obs, tr_bg, hz.scale_magnitude(tr_st_c, m_eval, prm_m0.m_ref, prm_m0.b))
    prm_c = hz.HazardParams(**{**prm_m0.to_dict(), "mu": mu_c, "K": K_c})
    tr_ev_c = hz.scale_magnitude(prm_c.mu * tr_bg + prm_c.K * tr_st_c, m_eval, prm_c.m_ref, prm_c.b)
    kc_c = fit_nbd_k_cell(train_obs, tr_ev_c)
    e_c = np.maximum(tr_ev_c.ravel(), 1e-12)
    o_c = train_obs.ravel()
    ll_c = float(np.sum(gammaln(o_c + kc_c) - gammaln(kc_c) - gammaln(o_c + 1.0) + kc_c * np.log(kc_c / (kc_c + e_c)) + o_c * np.log(e_c / (kc_c + e_c))))
    if ll_c > best_ll_m3:
        best_ll_m3, best_eta, best_prm_m3, best_tr_m3 = ll_c, eta_cand, prm_c, tr_ev_c

k_cell_m3 = fit_nbd_k_cell(train_obs, best_tr_m3)
k_win_m3 = fit_nbd_k_win(train_obs, best_tr_m3)
print(f"  M3 訓練期最佳參數: eta_stai={best_eta}, mu={best_prm_m3.mu:.3f}, K={best_prm_m3.K:.4f}, k_cell={k_cell_m3:.4f}, k_win={k_win_m3:.4f}")

test_st_m3 = np.stack([compute_st_field(t, best_prm_m3, anisotropic=True, stai_eta=best_eta, bayes_update=True) for t in test_t0s])
g_st_m3 = np.array([compute_st_field(g, best_prm_m3, anisotropic=True, stai_eta=best_eta, bayes_update=True).sum() for g in G])
exp_m3 = hz.scale_magnitude(
    apply_rolling_calib(best_prm_m3.mu * test_bg + best_prm_m3.K * test_st_m3, best_prm_m3.mu * g_bg + best_prm_m3.K * g_st_m3),
    m_eval,
    best_prm_m3.m_ref,
    best_prm_m3.b,
)

# 5. 統一 pyCSEP 多維度評分 (2019-2026/09 測試期 404 週)
print("[5/5] 執行 2019-2026/09 樣本外 pyCSEP 消融評分...")
m55_times = events.loc[events["ml"] >= 5.5, "time"].values.astype("datetime64[us]")
pre_14d = np.timedelta64(14, "D")
is_post_seq = np.array([np.any((m55_times >= t - pre_14d) & (m55_times < t)) for t in test_t0s])
is_in_week = np.array([np.any((m55_times >= t) & (m55_times < t + h)) for t in test_t0s])
is_bg_win = ~(is_post_seq | is_in_week)

def nbd_cell_ll(obs_arr, exp_arr, k_val):
    o = obs_arr.ravel()
    e = np.maximum(exp_arr.ravel(), 1e-12)
    return float(np.sum(gammaln(o + k_val) - gammaln(k_val) - gammaln(o + 1.0) + k_val * np.log(k_val / (k_val + e)) + o * np.log(e / (k_val + e))))

def eval_model(name, exp_arr, use_nbd=False, k_cell=None, k_win=None):
    lam_w = exp_arr.sum(axis=(1, 2))
    n_w = test_obs.sum(axis=(1, 2))
    n_tot = float(n_w.sum())
    lam_tot = float(lam_w.sum())

    # 理論變異數下的標準化皮爾森過度離散指標 D_pearson
    if not use_nbd:
        var_w = np.maximum(lam_w, 1e-12)
        lo_w = stats.poisson.ppf(0.025, lam_w)
        hi_w = stats.poisson.ppf(0.975, lam_w)
        joint_ll = hz.poisson_ll(test_obs, exp_arr) - float(np.sum(gammaln(test_obs + 1.0)))
    else:
        var_w = np.maximum(lam_w + (lam_w ** 2) / k_win, 1e-12)
        p_w = k_win / (k_win + lam_w)
        lo_w = stats.nbinom.ppf(0.025, k_win, p_w)
        hi_w = stats.nbinom.ppf(0.975, k_win, p_w)
        joint_ll = nbd_cell_ll(test_obs, exp_arr, k_cell)

    d_all = float(np.mean((n_w - lam_w) ** 2 / var_w))
    d_bg = float(np.mean((n_w[is_bg_win] - lam_w[is_bg_win]) ** 2 / var_w[is_bg_win]))
    d_post = float(np.mean((n_w[is_post_seq] - lam_w[is_post_seq]) ** 2 / var_w[is_post_seq]))
    d_init = float(np.mean((n_w[is_in_week] - lam_w[is_in_week]) ** 2 / var_w[is_in_week]))
    cov_95 = float(np.mean((n_w >= lo_w) & (n_w <= hi_w)))

    # Spatial S-test (CSEP 空間分位數檢定)
    rng = np.random.default_rng(42)
    n_sim = 500
    s_obs = 0.0
    s_sims = np.zeros(n_sim)
    for k in range(len(test_t0s)):
        nt = int(n_w[k])
        if nt <= 0:
            continue
        p = exp_arr[k].ravel() + 1e-15
        p /= p.sum()
        e_norm = nt * p
        o_flat = test_obs[k].ravel()
        s_obs += float(np.sum(o_flat * np.log(e_norm) - e_norm - gammaln(o_flat + 1.0)))
        sim_o = rng.multinomial(nt, p, size=n_sim)
        s_sims += np.sum(sim_o * np.log(e_norm) - e_norm - gammaln(sim_o + 1.0), axis=1)
    delta_s = float(np.mean(s_sims <= s_obs))

    # Binary spatial log-likelihood (二元網格觸發對數概似)
    p_bin = np.clip(1.0 - np.exp(-exp_arr), 1e-12, 1.0 - 1e-12)
    y_bin = (test_obs > 0).astype(float)
    bin_ll = float(np.sum(y_bin * np.log(p_bin) + (1.0 - y_bin) * np.log(1.0 - p_bin)))

    return {
        "Model": name,
        "Obs/Exp": n_tot / lam_tot,
        "D_All": d_all,
        "D_Bg": d_bg,
        "D_PostSeq": d_post,
        "D_MainInit": d_init,
        "N_Cov95": cov_95,
        "S_delta": delta_s,
        "S_Pass": "PASS" if 0.025 <= delta_s <= 0.975 else "FAIL",
        "Joint_LL": joint_ll,
        "Bin_LL": bin_ll,
        "n_events": int(n_tot),
    }

results = [
    eval_model("v1.2_clean (Old Pois)", exp_v12, use_nbd=False),
    eval_model("M0 (Std Pois ETAS)", exp_m0, use_nbd=False),
    eval_model("M1 (M0 + NBD)", exp_m0, use_nbd=True, k_cell=k_cell_m1, k_win=k_win_m1),
    eval_model("M2 (M1 + Aniso Fault)", exp_m2, use_nbd=True, k_cell=k_cell_m2, k_win=k_win_m2),
    eval_model("M3 (v2.0 Full)", exp_m3, use_nbd=True, k_cell=k_cell_m3, k_win=k_win_m3),
]

ll_m0 = results[1]["Joint_LL"]
bin_m0 = results[1]["Bin_LL"]
n_ev = results[1]["n_events"]
for r in results:
    r["IGPE_vs_M0"] = (r["Joint_LL"] - ll_m0) / n_ev
    r["Bin_IG_vs_M0"] = (r["Bin_LL"] - bin_m0) / n_ev

df_res = pd.DataFrame(results)
df_res.to_csv(OUT_DIR / "ablation_table.csv", index=False)

summary = {
    "train_period": [train_start, train_end],
    "test_period": [test_start, test_end],
    "n_test_windows": len(test_t0s),
    "n_test_events_m35": n_ev,
    "m0_params": prm_m0.to_dict(),
    "m1_nbd": {"k_cell": k_cell_m1, "k_win": k_win_m1},
    "m2_params": {**prm_m2.to_dict(), "k_cell": k_cell_m2, "k_win": k_win_m2},
    "m3_params": {**best_prm_m3.to_dict(), "eta_stai": best_eta, "k_cell": k_cell_m3, "k_win": k_win_m3},
    "ablation_results": results,
}
(OUT_DIR / "ablation_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

lines = [
    "# v2.0 Nested Ablation & pyCSEP Evaluation Report",
    "",
    f"- Train: `{train_start} ~ {train_end}` | Out-of-sample Test: `{test_start} ~ {test_end}` ({len(test_t0s)} windows, {n_ev} ML>=3.5 events)",
    f"- Runtime: `{time.time() - t_start_all:.1f}s`",
    "",
    "| Model | Obs/Exp | D_All | D_Bg | D_PostSeq | D_MainInit | 95% Cov | S-test delta_S | S-test | IGPE vs M0 (nat/ev) |",
    "|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|",
]
for r in results:
    lines.append(
        f"| {r['Model']} | {r['Obs/Exp']:.2f} | {r['D_All']:.2f} | {r['D_Bg']:.2f} | {r['D_PostSeq']:.2f} | "
        f"{r['D_MainInit']:.2f} | {r['N_Cov95']*100:.1f}% | {r['S_delta']:.4f} | {r['S_Pass']} | {r['IGPE_vs_M0']:+.4f} |"
    )

rep = "\n".join(lines)
(OUT_DIR / "ablation_report.md").write_text(rep, encoding="utf-8")
print("\n" + "=" * 80)
print(rep)
print("=" * 80)
