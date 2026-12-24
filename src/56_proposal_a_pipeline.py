"""
56_proposal_a_pipeline.py — 提案 A（前驅群集遷移向量 vs 後續 M>=5 主震對齊）執行管線

依據：ai-shared-brain reports/2026-12-24_codex_17-9_提案A凍結規格草案.md
      → 採納為凍結規格 v1.0（reports/2026-12-24_codex_17-11_提案A規格採納與功效分析.md）
      → 執行令 inbox/codex/2026-12-24_muse_18_四項提案全數執行.md §1

圍欄：train 1995-2010 / val 2010-2018 / 2018+ sealed 不開；不改 params；
       未過門不調參；不宣稱預測能力；不輸出災損/傷亡機率。

去叢集雙軌：
  (a) Gardner–Knopoff（1974）逼近版：窗表採 Table 2（Gardner & Knopoff 1974, BSSA 64:1363），
      km 對 m 線性內插、days 對 log10(days) 線性內插；<2.5 取 2.5 窗、>8.0 沿用 8.0 窗。
      事件依時間序處理：未被標記之事件作為主震，其後 T(m) 內、距 D(m) 內之事件（含較大者）標為餘震。
  (b) ETAS 殘差隨機去叢集（stochastic declustering）：對事件 i，取 i 之前 730 天內、
      距 50 km 內之前驅事件 j，
        lam_trig(i) = sum_j  K * 10^(alpha*(ml_j - m_ref)) * (p-1) * c^(p-1) * (tau_ij + c)^(-p)
      P_trigger = lam_trig / (lam_trig + mu_bg)，以固定 seed 之亂數判定；
      參數採時空 ETAS 合成同一組（K=0.005, alpha=1.2, b=1.0, c=0.01 d, p=1.1, m_ref=2.0, m_max=7.5），
      與 17-x precursor_triad 合成校準之 ETAS 骨架一致；mu_bg = 目錄總率 * (1 - n)，
      n = K*b*(10^((alpha-b)*(m_max-m_ref)) - 1)/(alpha-b)（GR 積分，b==alpha 時取極限）。
      注意：730 d 截斷保留約 67–69% 之 Omori 核質量（p=1.1 重尾），null 與實測一致採用，
      截斷對兩邊對稱，不影響校準一致性；如實記錄。
      hazard_v12_early 之 K=0.0934 於 m_ref=2.0、b=1.05 下為超臨界
      （n = K*b*(10^((alpha-b)*5.5)-1)/(alpha-b) > 1），不可用於本管線，如實記錄不採用。

群集偵測：DBSCAN（eps_t=14 d、eps_s=20 km、min_samples=8，含自身）真實語意，
  以兩次窗式掃描實作（先計數、後合併涉及核心點之邊）；距離用 equirectangular 近似（<50 km 內足夠）。
剔除主震後 30 天內餘震型群集：對每個 M>=5.0 主震，取其後 30 天、50 km 內全部事件
  （未去叢集目錄），以 c=0.01 d 固定之 Omori 累積式 N(t) = A*((t+c)^(1-p) - c^(1-p))/(1-p)
  對 (log10 A, p) 做 curve_fit（p in [0.5, 2.0]）；殘差 = 觀測累積 - 擬合累積；
  若某群集全部事件落在該窗內、質心距主震 <=50 km，且各事件 |殘差| 平均 < 2*sigma(殘差)，
  判為餘震型群集剔除。擬合失敗則保留（並記錄）。
遷移向量：群集事件依時間排序；3 事件滑動視窗（步進 1 事件）；
  遷移向量 = 末窗質心 - 首窗質心（需 >=10 事件、位移 >=1 km）；方位 theta in [0, 360)。
對齊角：phi = |theta_mig - theta_ms| 折到 [0, 180]；
  主震 = 群集終止（最後事件）後 90 天內、距群集質心 50 km 內最大 M>=5.0 事件；無則記 no_mainshock。
統計量：psi = 2*phi；Rayleigh 檢定（z = n*Rbar^2，小樣本級數近似，z>50 取 exp(-z)）；
  Rbar = |mean(exp(i*psi))|；mean_cos_phi = mean(cos(phi))（>0 指向主震方向、<0 背向）；
  雙 null：(i) 方位隨機化（theta_mig + U(0,2pi)，1000 次，重算 Rbar）；
           (ii) 時間平移 1/2/3 年（群集窗前移重配主震）。
ETAS null：space-time ETAS 合成（背景均勻落於 119-123E/21-26N box；燃燒 3 年；
  震級 G-R b=1.0、m_ref=2.0、m_max=7.5；子生代方位均勻、距離密度 f(r) ∝ 1/(r^2+d^2)，
  d=1 km、截斷 R_max=50 km，r^2 = exp(ln(d^2)+u*(ln(R^2+d^2)-ln(d^2))) - d^2；
  子代數 Poisson(K*10^(alpha*(m-m_ref)))；時間抽樣同既有 50_precursor_triad_repro sample_omori）；
  mu 經正規化使期望總事件數與訓練段觀測一致（1995-2010：188,329）。
  200 目錄、seed=20261224、leave-one-out 經驗 p、FP（p<=0.05 比例）門檻 5%。
conflict：兩去叢集法各自成群；以貪婪配對（質心 <=20 km 且時窗重疊）比對成員 Jaccard < 0.5 計為 conflict。
"""
import argparse
import json
import math
import os
import sys
import time as _time

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PARQUET = os.path.join(BASE, "pipeline", "data", "events.parquet")
OUT_DIR = os.path.join(BASE, "pipeline", "data", "proposal_a")

REGION = (119.0, 123.0, 21.0, 26.0)  # lon_min, lon_max, lat_min, lat_max
M_REF = 2.0
M_MAX = 7.5
# ETAS 合成 / stochastic decluster 共用參數（承襲 precursor_triad 骨架）
ETA_K, ETA_ALPHA, ETA_B, ETA_C, ETA_P = 0.005, 1.2, 1.0, 0.01, 1.1
BURN_YEARS = 3.0
GK_TABLE = np.array([
    (2.5, 19.5, 6.0), (3.0, 22.5, 11.5), (3.5, 26.0, 22.0), (4.0, 30.0, 42.0),
    (4.5, 35.0, 83.0), (5.0, 40.0, 155.0), (5.5, 47.0, 290.0), (6.0, 54.0, 510.0),
    (6.5, 61.0, 790.0), (7.0, 70.0, 915.0), (7.5, 81.0, 960.0), (8.0, 94.0, 985.0),
])


def dist_km(lat1, lon1, lat2, lon2):
    mean_lat = np.radians((np.asarray(lat1) + np.asarray(lat2)) / 2.0)
    dx = np.radians(np.asarray(lon2) - np.asarray(lon1)) * np.cos(mean_lat) * 6371.0
    dy = np.radians(np.asarray(lat2) - np.asarray(lat1)) * 6371.0
    return np.hypot(dx, dy)


def bearing_deg(lat1, lon1, lat2, lon2):
    mean_lat = np.radians((lat1 + lat2) / 2.0)
    dx = np.radians(lon2 - lon1) * np.cos(mean_lat)
    dy = np.radians(lat2 - lat1)
    return math.degrees(math.atan2(dx, dy)) % 360.0


def gk_window(m):
    mm = float(np.clip(m, GK_TABLE[0, 0], GK_TABLE[-1, 0]))
    km = np.interp(mm, GK_TABLE[:, 0], GK_TABLE[:, 1])
    logd = np.interp(mm, GK_TABLE[:, 0], np.log10(GK_TABLE[:, 2]))
    return km, 10.0 ** logd


def decluster_gk(t, lat, lon, ml):
    n = len(t)
    flag = np.zeros(n, dtype=bool)
    t_days = t.astype("datetime64[ns]").astype(np.int64) / 86400e9
    for i in range(n):
        if flag[i]:
            continue
        d_km, t_days_win = gk_window(ml[i])
        j0 = np.searchsorted(t_days, t_days[i], side="right")
        j1 = np.searchsorted(t_days, t_days[i] + t_days_win, side="right")
        if j1 > j0:
            r = dist_km(lat[i], lon[i], lat[j0:j1], lon[j0:j1])
            sel = np.where(r <= d_km)[0] + j0
            flag[sel] = True
    return ~flag


def _gr_offspring_mean():
    delta = M_MAX - M_REF
    if abs(ETA_ALPHA - ETA_B) < 1e-12:
        integ = delta
    else:
        integ = (10.0 ** ((ETA_ALPHA - ETA_B) * delta) - 1.0) / ((ETA_ALPHA - ETA_B) * math.log(10.0))
    return ETA_K * ETA_B * math.log(10.0) * integ


def decluster_etas(t, lat, lon, ml, mu_bg_rate, seed=20261224):
    """隨機去叢集：P_trigger = lam_trig / (lam_trig + mu_bg)。與 ETAS null 同一組參數。"""
    rng = np.random.default_rng(seed)
    n = len(t)
    keep = np.ones(n, dtype=bool)
    t_days = t.astype("datetime64[ns]").astype(np.int64) / 86400e9
    LOOKBACK = 730.0
    cos_i = np.cos(np.radians(lat))
    for i in range(n):
        j0 = np.searchsorted(t_days, t_days[i] - LOOKBACK, side="left")
        if j0 >= i:
            continue
        dx = (lon[j0:i] - lon[i]) * cos_i[i] * 111.32
        dy = (lat[j0:i] - lat[i]) * 110.57
        r = np.hypot(dx, dy)
        m = ml[j0:i]
        dt = t_days[i] - t_days[j0:i]
        tau = dt + ETA_C
        w = ETA_K * (10.0 ** (ETA_ALPHA * (m - M_REF))) * (ETA_P - 1.0) * (ETA_C ** (ETA_P - 1.0)) * (tau ** -ETA_P)
        w = w[r <= 50.0]
        lam = float(w.sum())
        p_trig = lam / (lam + mu_bg_rate) if lam > 0 else 0.0
        if rng.random() < p_trig:
            keep[i] = False
    return keep


def dsu_find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def dsu_union(parent, rank, a, b):
    ra, rb = dsu_find(parent, a), dsu_find(parent, b)
    if ra == rb:
        return
    if rank[ra] < rank[rb]:
        ra, rb = rb, ra
    parent[rb] = ra
    if rank[ra] == rank[rb]:
        rank[ra] += 1


def _window_neighbors(t_days, lat, lon, i, eps_t_days=14.0, eps_s_km=20.0):
    j1 = np.searchsorted(t_days, t_days[i] + eps_t_days, side="right")
    if j1 <= i + 1:
        return None, None
    idx = np.arange(i + 1, j1)
    r = dist_km(lat[i], lon[i], lat[idx], lon[idx])
    sel = idx[r <= eps_s_km]
    return idx, sel


def find_clusters(t_days, lat, lon, min_samples=8):
    """DBSCAN 真實語意（eps_t=14 d、eps_s=20 km）雙次掃描；回傳 components（list of index arrays）。"""
    n = len(t_days)
    cnt = np.ones(n, dtype=np.int32)  # 含自身
    for i in range(n):
        _, sel = _window_neighbors(t_days, lat, lon, i)
        if sel is not None:
            cnt[i] += len(sel)
            cnt[sel] += 1
    parent = np.arange(n)
    rank = np.zeros(n, dtype=np.int8)
    for i in range(n):
        _, sel = _window_neighbors(t_days, lat, lon, i)
        if sel is None:
            continue
        core_i = cnt[i] >= min_samples
        for j in sel:
            if core_i or cnt[j] >= min_samples:
                dsu_union(parent, rank, i, int(j))
    comp = {}
    for i in range(n):
        comp.setdefault(dsu_find(parent, i), []).append(i)
    clusters = [np.array(v) for v in comp.values() if len(v) >= min_samples]
    return clusters, cnt


def cluster_centroid(idx, lat, lon):
    return float(np.mean(lat[idx])), float(np.mean(lon[idx]))


def migration_theta(idx, t_days, lat, lon):
    order = idx[np.argsort(t_days[idx])]
    if len(order) < 10:
        return None
    cents = []
    for k in range(0, len(order) - 2):
        tri = order[k:k + 3]
        cents.append((float(np.mean(lat[tri])), float(np.mean(lon[tri]))))
    if len(cents) < 2:
        return None
    lat0, lon0 = cents[0]
    lat1, lon1 = cents[-1]
    d = dist_km(lat0, lon0, lat1, lon1)
    if d < 1.0:
        return None
    return bearing_deg(lat0, lon0, lat1, lon1), float(d)


def angular_diff(a, b):
    d = abs(a - b) % 360.0
    return d if d <= 180.0 else 360.0 - d


def rayleigh_p(rbar, n):
    z = n * rbar * rbar
    if z > 50:
        return float(np.exp(-z))
    p = math.exp(-z) * (1.0 + (2.0 * z - z * z) / (4.0 * n)
                        - (24.0 * z - 132.0 * z**2 + 76.0 * z**3 - 9.0 * z**4) / (288.0 * n * n))
    return float(np.clip(p, 0.0, 1.0))


def omori_aftershock_windows(t_days, lat, lon, ml, m_thresh=5.0):
    """回傳每個 M>=5 主震之 (mainshock_idx, fit 結果)；fit 失敗記 None。"""
    out = []
    mains = np.where(ml >= m_thresh)[0]
    from scipy.optimize import curve_fit
    for mi in mains:
        j0 = np.searchsorted(t_days, t_days[mi], side="right")
        j1 = np.searchsorted(t_days, t_days[mi] + 30.0, side="right")
        if j1 - j0 < 6:
            out.append((mi, None))
            continue
        rel = t_days[j0:j1] - t_days[mi]
        r = dist_km(lat[mi], lon[mi], lat[j0:j1], lon[j0:j1])
        keep_win = r <= 50.0
        rel = rel[keep_win]
        if len(rel) < 6:
            out.append((mi, None))
            continue
        c = 0.01
        def cum_func(tau, logA, p):
            A = 10.0 ** logA
            if abs(1.0 - p) < 1e-9:
                return A * np.log((tau + c) / c)
            return A * ((tau + c) ** (1.0 - p) - c ** (1.0 - p)) / (1.0 - p)
        try:
            popt, _ = curve_fit(cum_func, rel, np.arange(1, len(rel) + 1, dtype=float),
                                p0=[0.5, 1.1], bounds=([-2.0, 0.5], [6.0, 2.0]), maxfev=300)
            pred = cum_func(rel, *popt)
            resid = np.arange(1, len(rel) + 1, dtype=float) - pred
            sigma = float(np.std(resid))
            out.append((mi, {"logA": float(popt[0]), "p": float(popt[1]), "sigma": sigma,
                             "rel": rel, "resid": resid}))
        except Exception:
            out.append((mi, None))
    return out


def is_aftershock_cluster(idx, t_days, lat, lon, aftershock_fits):
    if not aftershock_fits:
        return False
    c_time = float(np.mean(t_days[idx]))
    c_lat, c_lon = cluster_centroid(idx, lat, lon)
    for mi, fit in aftershock_fits:
        if fit is None:
            continue
        if not (t_days[mi] < t_days[idx].min() and t_days[idx].max() <= t_days[mi] + 30.0):
            continue
        if dist_km(lat[mi], lon[mi], c_lat, c_lon) > 50.0:
            continue
        rel_members = t_days[idx] - t_days[mi]
        p = fit["p"]
        A = 10.0 ** fit["logA"]
        if abs(1.0 - p) < 1e-9:
            pred = A * np.log((rel_members + 0.01) / 0.01)
        else:
            pred = A * ((rel_members + 0.01) ** (1.0 - p) - 0.01 ** (1.0 - p)) / (1.0 - p)
        # 對應累積觀測：以主震窗內事件時間插值觀測累積值
        obs_cum = np.array([np.searchsorted(fit["rel"], rm, side="right") for rm in rel_members], dtype=float)
        resid = obs_cum - pred
        sigma = fit["sigma"]
        if sigma > 0 and float(np.mean(np.abs(resid))) < 2.0 * sigma:
            return True
    return False


def analyze_catalog(t, lat, lon, ml, mu_bg_rate, seed=20261224, do_dual_null=True, label="data"):
    t_days = t.astype("datetime64[ns]").astype(np.int64) / 86400e9
    fits = omori_aftershock_windows(t_days, lat, lon, ml, 5.0)
    ms_idx = np.array([mi for mi, _ in fits], dtype=int)
    if len(ms_idx):
        ms_t = t_days[ms_idx]; ms_lat = lat[ms_idx]; ms_lon = lon[ms_idx]; ms_ml = ml[ms_idx]
    else:
        ms_t = np.array([]); ms_lat = np.array([]); ms_lon = np.array([]); ms_ml = np.array([])

    def match_mainshock(c_end, c_lat, c_lon, shift_days=0.0):
        if len(ms_t) == 0:
            return -1
        lo, hi = c_end - shift_days, c_end - shift_days + 90.0
        cand = np.where((ms_t >= lo) & (ms_t <= hi))[0]
        best_m, best_k = -1.0, -1
        for k in cand:
            if dist_km(ms_lat[k], ms_lon[k], c_lat, c_lon) > 50.0:
                continue
            if ms_ml[k] > best_m:
                best_m, best_k = ms_ml[k], k
        if best_k < 0:
            return -1
        return int(ms_idx[best_k])

    results = {}
    cluster_store = {}
    for method in ("gk", "etas"):
        if method == "gk":
            keep = decluster_gk(t, lat, lon, ml)
        else:
            keep = decluster_etas(t, lat, lon, ml, mu_bg_rate, seed=seed)
        n_keep = int(keep.sum())
        clusters, cnt = find_clusters(t_days[keep], lat[keep], lon[keep], min_samples=8)
        keep_idx = np.where(keep)[0]
        n_aftershock_dropped = 0
        survivors = []
        for comp in clusters:
            orig = keep_idx[comp]
            if is_aftershock_cluster(orig, t_days, lat, lon, fits):
                n_aftershock_dropped += 1
                continue
            survivors.append(orig)
        phi_list, detail, metas = [], [], []
        n_no_mainshock = 0
        for orig in survivors:
            mig = migration_theta(orig, t_days, lat, lon)
            if mig is None:
                continue
            theta_mig, disp = mig
            c_end = float(t_days[orig].max())
            c_lat, c_lon = cluster_centroid(orig, lat, lon)
            mi = match_mainshock(c_end, c_lat, c_lon, 0.0)
            n_events = int(len(orig))
            metas.append({"idx_set": set(int(x) for x in orig), "c_lat": c_lat, "c_lon": c_lon,
                          "t_min": float(t_days[orig].min()), "t_max": c_end})
            if mi < 0:
                n_no_mainshock += 1
                continue
            theta_ms = bearing_deg(c_lat, c_lon, lat[mi], lon[mi])
            phi = angular_diff(theta_mig, theta_ms)
            phi_list.append(phi)
            detail.append({"theta_mig": round(theta_mig, 3), "disp_km": round(disp, 3),
                           "theta_ms": round(theta_ms, 3), "phi": round(phi, 3),
                           "main_mag": float(ml[mi]), "n_events": n_events,
                           "c_end": round(c_end, 3), "c_lat": round(c_lat, 4), "c_lon": round(c_lon, 4)})
        cluster_store[method] = metas
        n = len(phi_list)
        stats = {"n_input": int(len(t)), "n_kept": n_keep,
                 "n_clusters_raw": len(clusters), "n_aftershock_dropped": n_aftershock_dropped,
                 "n_survivor_clusters": len(metas), "n_no_mainshock": n_no_mainshock,
                 "n_tested": n}
        if n >= 3:
            psi = 2.0 * np.radians(np.array(phi_list))
            rbar = float(np.abs(np.mean(np.exp(1j * psi))))
            omega = float(np.degrees(np.angle(np.mean(np.exp(1j * psi)))) % 360.0)
            mean_cos = float(np.mean(np.cos(np.radians(np.array(phi_list)))))
            stats.update({"rbar": rbar, "omega_deg": omega, "mean_cos_phi": mean_cos,
                          "rayleigh_p": rayleigh_p(rbar, n)})
        else:
            rbar = None
            stats.update({"rbar": None, "omega_deg": None, "mean_cos_phi": None,
                          "rayleigh_p": None})
        if do_dual_null and n >= 3:
            rng = np.random.default_rng(777)
            rbar_perm = []
            theta_arr = np.array([d["theta_mig"] for d in detail])
            phi_base = np.array([d["theta_ms"] for d in detail])
            for _ in range(1000):
                th = (theta_arr + rng.uniform(0, 360.0, size=n)) % 360.0
                ph = np.array([angular_diff(a, b) for a, b in zip(th, phi_base)])
                psi_p = 2.0 * np.radians(ph)
                rbar_perm.append(float(np.abs(np.mean(np.exp(1j * psi_p)))))
            stats["rbar_azimuth_perm_p95"] = float(np.percentile(rbar_perm, 95))
            stats["azimuth_perm_exceed_n1000"] = int(np.sum(np.array(rbar_perm) >= rbar))
            for yr in (1, 2, 3):
                shift = yr * 365.25
                ph_s, n_match = [], 0
                for d in detail:
                    mi2 = match_mainshock(d["c_end"], d["c_lat"], d["c_lon"], shift)
                    if mi2 < 0:
                        continue
                    theta_ms2 = bearing_deg(d["c_lat"], d["c_lon"], lat[mi2], lon[mi2])
                    ph_s.append(angular_diff(d["theta_mig"], theta_ms2))
                    n_match += 1
                if n_match >= 3:
                    psi_s = 2.0 * np.radians(np.array(ph_s))
                    stats[f"timeshift_{yr}y"] = {"n_matched": n_match,
                                                 "rbar": float(np.abs(np.mean(np.exp(1j * psi_s)))),
                                                 "rayleigh_p": rayleigh_p(float(np.abs(np.mean(np.exp(1j * psi_s)))), n_match)}
                else:
                    stats[f"timeshift_{yr}y"] = {"n_matched": n_match, "rbar": None, "rayleigh_p": None}
        stats["phi_list"] = [round(float(p), 4) for p in phi_list]
        stats["detail"] = detail
        results[method] = stats
    # conflict：兩法倖存群集以貪婪配對（質心 <=20 km 且時窗重疊），成員 Jaccard < 0.5 計 conflict
    gk_m, et_m = cluster_store["gk"], cluster_store["etas"]
    used = set()
    n_conflict = 0
    n_matched_pairs = 0
    for a in gk_m:
        best_b, best_score = -1, None
        for b_idx, b in enumerate(et_m):
            if b_idx in used:
                continue
            if dist_km(a["c_lat"], a["c_lon"], b["c_lat"], b["c_lon"]) > 20.0:
                continue
            if a["t_min"] > b["t_max"] or b["t_min"] > a["t_max"]:
                continue
            score = dist_km(a["c_lat"], a["c_lon"], b["c_lat"], b["c_lon"])
            if best_score is None or score < best_score:
                best_score, best_b = score, b_idx
        if best_b >= 0:
            used.add(best_b)
            n_matched_pairs += 1
            inter = len(a["idx_set"] & et_m[best_b]["idx_set"])
            union = len(a["idx_set"] | et_m[best_b]["idx_set"])
            jac = inter / union if union else 0.0
            if jac < 0.5:
                n_conflict += 1
    results["conflict"] = {"n_gk_clusters": len(gk_m), "n_etas_clusters": len(et_m),
                           "n_matched_pairs": n_matched_pairs, "n_conflict_jaccard_lt_0p5": n_conflict}
    return results


def load_region(start, end):
    df = pd.read_parquet(PARQUET, columns=["time", "lat", "lon", "ml"])
    df["time"] = pd.to_datetime(df["time"])
    reg = (df["lat"].between(REGION[2], REGION[3]) & df["lon"].between(REGION[0], REGION[1])
           & (df["ml"] >= M_REF))
    df = df[reg].sort_values("time").reset_index(drop=True)
    if start is not None:
        df = df[df["time"] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df["time"] < pd.Timestamp(end)]
    return (df["time"].to_numpy(), df["lat"].to_numpy(), df["lon"].to_numpy(),
            df["ml"].to_numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "val", "null"], required=True)
    ap.add_argument("--catalogs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--out", default=None)
    ap.add_argument("--null-ref", default=os.path.join(OUT_DIR, "null_catalogs.json"))
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    if args.mode == "null":
        run_null(args)
        return

    if args.mode == "train":
        t, lat, lon, ml = load_region("1995-01-01", "2010-01-01")
    else:
        t, lat, lon, ml = load_region("2010-01-01", "2018-01-01")
    print(f"[{args.mode}] events={len(t)}  span={pd.Timestamp(t[0])}..{pd.Timestamp(t[-1])}")
    rate_per_day = len(t) / ((t[-1] - t[0]).astype("timedelta64[s]").astype(float) / 86400.0)
    n_off = _gr_offspring_mean()
    mu_bg = rate_per_day * (1.0 - n_off)
    print(f"[{args.mode}] rate={rate_per_day:.3f}/d  offspring_n={n_off:.3f}  mu_bg={mu_bg:.3f}/d")
    t0 = _time.time()
    res = analyze_catalog(t, lat, lon, ml, mu_bg, seed=args.seed, do_dual_null=True, label=args.mode)
    res["elapsed_sec"] = round(_time.time() - t0, 1)
    res["mode"] = args.mode
    res["mu_bg"] = mu_bg
    res["offspring_n"] = n_off
    # 附上 null 參照（若有）做經驗 p
    if os.path.exists(args.null_ref):
        with open(args.null_ref, "r", encoding="utf-8") as f:
            null = json.load(f)
        for method in ("gk", "etas"):
            null_rbar = np.array([c["rbar"] for c in null["catalogs"]
                                  if c.get("rbar") is not None and c.get("method") == method])
            obs = res[method].get("rbar")
            if obs is not None and len(null_rbar) > 0:
                emp_p = float((np.sum(null_rbar >= obs) + 1) / (len(null_rbar) + 1))
                res[method]["rbar_null_p95"] = float(np.percentile(null_rbar, 95))
                res[method]["rbar_empirical_p"] = emp_p
    out = args.out or os.path.join(OUT_DIR, f"{args.mode}_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps({m: {k: v for k, v in res[m].items() if k not in ("phi_list", "detail")}
                      for m in ("gk", "etas")}, ensure_ascii=False, indent=1))
    print(f"saved: {out}")


def simulate_etas_spatiotemporal(rng, T_days, rate_per_day, burn_days):
    """時空 ETAS；背景均勻 box、子代方位均勻、距離密度 1/(r^2+d^2)（d=1 km、R_max=50 km 截斷）。"""
    mu = rate_per_day * (1.0 - _gr_offspring_mean())
    bg_n = rng.poisson(mu * T_days)
    lon_min, lon_max, lat_min, lat_max = REGION
    times = list(rng.uniform(0, T_days, bg_n))
    lons = list(rng.uniform(lon_min, lon_max, bg_n))
    lats = list(rng.uniform(lat_min, lat_max, bg_n))
    mags = list(sample_gr_local(rng, bg_n))
    stack = list(zip(times, lons, lats, mags))
    t_all, lon_all, lat_all, m_all = list(times), list(lons), list(lats), list(mags)
    d2 = 1.0  # d^2
    R2 = 50.0**2 + d2
    log_ratio = math.log(R2 / d2)
    d2d = d2
    while stack:
        t0, l0, a0, m0 = stack.pop()
        lam = ETA_K * 10.0 ** (ETA_ALPHA * (m0 - M_REF))
        for _ in range(rng.poisson(lam)):
            # Omori 時間抽樣
            span = T_days - t0
            if span <= 0:
                continue
            u = rng.random()
            c = ETA_C
            inv_exp = 1.0 - ETA_P
            a = c ** inv_exp
            b_ = (span + c) ** inv_exp
            tt = (a + u * (b_ - a)) ** (1.0 / inv_exp) - c
            t = t0 + tt
            # 方位均勻、距離逆變換（1/(r^2+d^2) 截斷於 50 km）
            uu = rng.random()
            r2 = math.exp(math.log(d2d) + uu * log_ratio) - d2d
            r = math.sqrt(max(r2, 0.0))
            ang = rng.uniform(0, 2 * math.pi)
            dN = r * math.cos(ang) / 110.57
            dE = r * math.sin(ang) / (111.32 * math.cos(math.radians(a0)))
            la = a0 + dN
            lo = l0 + dE
            if not (lat_min <= la <= lat_max and lon_min <= lo <= lon_max):
                continue  # 區域外捨棄
            m = sample_gr_local(rng, 1)[0]
            t_all.append(t); lat_all.append(la); lon_all.append(lo); m_all.append(m)
            stack.append((t, lo, la, m))
    order = np.argsort(np.array(t_all))
    t_arr = np.array(t_all)[order]
    lat_arr = np.array(lat_all)[order]
    lon_arr = np.array(lon_all)[order]
    m_arr = np.array(m_all)[order]
    keep = t_arr >= burn_days
    return t_arr[keep] - burn_days, lat_arr[keep], lon_arr[keep], m_arr[keep]


def sample_gr_local(rng, n):
    u = rng.random(n)
    span = 1.0 - 10.0 ** (-ETA_B * (M_MAX - M_REF))
    return M_REF - np.log10(1.0 - u * span) / ETA_B


def run_null(args):
    # 以 train 段觀測率正規化（1995-2010, 188,329 events / 5479 d）
    t_obs, _, _, _ = load_region("1995-01-01", "2010-01-01")
    t_obs_days = t_obs.astype("datetime64[ns]").astype(np.int64) / 86400e9
    rate = len(t_obs) / (t_obs_days[-1] - t_obs_days[0])
    span_days = 5479.0  # 1995-2010 實際天數由觀測取得
    span_days = float(t_obs_days[-1] - t_obs_days[0])
    print(f"[null] target rate={rate:.3f}/d  span={span_days:.1f}d  catalogs={args.catalogs}")
    out_path = args.out or os.path.join(OUT_DIR, "null_catalogs.json")
    catalogs = []
    start_i = 0
    if os.path.exists(out_path):
        try:
            with open(out_path, "r", encoding="utf-8") as f:
                prev = json.load(f)
            prev_cats = prev.get("catalogs", [])
            done_idx = sorted({c.get("idx") for c in prev_cats if c.get("idx") is not None})
            # 續跑：保留已完成之目錄（同 seed 可重現，跳過重算）
            if done_idx and done_idx[0] == 0 and done_idx == list(range(done_idx[-1] + 1)):
                catalogs = [c for c in prev_cats if c.get("idx") is not None]
                start_i = done_idx[-1] + 1
                print(f"[null] resume from idx {start_i}（已載入 {len(catalogs)//2} 個目錄）")
        except Exception as e:
            print(f"[null] 續跑載入失敗，從頭開始：{e}")
            catalogs = []
    target = args.catalogs
    for i in range(start_i, target):
        rng = np.random.default_rng(args.seed + i)
        t0 = _time.time()
        t_d, la, lo, m = simulate_etas_spatiotemporal(rng, span_days + BURN_YEARS * 365.25, rate,
                                                       BURN_YEARS * 365.25)
        t_ns = np.datetime64("1995-01-01") + (t_d * 86400e9).astype("timedelta64[ns]")
        mu_bg = rate * (1.0 - _gr_offspring_mean())
        res = analyze_catalog(t_ns, la, lo, m, mu_bg, seed=args.seed + i, do_dual_null=False,
                              label=f"null-{i}")
        for method in ("gk", "etas"):
            s = res[method]
            catalogs.append({"idx": i, "method": method, "n_events": int(len(t_d)),
                             "n_tested": s["n_tested"], "rbar": s.get("rbar"),
                             "rayleigh_p": s.get("rayleigh_p")})
        el = _time.time() - t0
        print(f"[null {i + 1}/{args.catalogs}] events={len(t_d)} "
              f"gk n_tested={res['gk']['n_tested']} rbar={res['gk'].get('rbar')} "
              f"etas n_tested={res['etas']['n_tested']} rbar={res['etas'].get('rbar')} "
              f"({el:.1f}s)", flush=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"seed": args.seed, "catalogs": catalogs,
                       "rate_per_day": rate, "span_days": span_days}, f,
                      ensure_ascii=False, indent=1)
    # leave-one-out 經驗 p 與 FP
    summary = {}
    for method in ("gk", "etas"):
        rb = np.array([c["rbar"] for c in catalogs if c["method"] == method and c["rbar"] is not None])
        if len(rb) < 10:
            summary[method] = {"n_catalogs_with_rbar": int(len(rb))}
            continue
        pvals = [(np.sum(np.delete(rb, k) >= rb[k]) + 1) / len(rb) for k in range(len(rb))]
        summary[method] = {"n_catalogs_with_rbar": int(len(rb)),
                           "rbar_median": float(np.median(rb)),
                           "rbar_p95": float(np.percentile(rb, 95)),
                           "fp_rate_loo": float(np.mean(np.array(pvals) <= 0.05))}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"seed": args.seed, "catalogs": catalogs, "summary": summary,
                   "rate_per_day": rate, "span_days": span_days}, f,
                  ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
