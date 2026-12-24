# 58_c-alt_gnss.py — 提案 C-alt：GNSS 應變率梯度/旋轉率 vs ETAS 背景項空間殘差（草案 17-10 §3.3）
# 圍欄：只讀 GNSS（2010-2017 train，2018+ 封存不開）；ETAS 只做既有參數去叢集、不重訓、不改 params；
# 不開 test、不宣稱預測能力、不部署。輸出寫到 pipeline/data/c_alt/。
import argparse, json, math, os, time
import numpy as np
import pandas as pd
from scipy.spatial import Delaunay
from scipy.interpolate import LinearNDInterpolator
from scipy.stats import spearmanr

BASE = 'pipeline/data'
TS_DIR = os.path.join(BASE, 'gnss_c2010_2024/extracted/continuous_GNSS_Taiwan/Zenodo/time_series/seasonal_filtered')
META = os.path.join(BASE, 'gnss_c2010_2024/extracted/continuous_GNSS_Taiwan/Zenodo/metadata/station_metadata.csv')
OUT_DIR = os.path.join(BASE, 'c_alt')
TRAIN_START, TRAIN_END = '2010-01-01', '2018-01-01'  # 2018-2021 val sealed（ETAS null 未過門不得開）；2022+ 封存
GRID_LON = np.arange(119.5, 123.0, 0.25)
GRID_LAT = np.arange(21.5, 26.0, 0.25)
POST_RADIUS_KM = 80.0
FAST_DAYS, SLOW_DAYS = 90, 730
MM_PER_YR = 1000.0

def equirect_km(lat_ref):
    return 111.32 * math.cos(math.radians(lat_ref)), 110.57

def load_series(path):
    df = pd.read_csv(path, sep=r'\s+', header=None,
                     names=['decimal_year', 'date', 'north', 'east', 'up', 'sn', 'se', 'su'])
    df['date'] = pd.to_datetime(df['date'])
    return df

def robust_line_fit(t_yr, x):
    # 一次差額 + 2 次 3σ 截斷重擬合；回傳 (斜率 m/yr, n_used)
    m = np.nan
    sel = np.isfinite(x)
    if sel.sum() < 200:
        return np.nan, int(sel.sum())
    for _ in range(3):
        if sel.sum() < 50:
            break
        m, c = np.polyfit(t_yr[sel], x[sel], 1)
        resid = x - (m * t_yr + c)
        s = np.nanstd(resid[sel])
        if s == 0:
            break
        sel = np.abs(resid) <= 3.0 * s
    return m, int(sel.sum())

def station_velocities(meta, series_cache, mask_fn=None):
    # 第一遍：逐站線性去趨勢求殘差（未扣共模）
    resid = {}
    for code, g in series_cache.items():
        e = g['east'].to_numpy() * MM_PER_YR
        n = g['north'].to_numpy() * MM_PER_YR
        t = g['decimal_year'].to_numpy()
        keep = np.ones(len(g), dtype=bool)
        if mask_fn is not None:
            keep = mask_fn(code, g['date'].to_numpy())
        for arr, key in ((e, 'e'), (n, 'n')):
            m_, _ = robust_line_fit(t[keep], arr[keep])
            if np.isfinite(m_):
                c = np.nanmean(arr[keep] - m_ * t[keep])
                g[f'resid_{key}'] = arr - (m_ * t + c)
            else:
                g[f'resid_{key}'] = np.full_like(arr, np.nan)
        resid[code] = (g['date'].to_numpy(), g['resid_e'].to_numpy(), g['resid_n'].to_numpy(), keep)
    # 網路中位數共模：同日跨站中位數，扣除後二次擬合
    all_dates = np.unique(np.concatenate([r[0] for r in resid.values()]))
    med_e = np.full(len(all_dates), np.nan)
    med_n = np.full(len(all_dates), np.nan)
    e_mat, n_mat = [], []
    for code, (d, re_, rn, keep) in resid.items():
        s = pd.Series(re_, index=d).sort_index()
        sn_ = pd.Series(rn, index=d).sort_index()
        e_mat.append(s.reindex(all_dates).to_numpy())
        n_mat.append(sn_.reindex(all_dates).to_numpy())
    E = np.array(e_mat); N = np.array(n_mat)
    med_e = np.nanmedian(E, axis=0); med_n = np.nanmedian(N, axis=0)
    med_e_s = pd.Series(med_e, index=all_dates); med_n_s = pd.Series(med_n, index=all_dates)
    med_e_s = med_e_s.interpolate(limit=30).fillna(0.0)
    med_n_s = med_n_s.interpolate(limit=30).fillna(0.0)
    out = {}
    for code, g in series_cache.items():
        d = g['date'].to_numpy()
        t = g['decimal_year'].to_numpy()
        keep = np.ones(len(g), dtype=bool)
        if mask_fn is not None:
            keep = mask_fn(code, d)
        ce = med_e_s.reindex(d).to_numpy()
        cn = med_n_s.reindex(d).to_numpy()
        e = g['east'].to_numpy() * MM_PER_YR - np.where(np.isfinite(ce), ce, 0.0)
        n = g['north'].to_numpy() * MM_PER_YR - np.where(np.isfinite(cn), cn, 0.0)
        ve, ne = robust_line_fit(t[keep], e[keep])
        vn, nn = robust_line_fit(t[keep], n[keep])
        out[code] = {'v_e': ve, 'v_n': vn, 'n_days': int(keep.sum()), 'n_fit_e': ne, 'n_fit_n': nn}
    return out

def triangle_fields(x, y, ve, vn):
    tri = Delaunay(np.column_stack([x, y]))
    rows = []
    for simp in tri.simplices:
        xi = x[simp]; yi = y[simp]
        A = np.column_stack([np.ones(3), xi, yi])
        try:
            a_e = np.linalg.solve(A, ve[simp])
            a_n = np.linalg.solve(A, vn[simp])
        except np.linalg.LinAlgError:
            continue
        dudx, dudy = a_e[1], a_e[2]
        dvdx, dvdy = a_n[1], a_n[2]
        e_xx, e_yy = dudx, dvdy
        e_xy = 0.5 * (dudy + dvdx)
        omega = 0.5 * (dvdx - dudy)
        strain_mag = math.sqrt(e_xx**2 + e_yy**2 + 2.0 * e_xy**2)  # second invariant
        cx, cy = xi.mean(), yi.mean()
        area = 0.5 * abs((xi[1] - xi[0]) * (yi[2] - yi[0]) - (xi[2] - xi[0]) * (yi[1] - yi[0]))
        rows.append((cx, cy, e_xx, e_yy, e_xy, omega, strain_mag, area))
    arr = np.array(rows, dtype=float)
    return arr  # cx, cy, e_xx, e_yy, e_xy, omega, strain_mag, area

def grid_stats(tri_arr, resid_grid, lon1d, lat1d):
    cx, cy = tri_arr[:, 0], tri_arr[:, 1]
    Sm = LinearNDInterpolator(np.column_stack([cx, cy]), tri_arr[:, 6])
    Om = LinearNDInterpolator(np.column_stack([cx, cy]), np.abs(tri_arr[:, 5]))
    LON, LAT = np.meshgrid(lon1d, lat1d)
    S = Sm(LON, LAT); O = Om(LON, LAT)
    # 度/公里：以緯向 0.25° 換算；梯度採 grid 單位(1/°) 後再換成 1/km
    dSdlat, dSdlon = np.gradient(S, lat1d[1] - lat1d[0], lon1d[1] - lon1d[0])
    coslat = np.cos(np.radians(LAT))
    # |∇| in mixed deg units → scale lon derivative by 1/(cosφ) with lat scaling ~equal; use approx km conversion
    gy = dSdlat / 110.57
    gx = dSdlon / (111.32 * coslat)
    grad_mag = np.hypot(gx, gy)
    # 邊界一圈梯度設 NaN（np.gradient 邊緣不可信）
    grad_mag[0, :] = grad_mag[-1, :] = np.nan
    grad_mag[:, 0] = grad_mag[:, -1] = np.nan
    R = resid_grid
    valid = np.isfinite(S) & np.isfinite(O) & np.isfinite(grad_mag) & np.isfinite(R)
    xs_g, xs_o, xs_m, ys = grad_mag[valid], O[valid], S[valid], R[valid]
    n = int(valid.sum())
    out = {'n_cells': n}
    for name, x in (('grad', xs_g), ('rot', xs_o), ('mag', xs_m)):
        if n >= 10:
            rs, p = spearmanr(x, ys)
            out[f'spearman_{name}'] = float(rs)
            out[f'spearman_{name}_p_two-sided'] = float(p)
        else:
            out[f'spearman_{name}'] = None; out[f'spearman_{name}_p_two-sided'] = None
    out['moran_grad_resid'] = cross_moran(grad_mag, R, valid)
    out['moran_rot_resid'] = cross_moran(O, R, valid)
    out['strain_grid'] = S.tolist(); out['omega_grid'] = O.tolist()
    out['grad_grid'] = grad_mag.tolist(); out['valid_grid'] = valid.tolist()
    return out

def cross_moran(x, y, valid):
    # 交叉 Moran's I：rook 4-鄰接、N/W 縮放、除以 dx·dy 之 rms（相關型正規化）
    Xv = np.where(valid, x, np.nan); Yv = np.where(valid, y, np.nan)
    idx = np.where(valid.reshape(-1))[0]
    xv = Xv.reshape(-1)[idx]; yv = Yv.reshape(-1)[idx]
    mx, my = xv.mean(), yv.mean()
    dx = xv - mx; dy = yv - my
    ny, nx = valid.shape
    num = 0.0; W = 0.0
    gx = idx % nx; gy = idx // nx
    pos = {i: k for k, i in enumerate(idx)}
    for k in range(len(idx)):
        i = idx[k]
        for j in (i - 1, i + 1, i - nx, i + nx):
            if j in pos:
                # 防止跨列環繞：左右鄰居須同列
                if (j == i - 1 or j == i + 1) and (j // nx != i // nx):
                    continue
                num += dx[k] * dy[pos[j]]; W += 1.0
    if W == 0:
        return None
    den = math.sqrt((dx**2).sum() * (dy**2).sum())
    if den == 0:
        return None
    return float((len(idx) / W) * num / den)

def cell_area_km2(lat1d):
    areas = np.zeros((len(lat1d), len(GRID_LON)))
    for i, la in enumerate(lat1d):
        dN = 0.25 * 110.57
        dE = 0.25 * 111.32 * math.cos(math.radians(la))
        areas[i, :] = dN * dE
    return areas

def background_residual_grid(x_bg, y_bg, lon1d, lat1d):
    obs, _, _ = np.histogram2d(y_bg, x_bg, bins=[np.append(lat1d - 0.125, lat1d[-1] + 0.125),
                                                 np.append(lon1d - 0.125, lon1d[-1] + 0.125)])
    areas = cell_area_km2(lat1d)
    w = areas / areas.sum()
    n_bg = obs.sum()
    exp = n_bg * w
    with np.errstate(divide='ignore', invalid='ignore'):
        resid = np.log((obs + 0.5) / (exp + 0.5))
    return resid

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['analyze', 'null'], default='analyze')
    ap.add_argument('--az-nulls', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=20261224)
    ap.add_argument('--null-catalogs', type=int, default=200)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    meta = pd.read_csv(META, low_memory=False)
    meta = meta.dropna(subset=['Maker', 'Longtitude', 'Latitute'])
    meta = meta.set_index('Maker')
    print(f'stations meta={len(meta)}')
    # ---- 只讀 2010-2017 ----
    series = {}
    for f in os.listdir(TS_DIR):
        if not f.endswith('.enu'):
            continue
        code = f[:-4]
        g = load_series(os.path.join(TS_DIR, f))
        g = g[(g['date'] >= pd.Timestamp(TRAIN_START)) & (g['date'] < pd.Timestamp(TRAIN_END))]
        g = g.sort_values('date').reset_index(drop=True)
        if len(g) >= 365:  # 至少一年
            series[code] = g
    print(f'stations with >=365d in train window: {len(series)}')
    # ---- 震後鬆弛雙段扣：M>=6.4 之 80 km 站點，快窗 [0,90d)、慢窗 [90,730d] ----
    import sys
    sys.path.insert(0, 'pipeline/src')
    import importlib.util
    spec = importlib.util.spec_from_file_location('pa', 'pipeline/src/56_proposal_a_pipeline.py')
    pa = importlib.util.module_from_spec(spec); spec.loader.exec_module(pa)
    t_ev, lat_ev, lon_ev, ml_ev = pa.load_region(TRAIN_START, TRAIN_END)
    big = np.where(ml_ev >= 6.4)[0]
    mainshocks = [(str(pd.Timestamp(t_ev[i]).date()), float(lat_ev[i]), float(lon_ev[i]), float(ml_ev[i])) for i in big]
    print('M>=6.4 in train window:', mainshocks)
    mask_records = []
    def mask_fn(code, dates):
        if code not in meta.index:
            return np.ones(len(dates), dtype=bool)
        la, lo = meta.loc[code, 'Latitute'], meta.loc[code, 'Longtitude']
        keep = np.ones(len(dates), dtype=bool)
        for (d0, mla, mlo, mmag) in mainshocks:
            d0t = pd.Timestamp(d0)
            dx = (lo - mlo) * math.cos(math.radians(mla)) * 111.32
            dy = (la - mla) * 110.57
            if math.hypot(dx, dy) > POST_RADIUS_KM:
                continue
            dt = (pd.to_datetime(dates) - d0t) / pd.Timedelta(days=1)
            fast = (dt >= 0) & (dt < FAST_DAYS)
            slow = (dt >= FAST_DAYS) & (dt < SLOW_DAYS)
            keep = keep & ~fast & ~slow  # 兩段都扣
            nmask = int(fast.sum() + slow.sum())
            if nmask:
                mask_records.append({'station': code, 'mainshock': d0, 'masked_days': nmask})
        return keep
    vel = station_velocities(meta, series, mask_fn=mask_fn)
    ok = {c: v for c, v in vel.items() if np.isfinite(v['v_e']) and np.isfinite(v['v_n'])}
    print(f'stations with valid velocity: {len(ok)}')
    codes = sorted(ok)
    slat = np.array([meta.loc[c, 'Latitute'] for c in codes])
    slon = np.array([meta.loc[c, 'Longtitude'] for c in codes])
    ve = np.array([ok[c]['v_e'] for c in codes])
    vn = np.array([ok[c]['v_n'] for c in codes])
    lon0, lat0 = slon.mean(), slat.mean()
    kx, ky = equirect_km(lat0)
    X = (slon - lon0) * kx; Y = (slat - lat0) * ky
    tri = triangle_fields(X, Y, ve, vn)
    # 轉回經緯度供 grid 插值
    tri_geo = tri.copy()
    tri_geo[:, 0] = tri[:, 0] / kx + lon0
    tri_geo[:, 1] = tri[:, 1] / ky + lat0
    # ---- ETAS 背景空間殘差（只用既有參數去叢集，不重訓） ----
    t_bg, lat_bg, lon_bg, ml_bg = pa.load_region(TRAIN_START, TRAIN_END)
    span_days = float((t_bg[-1] - t_bg[0]) / np.timedelta64(1, 'D'))
    rate = len(t_bg) / span_days
    mu_bg_rate = rate * (1.0 - pa._gr_offspring_mean())
    mask_bg = pa.decluster_etas(t_bg, lat_bg, lon_bg, ml_bg, mu_bg_rate, seed=args.seed)
    bx, by = lon_bg[mask_bg], lat_bg[mask_bg]
    print(f'events={len(t_bg)} background={len(bx)} mu_bg={mu_bg_rate:.4f}/d')
    resid = background_residual_grid(bx, by, GRID_LON, GRID_LAT)
    # ---- 觀測統計 ----
    res_obs = grid_stats(tri_geo, resid, GRID_LON, GRID_LAT)
    # ---- null (i)：應變場方位隨機化（逐站獨立旋轉 v 向量），1000 次 ----
    rng = np.random.default_rng(args.seed)
    null_s = {'grad': [], 'rot': [], 'mag': [], 'moran_grad': [], 'moran_rot': []}
    for it in range(args.az_nulls):
        ang = rng.uniform(0, 2 * np.pi, size=len(codes))
        ce, se_ = np.cos(ang), np.sin(ang)
        ve_r = ve * ce - vn * se_
        vn_r = ve * se_ + vn * ce
        tri_r = triangle_fields(X, Y, ve_r, vn_r)
        tri_r_geo = tri_r.copy()
        tri_r_geo[:, 0] = tri_r[:, 0] / kx + lon0
        tri_r_geo[:, 1] = tri_r[:, 1] / ky + lat0
        r = grid_stats(tri_r_geo, resid, GRID_LON, GRID_LAT)
        for k in ('grad', 'rot', 'mag'):
            null_s[k].append(r[f'spearman_{k}'])
        null_s['moran_grad'].append(r['moran_grad_resid'])
        null_s['moran_rot'].append(r['moran_rot_resid'])
        if (it + 1) % 100 == 0:
            print(f'[az-null] {it + 1}/{args.az_nulls}')
    def emp_p(obs, nulls):
        nulls = [v for v in nulls if v is not None and np.isfinite(v)]
        if obs is None or not nulls:
            return None
        return float((1 + sum(abs(v) >= abs(obs) for v in nulls)) / (len(nulls) + 1))
    out = {
        'mainshocks_masked_80km': mainshocks,
        'station_mask_records': mask_records,
        'n_stations_meta': int(len(meta)), 'n_stations_fit': int(len(codes)), 'n_triangles': int(len(tri_geo)),
        'n_cells': res_obs['n_cells'],
        'observed': {k: res_obs[k] for k in res_obs if not k.endswith('_grid')},
        'p_spearman_grad_aznull_two-sided': emp_p(res_obs['spearman_grad'], null_s['grad']),
        'p_spearman_rot_aznull_two-sided': emp_p(res_obs['spearman_rot'], null_s['rot']),
        'p_spearman_mag_aznull_two-sided': emp_p(res_obs['spearman_mag'], null_s['mag']),
        'p_moran_grad_aznull_two-sided': emp_p(res_obs['moran_grad_resid'], null_s['moran_grad']),
        'p_moran_rot_aznull_two-sided': emp_p(res_obs['moran_rot_resid'], null_s['moran_rot']),
    }
    # ---- null (ii)：殘差場正交破壞（90° 旋轉對非方形網格無定義，改以南北鏡像；180° 照原計畫） ----
    # 網格為 lat×lon 非方形（18×14），np.rot90(k=1) 會對調軸向，無法與應變場同形狀對齊。
    # 以 flipud（南北鏡像 180° 以外之另一正交破壞）替代 90°，並在報告揭露與草案文字之偏離。
    orth_transforms = {'mirror_ns': np.flipud(resid), 'rotation180': np.rot90(resid, 2)}
    for name, Rt in orth_transforms.items():
        r = grid_stats(tri_geo, Rt, GRID_LON, GRID_LAT)
        out[name] = {k2: v for k2, v in r.items() if not k2.endswith('_grid')}
    with open(os.path.join(OUT_DIR, 'calt_results.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    # grid 明細（給報告/圖用）
    np.savez_compressed(os.path.join(OUT_DIR, 'calt_grids.npz'),
                        resid=resid, S=np.array(res_obs['strain_grid']), O=np.array(res_obs['omega_grid']),
                        grad=np.array(res_obs['grad_grid']), valid=np.array(res_obs['valid_grid']))
    print(json.dumps({k: v for k, v in out.items() if k not in ('station_mask_records',)}, ensure_ascii=False, indent=1)[:4000])

if __name__ == '__main__':
    main()
