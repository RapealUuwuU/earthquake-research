# 圍欄：只跑 C-alt 合成 ETAS null（train 段 2010-2017 對應規格；不開 2018+、不改 params）；
# 輸出到 pipeline/data/c_alt/calt_null_catalogs.json；不宣稱預測能力。
# 目的（17-10 v0.1 草案 §3.3.4 先決關卡）：200 個合成 ETAS 目錄中，對齊統計量達到觀測值強度之比例（FP）≤ 5% 方得進 val。
import argparse, json, math, os, sys, time
import numpy as np
import importlib.util
from scipy.stats import spearmanr

BASE = 'pipeline/data'
OUT_DIR = os.path.join(BASE, 'c_alt')
GRIDS = os.path.join(OUT_DIR, 'calt_grids.npz')
RESULTS = os.path.join(OUT_DIR, 'calt_results.json')
OUT_PATH = os.path.join(OUT_DIR, 'calt_null_catalogs.json')
TRAIN_START, TRAIN_END = '2010-01-01', '2018-01-01'
GRID_LON = np.arange(119.5, 123.0, 0.25)
GRID_LAT = np.arange(21.5, 26.0, 0.25)
BURN_DAYS = 3.0 * 365.25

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
    ap.add_argument('--catalogs', type=int, default=200)
    ap.add_argument('--seed', type=int, default=20261224)
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location('pa', 'pipeline/src/56_proposal_a_pipeline.py')
    pa = importlib.util.module_from_spec(spec); spec.loader.exec_module(pa)

    g = np.load(GRIDS)
    grad, omega, S, valid = g['grad'], g['O'], g['S'], g['valid']
    with open(RESULTS, 'r', encoding='utf-8') as f:
        obs_res = json.load(f)
    obs = {'grad': abs(obs_res['observed']['spearman_grad']),
           'rot': abs(obs_res['observed']['spearman_rot']),
           'mag': abs(obs_res['observed']['spearman_mag'])}

    t_ev, _, _, _ = pa.load_region(TRAIN_START, TRAIN_END)
    t_days = t_ev.astype('datetime64[ns]').astype(np.int64) / 86400e9
    span_days = float(t_days[-1] - t_days[0])
    rate = len(t_ev) / span_days
    mu_bg = rate * (1.0 - pa._gr_offspring_mean())
    print(f'[calt-null] rate={rate:.3f}/d span={span_days:.1f}d mu_bg={mu_bg:.4f}/d obs|rho|={obs}', flush=True)

    catalogs = []
    start_i = 0
    if os.path.exists(OUT_PATH):
        try:
            with open(OUT_PATH, 'r', encoding='utf-8') as f:
                prev = json.load(f)
            prev_cats = prev.get('catalogs', [])
            done_idx = sorted({c.get('idx') for c in prev_cats if c.get('idx') is not None})
            if done_idx and done_idx[0] == 0 and done_idx == list(range(done_idx[-1] + 1)):
                catalogs = list(prev_cats)
                start_i = done_idx[-1] + 1
                print(f'[calt-null] resume from idx {start_i}', flush=True)
        except Exception as e:
            print(f'[calt-null] 續跑載入失敗，從頭開始：{e}', flush=True)
            catalogs = []

    for i in range(start_i, args.catalogs):
        t0 = time.time()
        rng = np.random.default_rng(args.seed + i)
        t_d, la, lo, m = pa.simulate_etas_spatiotemporal(rng, span_days + BURN_DAYS, rate, BURN_DAYS)
        t_ns = np.datetime64(TRAIN_START) + (t_d * 86400e9).astype('timedelta64[ns]')
        mask_bg = pa.decluster_etas(t_ns, la, lo, m, mu_bg, seed=args.seed + i)
        resid = background_residual_grid(lo[mask_bg], la[mask_bg], GRID_LON, GRID_LAT)
        ys = resid[valid]
        rec = {'idx': i, 'n_events': int(len(t_d)), 'n_background': int(mask_bg.sum())}
        for name, x in (('grad', grad), ('rot', omega), ('mag', S)):
            xs = x[valid]
            if np.isfinite(xs).all() and np.isfinite(ys).all():
                rs, p = spearmanr(xs, ys)
                rec[f'spearman_{name}'] = float(rs)
                rec[f'p_{name}'] = float(p)
            else:
                rec[f'spearman_{name}'] = None; rec[f'p_{name}'] = None
        catalogs.append(rec)
        el = time.time() - t0
        print(f'[calt-null {i + 1}/{args.catalogs}] bg={rec["n_background"]} '
              f'rho_grad={rec.get("spearman_grad"):.3f} rho_rot={rec.get("spearman_rot"):.3f} '
              f'rho_mag={rec.get("spearman_mag"):.3f} ({el:.1f}s)', flush=True)
        with open(OUT_PATH, 'w', encoding='utf-8') as f:
            json.dump({'seed': args.seed, 'catalogs': catalogs,
                       'span_days': span_days, 'rate_per_day': rate, 'mu_bg': mu_bg,
                       'observed_abs_rho': obs}, f, ensure_ascii=False, indent=1)

    summary = {'n_catalogs': len(catalogs)}
    for name in ('grad', 'rot', 'mag'):
        vals = [abs(c[f'spearman_{name}']) for c in catalogs if c.get(f'spearman_{name}') is not None]
        pvals = [c[f'p_{name}'] for c in catalogs if c.get(f'p_{name}') is not None]
        if vals:
            summary[f'fp_{name}_exceed_obs'] = float(np.mean([v >= obs[name] for v in vals]))
            summary[f'median_abs_rho_{name}'] = float(np.median(vals))
            summary[f'p95_abs_rho_{name}'] = float(np.percentile(vals, 95))
            summary[f'frac_p05_{name}'] = float(np.mean([p < 0.05 for p in pvals]))
    summary['gate_max_fp'] = float(max(summary.get(f'fp_{n}_exceed_obs', 1.0) for n in ('grad', 'rot', 'mag')))
    summary['gate_pass'] = bool(summary['gate_max_fp'] <= 0.05)
    with open(os.path.join(OUT_DIR, 'calt_null_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print('[calt-null] summary:', json.dumps(summary, ensure_ascii=False), flush=True)

if __name__ == '__main__':
    main()
