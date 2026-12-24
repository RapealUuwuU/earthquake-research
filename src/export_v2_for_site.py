import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
SITE_DATA_DIR = BASE_DIR.parent / "i-can-predict-quakes" / "public" / "data"
sys.path.insert(0, str(BASE_DIR / "pipeline" / "src"))
from eqforecast import hazard as hz

INPUT_PATH = BASE_DIR / "pipeline" / "data" / "clean_gdms_1991_2026.parquet"
V2_DIR = BASE_DIR / "results" / "v2_ablation"
BASE_RES = BASE_DIR / "results" / "clean_baseline"
ARENA_FIG = BASE_DIR / "results" / "human_vs_ai_arena" / "fig_human_vs_v2_arena.png"

print("=" * 80)
print("匯出 v2.0 基準資料至 i-can-predict-quakes\\public\\data\\v2_forecast.json")
print("=" * 80)

meta_v12 = json.loads((BASE_RES / "params.json").read_text(encoding="utf-8"))
meta_v2 = json.loads((V2_DIR / "ablation_summary.json").read_text(encoding="utf-8"))
m2_dict = {k: v for k, v in meta_v2["m2_params"].items() if k not in ("k_cell", "k_win")}
prm = hz.HazardParams(**m2_dict)

gcfg = meta_v12["grid"]
grid = hz.Grid(
    lat_min=gcfg["lat_min"],
    lat_max=gcfg["lat_max"],
    lon_min=gcfg["lon_min"],
    lon_max=gcfg["lon_max"],
    deg=gcfg["deg"],
)

df = pd.read_parquet(INPUT_PATH)
df["time"] = pd.to_datetime(df["time"]).dt.tz_localize(None)
df = df[(df["time"] >= "1991-01-01") & (df["time"] <= "2026-09-30") & (df["ml"] >= 3.0)].copy()
events = df[["time", "lat", "lon", "ml", "depth"]].sort_values("time").reset_index(drop=True)

t0 = np.datetime64("2026-09-30T00:00:00", "us")
T = 7.0
cat = hz.Catalog(events, grid, prm.m_ref)
bg = hz.background_rate(cat, t0, prm.sigma_bg, prm.floor_frac) * T

ni, nj = grid.shape
n_cells = ni * nj
lat_c = grid.lat_min + (np.arange(ni) + 0.5) * grid.deg
lon_c = grid.lon_min + (np.arange(nj) + 0.5) * grid.deg
LAT_G, LON_G = np.meshgrid(lat_c, lon_c, indexing="ij")
KM_CELL = hz.cell_km(grid)
U_PAR = np.array([np.cos(np.radians(20.0)), np.sin(np.radians(20.0))])
U_PERP = np.array([-np.sin(np.radians(20.0)), np.cos(np.radians(20.0))])

a_idx = cat.before(t0 - np.timedelta64(int(prm.lookback_days * 86400), "s"))
b_idx = cat.before(t0)
age = (t0 - cat.time[a_idx:b_idx]) / hz.DAY
ml = cat.ml[a_idx:b_idx]
boost = 10.0 ** (prm.alpha * (ml - prm.m_ref))
w = boost * hz.omori_integral(age, T, prm.c, prm.p)

ev_mref = events[events["ml"] >= prm.m_ref]
_, _, ok_m = grid.cell_index(ev_mref["lat"].to_numpy(), ev_mref["lon"].to_numpy())
ev_mref = ev_mref[ok_m].sort_values("time")
cat_lats = ev_mref["lat"].to_numpy(float)
cat_lons = ev_mref["lon"].to_numpy(float)
ev_t = events["time"].to_numpy("datetime64[us]")
ev_lat = events["lat"].to_numpy(float)
ev_lon = events["lon"].to_numpy(float)

st = np.zeros((ni, nj))
minor = ml < 5.5
box = np.digitize(ml[minor], hz.KERNEL_EDGES)
for k in np.unique(box):
    sel = box == k
    fld = np.bincount(cat.flat[a_idx:b_idx][minor][sel], weights=w[minor][sel], minlength=n_cells).reshape((ni, nj))
    st += hz._smooth(fld, float(hz.kernel_sigma(hz.KERNEL_REPS[k], prm.sigma_st, prm.d_frac, KM_CELL)))

for idx in np.where(~minor)[0]:
    g_i = a_idx + idx
    m_v = ml[idx]
    lat_m, lon_m, t_m = cat_lats[g_i], cat_lons[g_i], cat.time[g_i]
    sig_par = max(prm.sigma_st * KM_CELL, max(prm.d_frac, 0.75) * hz.rupture_km(m_v))
    sig_perp = 0.35 * sig_par
    cov = (sig_par ** 2) * np.outer(U_PAR, U_PAR) + (sig_perp ** 2) * np.outer(U_PERP, U_PERP)
    i_lo = int(np.searchsorted(ev_t, t_m, side="right"))
    i_hi = int(np.searchsorted(ev_t, min(t0, t_m + np.timedelta64(7, "D")), side="left"))
    if i_hi - i_lo >= 5:
        dy = (ev_lat[i_lo:i_hi] - lat_m) * hz.KM_PER_DEG
        dx = (ev_lon[i_lo:i_hi] - lon_m) * hz.KM_PER_DEG * np.cos(np.radians(lat_m))
        in_r = np.hypot(dy, dx) <= max(35.0, 2.5 * hz.rupture_km(m_v))
        if np.sum(in_r) >= 5:
            pts = np.column_stack([dy[in_r], dx[in_r]])
            w_e = np.sum(in_r) / (np.sum(in_r) + 8.0)
            cov = (1.0 - w_e) * cov + w_e * ((pts.T @ pts) / np.sum(in_r))
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.clip(eigvals, (0.4 * KM_CELL) ** 2, 75.0 ** 2)
    inv_c = np.linalg.inv(eigvecs @ np.diag(eigvals) @ eigvecs.T)
    dlat_k = (LAT_G - lat_m) * hz.KM_PER_DEG
    dlon_k = (LON_G - lon_m) * hz.KM_PER_DEG * np.cos(np.radians(lat_m))
    kern = np.exp(-0.5 * (inv_c[0, 0] * dlat_k**2 + 2 * inv_c[0, 1] * dlat_k * dlon_k + inv_c[1, 1] * dlon_k**2))
    if kern.sum() > 0:
        kern /= kern.sum()
    st += w[idx] * kern

exp_7d_m35 = prm.mu * bg + prm.K * st
k_cell = float(meta_v2["m2_params"]["k_cell"])
k_win = float(meta_v2["m2_params"]["k_win"])

payload = {
    "version": 1,
    "model": "v2.0 (M2_NBD_Anisotropic)",
    "preregistrationSha256": "a458e712465e1a99e499f44b88050085bf0264956c935679506abb6b5f084bcb",
    "benchmarkPeriod": {"start": "2019-01-01", "end": "2026-09-30", "weeks": 404, "eventsML35": 8622},
    "nbd": {"kCell": round(k_cell, 4), "kWin": round(k_win, 4)},
    "grid": {
        "latMin": grid.lat_min,
        "latMax": grid.lat_max,
        "lonMin": grid.lon_min,
        "lonMax": grid.lon_max,
        "deg": grid.deg,
        "rows": ni,
        "cols": nj,
        "expected7dML35": [round(float(x), 6) for x in exp_7d_m35.ravel()],
    },
    "arenaLeaderboard": [
        {"id": "v2_nbd_aniso", "name": "v2.0 物理統計模型 (NBD + 斷層橢圓核)", "igpe": 2.1712, "bss": 0.1136, "top10Capture": 0.793},
        {"id": "human_b_circle", "name": "人類玩家 B：忽略斷層正圓形直覺", "igpe": 1.9441, "bss": 0.0393, "top10Capture": 0.752},
        {"id": "human_c_static", "name": "人類玩家 C：靜態經驗熱點直覺", "igpe": 1.7258, "bss": 0.0387, "top10Capture": 0.747},
        {"id": "human_a_panic", "name": "人類玩家 A：近因恐慌型直覺", "igpe": -1.9575, "bss": -0.9231, "top10Capture": 0.582},
        {"id": "human_d_gambler", "name": "人類玩家 D：社群極端賭徒", "igpe": -0.7111, "bss": -0.1657, "top10Capture": 1.000},
    ],
}

raw_bytes = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
payload["sha256"] = hashlib.sha256(raw_bytes).hexdigest()

SITE_DATA_DIR.mkdir(parents=True, exist_ok=True)
out_file = SITE_DATA_DIR / "v2_forecast.json"
out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"已產出: {out_file} ({out_file.stat().st_size:,} bytes)")
print(f"SHA-256: {payload['sha256']}")
print(f"人機大對決圖檔是否存在: {ARENA_FIG.exists()}")
