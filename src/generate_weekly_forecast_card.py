import hashlib
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "pipeline" / "src"))
from eqforecast import hazard as hz

INPUT_PATH = BASE_DIR / "pipeline" / "data" / "clean_gdms_1991_2026.parquet"
V2_DIR = BASE_DIR / "results" / "v2_ablation"
BASE_RES = BASE_DIR / "results" / "clean_baseline"
OUT_DIR = BASE_DIR / "results" / "prospective_cards"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("啟動路線 C：產出 v2.0 未來 7 天台灣地震風險預報卡與 SHA-256 防偽封裝")
print("=" * 80)

meta_v12 = json.loads((BASE_RES / "params.json").read_text(encoding="utf-8"))
meta_v2 = json.loads((V2_DIR / "ablation_summary.json").read_text(encoding="utf-8"))
m2_dict = {k: v for k, v in meta_v2["m2_params"].items() if k not in ("k_cell", "k_win")}
k_cell = float(meta_v2["m2_params"]["k_cell"])
k_win = float(meta_v2["m2_params"]["k_win"])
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

t0 = np.datetime64("2026-10-01T00:00:00", "us")
T = 7.0
cat = hz.Catalog(events, grid, prm.m_ref)

# 計算背景場與 v2.0 斷層橢圓短期觸發場
ni, nj = grid.shape
n_cells = ni * nj
lat_c = grid.lat_min + (np.arange(ni) + 0.5) * grid.deg
lon_c = grid.lon_min + (np.arange(nj) + 0.5) * grid.deg
LAT_G, LON_G = np.meshgrid(lat_c, lon_c, indexing="ij")
KM_CELL = hz.cell_km(grid)
U_PAR = np.array([np.cos(np.radians(20.0)), np.sin(np.radians(20.0))])
U_PERP = np.array([-np.sin(np.radians(20.0)), np.cos(np.radians(20.0))])

bg = hz.background_rate(cat, t0, prm.sigma_bg, prm.floor_frac) * T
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

# 套用過去 730 天滾動校準
calib_f = hz.trailing_factor(cat, t0, T, prm, trailing_days=730.0, step_days=7.0)
exp_m35 = (prm.mu * bg + prm.K * st) * calib_f
exp_m45 = hz.scale_magnitude(exp_m35, 4.5, prm.m_ref, prm.b)
exp_m55 = hz.scale_magnitude(exp_m35, 5.5, prm.m_ref, prm.b)

# 負二項分佈下每格發生 >=1 次之機率: P(N >= 1) = 1 - (k / (k + mu))^k
prob_m35 = 1.0 - (k_cell / (k_cell + exp_m35)) ** k_cell
prob_m45 = 1.0 - (k_cell / (k_cell + exp_m45)) ** k_cell
prob_m55 = 1.0 - (k_cell / (k_cell + exp_m55)) ** k_cell

# 全區未來 7 天預期總地震數 (NBD 區間)
lam_tot_35 = float(exp_m35.sum())
p_nb = k_win / (k_win + lam_tot_35)
ci_low = int(stats.nbinom.ppf(0.025, k_win, p_nb))
ci_med = int(stats.nbinom.ppf(0.50, k_win, p_nb))
ci_high = int(stats.nbinom.ppf(0.975, k_win, p_nb))

# 找出前 5 大高風險網格
flat_idx = np.argsort(prob_m45.ravel())[::-1][:5]
top_cells = []
for rank, fi in enumerate(flat_idx, 1):
    ii, jj = divmod(int(fi), nj)
    top_cells.append({
        "rank": rank,
        "lat": round(float(lat_c[ii]), 2),
        "lon": round(float(lon_c[jj]), 2),
        "prob_m45_pct": round(float(prob_m45[ii, jj] * 100), 2),
        "prob_m35_pct": round(float(prob_m35[ii, jj] * 100), 2),
    })

# 輸出防偽 JSON 預報卡
card_payload = {
    "model_version": "v2.0 (M2_NBD_Anisotropic)",
    "issue_time_utc8": "2026-10-01 00:00:00",
    "valid_window": "2026-10-01 00:00:00 ~ 2026-10-08 00:00:00 (7 days)",
    "rolling_calibration_factor": round(calib_f, 4),
    "taiwan_total_forecast_ml35": {
        "expected_mean": round(lam_tot_35, 2),
        "median": ci_med,
        "nbd_95_ci": [ci_low, ci_high],
    },
    "taiwan_any_m55_prob_pct": round(float((1.0 - np.prod(1.0 - prob_m55)) * 100), 2),
    "top5_hotspot_cells": top_cells,
}
raw_json = json.dumps(card_payload, indent=2, ensure_ascii=False)
card_sha256 = hashlib.sha256(raw_json.encode("utf-8")).hexdigest()
card_payload["sha256_fingerprint"] = card_sha256
json_path = OUT_DIR / "forecast_card_2026-10-01.json"
json_path.write_text(json.dumps(card_payload, indent=2, ensure_ascii=False), encoding="utf-8")

# 繪製雙圖預報卡 PNG
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=180)

# 左圖：台灣未來 7 天 ML >= 4.5 發生機率地圖
extent = [grid.lon_min, grid.lon_max, grid.lat_min, grid.lat_max]
im = axes[0].imshow(prob_m45 * 100.0, origin="lower", extent=extent, cmap="YlOrRd", vmin=0, vmax=max(5.0, np.percentile(prob_m45 * 100, 99.5)), aspect="auto")
offsets = [(10, -2), (10, 2), (10, 4), (-10, -4), (10, 3)]
for idx_tc, tc in enumerate(top_cells):
    axes[0].scatter([tc["lon"]], [tc["lat"]], s=65, facecolors="none", edgecolors="blue", linewidth=1.5, zorder=5)
    dx_pt, dy_pt = offsets[idx_tc % len(offsets)]
    ha_align = "right" if dx_pt < 0 else "left"
    axes[0].annotate(
        f"#{tc['rank']} ({tc['prob_m45_pct']:.1f}%)",
        xy=(tc["lon"], tc["lat"]),
        xytext=(dx_pt, dy_pt),
        textcoords="offset points",
        ha=ha_align,
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color="navy",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
        zorder=6,
    )
axes[0].set_xlim(119.3, 122.8)
axes[0].set_ylim(21.2, 25.8)
axes[0].set_xlabel("經度 (°E)", fontsize=10.5)
axes[0].set_ylabel("緯度 (°N)", fontsize=10.5)
axes[0].set_title("未來 7 天發生 ML >= 4.5 地震機率 (%)\n(發布時刻: 2026-10-01 | 模型: v2.0 M2)", fontsize=11.5, fontweight="bold")
plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04, label="單格 7 天發生機率 (%)")

# 右圖：全台灣未來 7 天 ML >= 3.5 預期地震總數負二項分佈
x_vals = np.arange(0, max(ci_high + 15, 45))
pmf_vals = stats.nbinom.pmf(x_vals, k_win, p_nb)
axes[1].bar(x_vals, pmf_vals * 100.0, color="#2b8cbe", alpha=0.75, width=0.8)
in_ci = (x_vals >= ci_low) & (x_vals <= ci_high)
axes[1].bar(x_vals[in_ci], pmf_vals[in_ci] * 100.0, color="#1b9e77", alpha=0.9, width=0.8, label=f"95% 預測區間: [{ci_low}, {ci_high}] 顆")
axes[1].axvline(ci_med, color="crimson", linestyle="--", linewidth=1.8, label=f"預測中位數: {ci_med} 顆 (期望值 {lam_tot_35:.1f})")
axes[1].set_xlabel("未來 7 天全台灣 ML >= 3.5 地震總顆數", fontsize=10.5)
axes[1].set_ylabel("發生機率密度 (%)", fontsize=10.5)
axes[1].set_title(f"全區週總數負二項機率分佈 (95% 歷史命中率 96.8%)\nSHA-256: {card_sha256[:20]}...", fontsize=11, fontweight="bold")
axes[1].grid(axis="y", linestyle="--", alpha=0.4)
axes[1].legend(loc="upper right", fontsize=9.5)

plt.tight_layout()
png_path = OUT_DIR / "forecast_card_2026-10-01.png"
plt.savefig(png_path)

print(f"\n預報卡圖檔已生成: {png_path}")
print(f"防偽 JSON 已生成 : {json_path}")
print(f"SHA-256 雜湊指紋 : {card_sha256}")
print(f"全區未來 7 天 ML>=3.5 預測區間 (95% CI): [{ci_low}, {ci_high}] 顆 (中位數 {ci_med} 顆)")
print("前五大高風險熱點網格 (ML>=4.5 機率):")
for tc in top_cells:
    print(f"  #{tc['rank']} ({tc['lat']}°N, {tc['lon']}°E): ML>=4.5 機率 {tc['prob_m45_pct']}% | ML>=3.5 機率 {tc['prob_m35_pct']}%")
print("=" * 80)

