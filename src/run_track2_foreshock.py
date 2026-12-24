import json
import time
import urllib.request
from io import StringIO
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold

BASE_DIR = Path(__file__).resolve().parents[1]
GDMS_PATH = BASE_DIR / "pipeline" / "data" / "clean_gdms_1991_2026.parquet"
SOCAL_CACHE = BASE_DIR / "pipeline" / "data" / "usgs_socal_2000_2026.parquet"
OUT_DIR = BASE_DIR / "results" / "track2_foreshock"
OUT_DIR.mkdir(parents=True, exist_ok=True)

KM_PER_DEG = 111.195

print("=" * 80)
print("啟動主軸二 (Track 2)：跨台、美兩區條件式前震升級判別實驗 (b+ 與擴散率)")
print("=" * 80)

# 1. 載入台灣 GDMS 乾淨目錄 (1991-2026, ML >= 3.0)
print("[1/4] 載入台灣 GDMS 乾淨目錄...")
df_tw = pd.read_parquet(GDMS_PATH)
df_tw["time"] = pd.to_datetime(df_tw["time"]).dt.tz_localize(None)
df_tw = df_tw[(df_tw["time"] >= "1991-01-01") & (df_tw["time"] <= "2026-09-30") & (df_tw["ml"] >= 3.0)].copy()
df_tw = df_tw[["time", "lat", "lon", "ml"]].dropna().sort_values("time").reset_index(drop=True)
print(f"  台灣 GDMS 事件數: {len(df_tw):,} 筆")

# 2. 載入或抓取美國南加州 USGS 目錄 (2000-2026, M >= 2.5)
def load_or_fetch_socal():
    if SOCAL_CACHE.exists():
        print("[2/4] 從本地快取載入美國南加州目錄...")
        return pd.read_parquet(SOCAL_CACHE)
    print("[2/4] 正在從 USGS API 抓取 2000-2026 南加州地震目錄 (自動分段下載並快取)...")
    chunks = []
    years = list(range(2000, 2027, 2))
    for i in range(len(years) - 1):
        y0, y1 = f"{years[i]}-01-01", f"{years[i+1]}-01-01"
        url = (
            "https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv"
            f"&starttime={y0}&endtime={y1}&minmagnitude=2.5"
            "&minlatitude=32.0&maxlatitude=36.5&minlongitude=-121.5&maxlongitude=-114.5"
        )
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                txt = resp.read().decode("utf-8")
            sub = pd.read_csv(StringIO(txt))
            if len(sub) > 0:
                sub = sub.rename(columns={"latitude": "lat", "longitude": "lon", "mag": "ml"})
                sub["time"] = pd.to_datetime(sub["time"]).dt.tz_localize(None)
                chunks.append(sub[["time", "lat", "lon", "ml"]].dropna())
                print(f"    已下載 {y0} ~ {y1}: {len(sub):,} 筆")
            time.sleep(0.3)
        except Exception as e:
            print(f"    警告: {y0} ~ {y1} 下載略過 ({e})")
    if not chunks:
        return pd.DataFrame(columns=["time", "lat", "lon", "ml"])
    df_ca = pd.concat(chunks, ignore_index=True).drop_duplicates(subset=["time", "lat", "lon"])
    df_ca = df_ca[(df_ca["time"] <= "2026-09-30") & (df_ca["ml"] >= 2.5)].sort_values("time").reset_index(drop=True)
    df_ca.to_parquet(SOCAL_CACHE, index=False)
    print(f"  南加州目錄快取完成: {len(df_ca):,} 筆")
    return df_ca

df_ca = load_or_fetch_socal()

# 3. 定義抗 STAI 偏差之 b+ 估計量 (van der Elst, 2021) 與特徵萃取器
def estimate_b_positive(mags, delta_min=0.2):
    """僅使用相鄰事件之正規模差 (M_{i+1} - M_i >= delta_min) 估計 b+，消除主震後早期漏記偏差"""
    m = np.asarray(mags, float)
    if len(m) < 5:
        return np.nan, 0
    dm = np.diff(m)
    pos = dm[dm >= delta_min - 1e-9]
    n_pos = len(pos)
    if n_pos < 12:
        return np.nan, n_pos
    # 離散化 0.1 規模之最大概似修正
    mean_excess = np.mean(pos - delta_min)
    b_pos = float(np.log10(np.e) / (mean_excess + 0.05))
    return float(np.clip(b_pos, 0.3, 2.5)), n_pos

def estimate_aki_utsu(mags, mc):
    m = np.asarray(mags, float)
    m = m[m >= mc]
    if len(m) < 15:
        return np.nan
    return float(np.clip(np.log10(np.e) / (np.mean(m) - (mc - 0.05)), 0.3, 2.5))

def extract_sequences(df, region_name, mc_bg, m0_thresh=4.5, obs_hours=24.0, pred_days=7.0):
    t_arr = df["time"].to_numpy("datetime64[us]")
    lat_arr = df["lat"].to_numpy(float)
    lon_arr = df["lon"].to_numpy(float)
    ml_arr = df["ml"].to_numpy(float)

    b_bg, _ = estimate_b_positive(ml_arr[ml_arr >= mc_bg], delta_min=0.2)
    if np.isnan(b_bg):
        b_bg = 0.95

    obs_td = np.timedelta64(int(obs_hours * 3600), "s")
    pred_td = np.timedelta64(int(pred_days * 86400), "s")
    pre_td = np.timedelta64(7, "D")
    t_max_limit = t_arr[-1] - obs_td - pred_td

    cand_idx = np.where((ml_arr >= m0_thresh) & (t_arr <= t_max_limit))[0]
    records = []

    for idx in cand_idx:
        t0 = t_arr[idx]
        lat0, lon0, m0 = lat_arr[idx], lon_arr[idx], ml_arr[idx]
        r_seq = max(35.0, 2.5 * (0.01 * (10.0 ** (0.5 * m0))))

        # 獨立序列檢核：確認 t0 前 7 天內、距離 r_seq 內沒有規模 >= m0 的更大事件（避免把晚期餘震誤當獨立主震）
        i_pre = int(np.searchsorted(t_arr, t0 - pre_td, side="left"))
        if idx > i_pre:
            d_pre = np.hypot((lat_arr[i_pre:idx] - lat0) * KM_PER_DEG, (lon_arr[i_pre:idx] - lon0) * KM_PER_DEG * np.cos(np.radians(lat0)))
            if np.any((d_pre <= r_seq) & (ml_arr[i_pre:idx] >= m0)):
                continue

        # 嚴格因果觀測窗: (t0, t0 + 24h]
        i_obs_lo = idx + 1
        i_obs_hi = int(np.searchsorted(t_arr, t0 + obs_td, side="right"))
        if i_obs_hi <= i_obs_lo:
            continue

        d_obs = np.hypot((lat_arr[i_obs_lo:i_obs_hi] - lat0) * KM_PER_DEG, (lon_arr[i_obs_lo:i_obs_hi] - lon0) * KM_PER_DEG * np.cos(np.radians(lat0)))
        in_seq = d_obs <= r_seq
        seq_mags = ml_arr[i_obs_lo:i_obs_hi][in_seq]
        seq_times = t_arr[i_obs_lo:i_obs_hi][in_seq]
        seq_dists = d_obs[in_seq]

        b_pos, n_pos = estimate_b_positive(seq_mags, delta_min=0.2)
        if np.isnan(b_pos):
            continue
        b_aki = estimate_aki_utsu(seq_mags, mc_bg)
        if np.isnan(b_aki):
            b_aki = b_bg

        # 特徵 2: 早期餘震對數時間空間擴散遷移率 (km / log10_hr)
        dt_hr = np.maximum((seq_times - t0) / np.timedelta64(1, "h"), 0.05)
        log_t = np.log10(dt_hr)
        if np.std(log_t) > 1e-4 and len(seq_dists) >= 5:
            diff_slope = float(np.polyfit(log_t, seq_dists, 1)[0])
        else:
            diff_slope = 0.0

        # 目標標籤: (t0 + 24h, t0 + 8d] 內是否發生 >= m0 的更大主震
        i_pr_lo = i_obs_hi
        i_pr_hi = int(np.searchsorted(t_arr, t0 + obs_td + pred_td, side="right"))
        upgraded = 0
        if i_pr_hi > i_pr_lo:
            d_pr = np.hypot((lat_arr[i_pr_lo:i_pr_hi] - lat0) * KM_PER_DEG, (lon_arr[i_pr_lo:i_pr_hi] - lon0) * KM_PER_DEG * np.cos(np.radians(lat0)))
            if np.any((d_pr <= r_seq) & (ml_arr[i_pr_lo:i_pr_hi] >= m0)):
                upgraded = 1

        records.append({
            "region": region_name,
            "time": str(t0),
            "m0": float(m0),
            "n_obs_24h": int(len(seq_mags)),
            "n_pos_pairs": int(n_pos),
            "b_bg": float(b_bg),
            "b_pos": float(b_pos),
            "delta_b_pos": float(b_pos - b_bg),
            "delta_b_aki": float(b_aki - b_bg),
            "diff_slope": float(np.clip(diff_slope, -30.0, 50.0)),
            "upgraded": int(upgraded),
        })

    out_df = pd.DataFrame(records)
    if len(out_df) > 0:
        # 計算區域校準 ETAS 預期產率與基準升級機率 (作為固定偏移項 Offset)
        exp_n = np.maximum(0.15 * (10.0 ** (0.65 * (out_df["m0"] - mc_bg))), 0.2)
        out_df["log_prod_excess"] = np.log10((out_df["n_obs_24h"] + 1.0) / (exp_n + 1.0))
        # Reasenberg-Jones / ETAS 未來 7 天發生 >= M0 之基礎機率
        p_base = 1.0 - np.exp(-0.085 * (10.0 ** (0.65 * (out_df["m0"] - 4.5))) * (10.0 ** (-out_df["b_bg"] * 0.0)))
        # 校準至該區域基礎升級率
        scale_c = np.clip(out_df["upgraded"].mean() / max(p_base.mean(), 1e-4), 0.2, 5.0)
        out_df["p_etas_offset"] = np.clip(p_base * scale_c, 0.01, 0.85)
    return out_df

print("[3/4] 萃取獨立 M0 >= 4.5 序列並計算 24 小時因果特徵...")
seq_tw = extract_sequences(df_tw, "Taiwan_GDMS", mc_bg=3.0, m0_thresh=4.5)
print(f"  台灣符合條件序列數 (N_pos >= 12): {len(seq_tw)} 組 (實際升級後續更大地震: {seq_tw['upgraded'].sum()} 組)")

if len(df_ca) > 0:
    seq_ca = extract_sequences(df_ca, "SoCal_USGS", mc_bg=2.5, m0_thresh=4.5)
    print(f"  南加州符合條件序列數 (N_pos >= 12): {len(seq_ca)} 組 (實際升級後續更大地震: {seq_ca['upgraded'].sum()} 組)")
    df_all = pd.concat([seq_tw, seq_ca], ignore_index=True)
else:
    df_all = seq_tw.copy()

df_all.to_csv(OUT_DIR / "sequences_dataset.csv", index=False)

# 4. 階層偏移邏輯斯迴歸與 5 折分層交叉驗證
print("[4/4] 執行區域校準 ETAS 偏移對照與 5 折交叉驗證...")
y = df_all["upgraded"].to_numpy(int)
offset = np.log(df_all["p_etas_offset"].to_numpy(float) / (1.0 - df_all["p_etas_offset"].to_numpy(float)))

def fit_predict_offset_logit(X_tr, off_tr, y_tr, X_te, off_te, l2=1.0):
    n_f = X_tr.shape[1]
    def loss(w):
        z = off_tr + w[0] + X_tr @ w[1:]
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))
        nll = -np.sum(y_tr * np.log(p + 1e-12) + (1 - y_tr) * np.log(1 - p + 1e-12))
        return nll + 0.5 * l2 * np.sum(w[1:] ** 2)
    res = minimize(loss, np.zeros(n_f + 1), method="BFGS")
    z_te = off_te + res.x[0] + X_te @ res.x[1:]
    return 1.0 / (1.0 + np.exp(-np.clip(z_te, -20, 20))), res.x

# 標準化特徵
feat_cols = ["delta_b_pos", "diff_slope", "log_prod_excess"]
X_raw = df_all[feat_cols].to_numpy(float)
X_std = (X_raw - X_raw.mean(axis=0)) / np.maximum(X_raw.std(axis=0), 1e-6)
X_aki = ((df_all[["delta_b_aki"]].to_numpy(float) - df_all["delta_b_aki"].mean()) / max(df_all["delta_b_aki"].std(), 1e-6))

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
p_etas_cv = df_all["p_etas_offset"].to_numpy(float)
p_aki_cv = np.zeros(len(df_all))
p_t2_cv = np.zeros(len(df_all))

for tr_i, te_i in skf.split(X_std, y):
    p_aki_cv[te_i], _ = fit_predict_offset_logit(X_aki[tr_i], offset[tr_i], y[tr_i], X_aki[te_i], offset[te_i], l2=2.0)
    p_t2_cv[te_i], _ = fit_predict_offset_logit(X_std[tr_i], offset[tr_i], y[tr_i], X_std[te_i], offset[te_i], l2=2.0)

_, w_full = fit_predict_offset_logit(X_std, offset, y, X_std, offset, l2=2.0)

def calc_scores(p_pred, y_true, p_ref):
    ll = float(np.sum(y_true * np.log(p_pred + 1e-12) + (1 - y_true) * np.log(1 - p_pred + 1e-12)))
    ll_ref = float(np.sum(y_true * np.log(p_ref + 1e-12) + (1 - y_true) * np.log(1 - p_ref + 1e-12)))
    bs = brier_score_loss(y_true, p_pred)
    bs_ref = brier_score_loss(y_true, p_ref)
    bss = 1.0 - (bs / bs_ref)
    auc = roc_auc_score(y_true, p_pred)
    return ll - ll_ref, bss, auc

dll_aki, bss_aki, auc_aki = calc_scores(p_aki_cv, y, p_etas_cv)
dll_t2, bss_t2, auc_t2 = calc_scores(p_t2_cv, y, p_etas_cv)
_, _, auc_etas = calc_scores(p_etas_cv, y, p_etas_cv)

# 檢驗升級組與未升級組的 Δb+ 統計差異
up_b = df_all.loc[df_all["upgraded"] == 1, "delta_b_pos"]
no_b = df_all.loc[df_all["upgraded"] == 0, "delta_b_pos"]
t_stat, p_val_b = stats.ttest_ind(up_b, no_b, equal_var=False)

lines = [
    "# 主軸二 (Track 2) 跨區條件式前震升級判別報告",
    "",
    f"- **資料覆蓋**：台灣 GDMS (1991–2026) + 美國南加州 USGS (2000–2026)，共 **{len(df_all)} 組**獨立 $M_0 \\ge 4.5$ 序列（實際 7 天內升級後續更大主震：{int(y.sum())} 組，升級率 {y.mean()*100:.1f}%）",
    f"- **特徵統計檢定**：升級前震組平均 $\\Delta b^+ = {up_b.mean():+.3f}$，一般餘震組平均 $\\Delta b^+ = {no_b.mean():+.3f}$（Welch $p = {p_val_b:.4f}$）",
    f"- **標準化迴歸權重**：$\\Delta b^+$ 權重 `{w_full[1]:+.3f}`、擴散遷移率權重 `{w_full[2]:+.3f}`、產率超額比權重 `{w_full[3]:+.3f}`",
    "",
    "## 5 折交叉驗證對決表（以區域校準 ETAS 為基準偏移項）",
    "",
    "| 模型版本 | ROC-AUC | Brier Skill Score (BSS) | 對數概似增益 $\\Delta\\mathrm{LL}$ (vs ETAS) | 科學判讀 |",
    "|---|---:|---:|---:|---|",
    f"| 基準模型：區域校準 ETAS Offset | {auc_etas:.3f} | 0.0000 | +0.00 | 僅依主震規模估算基礎餘震升級機率 |",
    f"| 對照組：傳統 Aki-Utsu $\\Delta b$ | {auc_aki:.3f} | {bss_aki:+.4f} | {dll_aki:+.2f} | 易受主震後早期餘震漏記 (STAI) 干擾 |",
    f"| **主軸二模型：$\\Delta b^+$ + 擴散率 + 產率比** | **{auc_t2:.3f}** | **{bss_t2:+.4f}** | **{dll_t2:+.2f}** | {'具備超越純 ETAS 之正資訊增益' if dll_t2 > 2.0 else '扣除 STAI 與 ETAS 基準後增益有限（支持嚴謹零假說結論）'} |",
]

rep = "\n".join(lines)
(OUT_DIR / "track2_report.md").write_text(rep, encoding="utf-8")
print("\n" + "=" * 80)
print(rep)
print("=" * 80)
