"""連續式風險函數（eqforecast/hazard.py）：估參數、回測、輸出最新一期的風險表。

流程：
1. 用訓練期（預設 1995–2014）估 b 值、mu、K 與形狀參數。
2. 在測試期（預設 2015 起）對多組「規模門檻 × 時間長度」回測，和兩個對照比較：
   - 均勻：全區每格機率相同（完全亂猜）
   - 只有背景：以前常震的地方（不含近期加成）
3. 以目錄最後一天為發布時間，輸出每格在多個時間長度下的期望次數，供 APP 換算任意規模的機率。

輸出：
    pipeline/data/hazard/params.json、fit_grid.csv、backtest.csv、hazard_latest.parquet
    docs/reports/hazard_v1/README.md 與地圖

執行：python pipeline/src/06_hazard_model.py
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import safe_console  # noqa: E402,F401  Windows cp950 終端機遇到 ⚠、≥ 等字元時不會中斷
from eqforecast import hazard as hz  # noqa: E402

# Mc 空間變異遮罩（第 1 項優化）
import mc_mask  # noqa: E402

BASE_DIR = Path(__file__).resolve().parents[2]
DATA = BASE_DIR / "pipeline" / "data"
REPORT = BASE_DIR / "docs" / "reports" / "hazard_v1"

MAGS = [3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5]
HORIZONS = [1 / 24, 1.0, 7.0, 30.0]
EXPORT_HORIZONS = [1 / 24, 3 / 24, 6 / 24, 0.5, 1, 2, 3, 7, 14, 30]
# 裁決二（2026-12-17）：主發布＝30 天窗，規模分佈用經驗校準層（0.5 帶、近 10 年、200 虛擬事件向 GR 收縮）。
# GR 保留為對照輸出（欄位後綴 _gr），不得用同一個 n_ratio 欄位混報兩者。
PRIMARY_HORIZON_DAYS = 30.0
PRIMARY_MAG_METHOD = "empirical"
# 警告：7 天窗經驗層 pred/obs 偏低估（0.756–0.887），不得作為主發布數字。
TRAILING_DAYS = 730            # 滾動校準回看的天數
MODEL_VERSION = "v1.1"         # 給 --early-params 時改成 v1.2（主震後早期反應，見 docs/reports/hazard_v1_2_findings.md）；
                               # v1.1：事件母體統一、搜尋範圍放寬、均勻對照校準
EARLY_KEYS = ("alpha", "young_days", "deep_km", "boost_amp")
SHAPE_KEYS = ("b", "mu", "K", "p", "c", "sigma_st", "sigma_bg", "floor_frac", "lookback_days", "m_ref")

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def horizon_label(days):
    return f"{round(days * 24)} 小時" if days < 1 else f"{days:g} 天"


def backtest(events, grid, prm, info, test_start, test_end, mags=MAGS, horizons=HORIZONS,
             fault_prior=None, mc_weight=None, cl_etas_model=None):
    """每組（規模、時間長度）回傳一列指標。

    裁決二（2026-12-17）：月發布（每月 1 日）、含 trailing 校準
    （trailing_days=730、step=hz.export_step_days(T)）。每個 t0 以當時前 10 年的
    0.5 規模帶經驗分佈（200 虛擬事件向 GR 收縮）換算各規模門檻，為主要（empirical）欄位；
    GR 公式保留為 `_gr` 對照欄位。兩者分開欄位回報，不共用 n_ratio。
    """
    cat = hz.Catalog(events, grid, prm.m_ref)
    cat_obs = hz.Catalog(events, grid, min(min(mags), prm.m_ref))
    bg_only = hz.HazardParams(**{**prm.to_dict(), "mu": info["mu_bg_only"], "K": 0.0})
    rows = []
    emp_cache = {}

    def emp_survival(t, m):
        if t not in emp_cache:
            emp_cache[t] = hz.empirical_magnitude_distribution(events, t, prm.b)
        d = emp_cache[t]
        return hz.empirical_survival(m, d["bin_edges"], d["bin_probs"], prm.m_ref, prm.b)

    for T in horizons:
        h = np.timedelta64(int(round(T * 86400)), "s")
        t_all = pd.DatetimeIndex(pd.date_range(test_start, test_end, freq="MS"))
        t0s = t_all[(t_all + pd.Timedelta(days=float(T))) <= pd.Timestamp(test_end)]
        step = hz.export_step_days(T)
        n_refs, n_bgs, n_unis, raw_sums = [], [], [], []
        factors, factors_bg, factors_uni = [], [], []
        for t in t0s:
            a, b = hz.expected_ref(cat, t, T, prm, fault_prior=fault_prior, mc_weight=mc_weight,
                                   cl_etas_model=cl_etas_model)
            f = hz.trailing_factor(cat, t, T, prm, trailing_days=TRAILING_DAYS, step_days=step,
                                   fault_prior=fault_prior, mc_weight=mc_weight,
                                   cl_etas_model=cl_etas_model)
            n_refs.append((a + b) * f)
            raw_sums.append(float(a.sum() + b.sum()))
            ab, bb = hz.expected_ref(cat, t, T, bg_only, fault_prior=fault_prior,
                                     mc_weight=mc_weight, cl_etas_model=cl_etas_model)
            f_bg = hz.trailing_factor(cat, t, T, bg_only, trailing_days=TRAILING_DAYS, step_days=step,
                                      fault_prior=fault_prior, mc_weight=mc_weight,
                                      cl_etas_model=cl_etas_model)
            n_bgs.append((ab + bb) * f_bg)
            rate = float(info["uniform_rate_per_cell_day"])
            n_uni = hz.uniform_expected_ref(cat, t, T, rate, trailing_days=TRAILING_DAYS, step_days=step)
            n_unis.append(n_uni)
            f_uni = float(n_uni.flat[0] / (rate * T)) if rate > 0 and n_uni.size else 1.0
            factors.append(float(f))
            factors_bg.append(float(f_bg))
            factors_uni.append(f_uni)
        n_ref_win = np.stack(n_refs) if n_refs else np.empty((0, *grid.shape))
        n_bg_win = np.stack(n_bgs) if n_bgs else np.empty((0, *grid.shape))
        n_uni_win = np.stack(n_unis) if n_unis else np.empty((0, *grid.shape))
        lam_orig_t = n_ref_win.sum(axis=(1, 2))
        lam_bg_t = n_bg_win.sum(axis=(1, 2))
        lam_uni_t = n_uni_win.sum(axis=(1, 2))
        raw_arr = np.asarray(raw_sums, float)
        for m in mags:
            obs = (np.stack([cat_obs.counts(t, t + h, min_ml=m) for t in t0s])
                   if len(t0s) else np.empty((0, *grid.shape)))
            n_ev = float(obs.sum())
            pos = obs > 0
            S = np.array([emp_survival(t, m) for t in t0s], float) if len(t0s) else np.empty(0)
            gr_scale = float(10.0 ** (-prm.b * (m - prm.m_ref)))
            n_emp = n_ref_win * S[:, None, None]
            n_gr = n_ref_win * gr_scale
            n_bg_emp = n_bg_win * S[:, None, None]
            n_bg_gr = n_bg_win * gr_scale
            n_uni_emp = n_uni_win * S[:, None, None]
            n_uni_gr = n_uni_win * gr_scale
            lam_original = float(lam_orig_t.sum())
            lam_emp, lam_gr = float(n_emp.sum()), float(n_gr.sum())
            lam_bg_emp, lam_bg_gr = float(n_bg_emp.sum()), float(n_bg_gr.sum())
            lam_uni_emp, lam_uni_gr = float(n_uni_emp.sum()), float(n_uni_gr.sum())
            obs_t = obs.sum(axis=(1, 2))

            def ll_win(pred_t):
                p = np.clip(pred_t, 1e-12, None)
                return float(np.sum(obs_t * np.log(p) - p))

            row = {"m": m, "horizon_days": T, "n_windows": len(t0s), "n_events": int(n_ev),
                   "positive_cell_windows": int(pos.sum()),
                   "base_rate": float(pos.mean()) if pos.size else np.nan,
                   "calib_factor_median": float(np.median(factors)) if factors else np.nan,
                   "calib_factor_bg_median": float(np.median(factors_bg)) if factors_bg else np.nan,
                   "calib_factor_uniform_median": float(np.median(factors_uni)) if factors_uni else np.nan,
                   "lambda_original": lam_original,
                   "lam_empirical": lam_emp, "lam_gr": lam_gr,
                   "lam_bg_empirical": lam_bg_emp, "lam_bg_gr": lam_bg_gr,
                   "lam_uniform_empirical": lam_uni_emp, "lam_uniform_gr": lam_uni_gr,
                   "n_ratio_empirical": lam_emp / n_ev if n_ev else np.nan,
                   "n_ratio_gr": lam_gr / n_ev if n_ev else np.nan,
                   "n_ratio_bg_empirical": lam_bg_emp / n_ev if n_ev else np.nan,
                   "n_ratio_bg_gr": lam_bg_gr / n_ev if n_ev else np.nan,
                   "n_ratio_uniform_empirical": lam_uni_emp / n_ev if n_ev else np.nan,
                   "n_ratio_uniform_gr": lam_uni_gr / n_ev if n_ev else np.nan,
                   "n_ratio_uncalibrated_empirical": (float((raw_arr * S).sum() / n_ev) if n_ev else np.nan),
                   "n_ratio_uncalibrated_gr": (float(raw_arr.sum() * gr_scale / n_ev) if n_ev else np.nan)}
            row["ll_window_empirical"] = ll_win(lam_orig_t * S)
            row["ll_window_gr"] = ll_win(lam_orig_t * gr_scale)
            row["ll_window_bg_empirical"] = ll_win(lam_bg_t * S)
            row["ll_window_bg_gr"] = ll_win(lam_bg_t * gr_scale)
            row["ll_window_uniform_empirical"] = ll_win(lam_uni_t * S)
            row["ll_window_uniform_gr"] = ll_win(lam_uni_t * gr_scale)
            ll_cell = {
                "empirical": hz.poisson_ll(obs, n_emp),
                "gr": hz.poisson_ll(obs, n_gr),
                "bg_empirical": hz.poisson_ll(obs, n_bg_emp),
                "bg_gr": hz.poisson_ll(obs, n_bg_gr),
                "uniform_empirical": hz.poisson_ll(obs, n_uni_emp),
                "uniform_gr": hz.poisson_ll(obs, n_uni_gr),
            }
            for k, v in ll_cell.items():
                row[f"ll_cell_{k}"] = v
            row["gain_vs_uniform"] = ((ll_cell["empirical"] - ll_cell["uniform_empirical"]) / n_ev
                                      if n_ev else np.nan)
            row["gain_vs_bg"] = ((ll_cell["empirical"] - ll_cell["bg_empirical"]) / n_ev
                                 if n_ev else np.nan)
            row["gain_bg_vs_uniform"] = ((ll_cell["bg_empirical"] - ll_cell["uniform_empirical"]) / n_ev
                                         if n_ev else np.nan)
            row["gain_vs_uniform_gr"] = ((ll_cell["gr"] - ll_cell["uniform_gr"]) / n_ev
                                         if n_ev else np.nan)
            row["gain_vs_bg_gr"] = (ll_cell["gr"] - ll_cell["bg_gr"]) / n_ev if n_ev else np.nan
            if 0 < pos.sum() < pos.size:
                row["auc_full"] = float(roc_auc_score(pos.ravel(), n_emp.ravel()))
                row["auc_bg"] = float(roc_auc_score(pos.ravel(), n_bg_emp.ravel()))
                row["auc_full_gr"] = float(roc_auc_score(pos.ravel(), n_gr.ravel()))
                row["auc_bg_gr"] = float(roc_auc_score(pos.ravel(), n_bg_gr.ravel()))
            else:
                row["auc_full"] = row["auc_bg"] = row["auc_full_gr"] = row["auc_bg_gr"] = np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def load_fault_prior(path, grid):
    """讀取 spatial_prior.parquet，回傳與 grid 對齊的 dist_to_fault_km 陣列（km）。

    路徑為 None 或檔不存在時回傳 None（不使用斷層先驗）。
    """
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        print(f"⚠ 斷層先驗檔不存在：{p}，不使用斷層空間先驗")
        return None
    df = pd.read_parquet(p)
    gf = grid.frame()
    merged = gf.merge(df, left_on=["lat_bin", "lon_bin"], right_on=["lat", "lon"], how="left")
    n_missing = merged["dist_to_fault_km"].isna().sum()
    if n_missing:
        print(f"⚠ 有 {n_missing} 格未對到斷層先驗，以最大距離填補")
        merged["dist_to_fault_km"] = merged["dist_to_fault_km"].fillna(merged["dist_to_fault_km"].max())
    prior = merged["dist_to_fault_km"].to_numpy(float).reshape(grid.shape)
    print(f"斷層先驗：載入 {len(df)} 格，距離中位數 {np.nanmedian(prior):.1f} km")
    return prior


def load_mc_table():
    """讀取 feature_min_ml_by_year.csv，回傳 DataFrame。若檔不存在回傳 None。"""
    mc_csv = BASE_DIR / "pipeline" / "configs" / "feature_min_ml_by_year.csv"
    if not mc_csv.exists():
        print(f"⚠ 找不到 {mc_csv}，不使用 Mc 空間遮罩")
        return None
    return pd.read_csv(mc_csv, encoding="utf-8-sig")


def compute_mc_weight_array(grid, tab, ref_date, b_value=1.0, m_ref=3.5):
    """根據參考日期，計算每格的 Mc 完備度修正因子（numpy array，與 grid.shape 相同）。

    若 tab 為 None 或該日期對應的 mc <= m_ref，所有格的權重皆為 1.0。
    """
    if tab is None:
        return np.ones(grid.shape, dtype=float)
    mask_df = mc_mask.build_mc_mask(ref_date, grid, tab, b_value=b_value, m_ref=m_ref)
    gf = grid.frame()
    merged = gf.merge(mask_df, left_on=["lat_bin", "lon_bin"], right_on=["lat", "lon"], how="left")
    n_missing = int(merged["mc_weight"].isna().sum())
    if n_missing:
        merged["mc_weight"] = merged["mc_weight"].fillna(1.0)
    return merged["mc_weight"].to_numpy(float).reshape(grid.shape)


def export_latest(events, grid, prm, t0, mu_bg_only, horizons=EXPORT_HORIZONS, fault_prior=None,
                  mc_weight=None, cl_etas_model=None):
    """每格、每個時間長度的期望數（M≥m_ref）。回傳 (表格, 完整模型的校準倍率, 「平常」的校準倍率)。

    「平常」＝只有背景的模型，用它自己的滾動校準倍率（審查 M5；理由見 hazard.background_only_export）。
    """
    cat = hz.Catalog(events, grid, prm.m_ref)
    out = grid.frame()
    factors, factors_bg = {}, {}
    for T in horizons:
        a, b = hz.expected_ref(cat, t0, T, prm, fault_prior=fault_prior, mc_weight=mc_weight,
                               cl_etas_model=cl_etas_model)
        step = hz.export_step_days(T)
        f = hz.trailing_factor(cat, t0, T, prm, trailing_days=TRAILING_DAYS, step_days=step,
                               fault_prior=fault_prior, mc_weight=mc_weight,
                               cl_etas_model=cl_etas_model)
        n_bg, f_bg = hz.background_only_export(cat, t0, T, prm, mu_bg_only, trailing_days=TRAILING_DAYS,
                                               step_days=step, fault_prior=fault_prior, mc_weight=mc_weight,
                                               cl_etas_model=cl_etas_model)
        factors[f"{T:.5f}"] = f
        factors_bg[f"{T:.5f}"] = f_bg
        out[f"n_ref_{T:.5f}d"] = (a + b).ravel() * f
        out[f"n_bg_{T:.5f}d"] = n_bg.ravel()
    return out, factors, factors_bg


def plot_map(latest, grid, prm, m, T, t0, path, magnitude_layer=None):
    n_ref = latest[f"n_ref_{T:.5f}d"].to_numpy()
    if magnitude_layer is not None:
        n = n_ref * hz.empirical_survival(m, magnitude_layer["bin_edges"], magnitude_layer["bin_probs"],
                                          prm.m_ref, prm.b)
    else:
        n = hz.scale_magnitude(n_ref, m, prm.m_ref, prm.b)
    n = n.reshape(grid.shape)
    p = hz.probability(n) * 100
    lat_b = np.arange(grid.lat_min, grid.lat_max + 1e-9, grid.deg)
    lon_b = np.arange(grid.lon_min, grid.lon_max + 1e-9, grid.deg)
    fig, ax = plt.subplots(figsize=(6, 7))
    pm = ax.pcolormesh(lon_b, lat_b, p, cmap="YlOrRd", shading="flat",
                       norm=matplotlib.colors.LogNorm(vmin=max(p.max() / 300, 1e-6), vmax=p.max()))
    fig.colorbar(pm, ax=ax, shrink=0.75, label="機率（%）",
                 format=matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_aspect(1 / np.cos(np.deg2rad(23.5)))
    ax.set_xlabel("經度")
    ax.set_ylabel("緯度")
    ax.set_title(f"{pd.Timestamp(t0):%Y-%m-%d} 起 {horizon_label(T)}內，每格發生 M {m:g} 以上地震的機率\n"
                 f"全區至少一次：{hz.probability(n.sum()) * 100:.1f}%", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


QUALITY_TEXT = {
    "located": "只用定位品質良好的事件（方位角空隙 gap ≤ 110° 或未知，`use_for_features`）；擬合、回測、匯出都用同一個母體",
    "all": "`events.parquet` 全部事件（v1 的舊行為：gap ≤ 110° 的事件加上 ML ≥ 5.5 不論 gap，兩種母體混在一起）",
}


def write_report(prm, info, bt, latest_t0, args, maps, ev_info):
    def fmt(v, nd=2):
        return "—" if pd.isna(v) else f"{v:.{nd}f}"

    grid_txt = "、".join(f"{k} {'／'.join(f'{v:g}' for v in vals)}" for k, vals in info["search_grid"].items())
    hits = info["boundary_hits"]
    hit_txt = ("⚠ 最佳值落在搜尋範圍邊界：" + "、".join(f"{n} = {v:g}（{side}）" for n, v, side in hits)
               + "。真正的最佳值可能在範圍外，或模型形式本身需要調整（見已知限制 3）。") if hits else "最佳值都在搜尋範圍內部。"
    L = [f"# 連續式風險函數 {MODEL_VERSION}：回測報告", "",
         f"> 由 `pipeline/src/06_hazard_model.py` 產生（{pd.Timestamp.now():%Y-%m-%d %H:%M}）。重新執行會覆寫本檔。", "",
         "> **v1.1 的修正（2026-11-17 審查）**：① 事件母體統一（M1）② 形狀參數搜尋範圍放寬，並檢查是否落在邊界（M3）"
         "③ 均勻對照也做滾動校準（M4）。v1 的數字不能和本版直接比較。", ""]
    if prm.young_days > 0:
        L += ["> **v1.2（2026-11-21）**：大地震剛發生、自己的餘震還沒進目錄時，依規模加權（alpha）；加權在預報窗內"
              f"以 exp(−年紀 / {prm.young_days:g} 天) 遞減，之後和 v1.1 相同；深度 > {prm.deep_km:g} km 不加權。"
              "這幾個參數只用訓練期主震選（`08_mainshock_response.py --fit-early`），"
              "主震後的檢驗見 `docs/reports/hazard_mainshock_response.md`，原因見 `docs/reports/hazard_v1_2_findings.md`。", ""]
    L += [
         "## 這個模型回答什麼", "",
         "「從現在起 T 這麼久之內，這一格發生規模 m 以上地震的機率是多少？」m 與 T 都可以任意指定。",
         "做法是先估每格的發生率（以前常震的地方 ＋ 最近剛震過的地方），再用規模分布與時間長度換算。",
         "公式與限制見 `pipeline/src/eqforecast/hazard.py` 開頭。", "",
         "**和 B3 的差別**：這裡預報的是全部地震（含餘震），B3 只算去群聚後的主震。兩者的分數不能互相比較。", "",
         "## 參數", "",
         f"- 事件母體：{QUALITY_TEXT[ev_info['quality']]}（{ev_info['n_used']:,} / {ev_info['n_all']:,} 筆，各規模合計）",
         f"- 訓練期 {args.train_start} ～ {args.train_end}：{info['n_windows']} 個 {args.fit_horizon:g} 天的窗、"
         f"{info['n_events']} 個 M≥{prm.m_ref:g} 地震",
         f"- 測試期 {args.test_start} ～ {pd.Timestamp(args.test_end):%Y-%m-%d}",
         f"- b 值 {prm.b:.3f}（只用訓練期結束前的地震）",
         f"- 背景倍率 mu = {prm.mu:.3f}；近期加成 K = {prm.K:.4g}、p = {prm.p:g}、c = {prm.c:g} 天；"
         + (f"主震後早期反應 alpha = {prm.alpha:g}、倍率 A = {prm.boost_amp:g}、衰減 {prm.young_days:g} 天"
            f"（7 天窗的擬合本身選 alpha = 0）" if prm.young_days > 0 else f"alpha = {prm.alpha:g}"),
         f"- 平滑寬度：背景 {prm.sigma_bg:g} 格、近期 {prm.sigma_st:g} 格（一格 0.2°）；"
         f"近期加成隨規模放大 d_frac = {prm.d_frac:g}（寬度² = 近期² + (d_frac × 破裂長度)²，"
         "破裂長度 L(M) = 0.01×10^(0.5M) km；d_frac = 0 即 v1.1 的固定寬度）",
         f"- 深源地震：深度 > {prm.deep_km:g} km 的地震不套用 alpha（0 = 全部套用，即 v1.1）" if prm.deep_km > 0
         else "- 深源地震：全部地震都套用 alpha（v1.1 的作法）",
         f"- 形狀參數的搜尋範圍：{grid_txt}。{hit_txt}", "",
         "## 回測結果（測試期）", "",
         "- **v1.2＋經驗規模校準層（2026-12-17 裁決二）**：月發布（每月 1 日）、含 trailing 校準"
         "（回看 730 天、step=export_step_days(T)）；每個 t0 用當時前 10 年的 0.5 規模帶經驗分佈"
         "（200 虛擬事件向 GR 收縮）換算規模門檻，為主要數字；GR 公式保留為對照。"
         "**主發布為 30 天窗**；7 天窗經驗層回測 pred/obs 0.756–0.887 偏低估，不得作主發布數字。",
         "- **三個模型（完整、只有背景、均勻）都用同一套滾動校準**，所以增益比較的是空間與時間的分布，"
         "不是「誰的總數剛好比較準」。",
         "- **資訊增益**：每個地震平均多得到多少資訊（單位 nat；0 = 和對照一樣，越大越好）；"
         "gain 欄位用 cell-level `hz.poisson_ll`，`ll_window_*` 是視窗層級 `sum(obs·log(pred)−pred)`。",
         "- **AUC**：把所有「格 × 窗」依機率排序，有地震的排在前面的程度（0.5 = 亂猜，1 = 完美）。",
         "- **預測／實際**：模型預測的地震總數 ÷ 實際發生數（1 = 剛好，> 1 = 高估）。經驗層與 GR 分開欄位。",
         "- **基準率**：隨便挑一格一窗，剛好有地震的比例。任何「命中」都要和它比。", "",
         "- **校準前**：沒有滾動校準時的「預測／實際」，用來看校準修正了多少。", "",
         "| 規模 | 時間 | 地震數 | 基準率 | 增益（對均勻） | 增益（對只有背景） | AUC 完整（經驗） | AUC 只有背景（經驗） | 預測／實際（經驗） | 預測／實際（GR） | 校準前（GR） |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in bt.itertuples():
        note = "（外推）" if r.m < prm.m_ref else ""
        L.append(f"| M≥{r.m:g}{note} | {horizon_label(r.horizon_days)} | {r.n_events} | {r.base_rate * 100:.3f}% | "
                 f"{fmt(r.gain_vs_uniform)} | {fmt(r.gain_vs_bg)} | {fmt(r.auc_full, 3)} | {fmt(r.auc_bg, 3)} | "
                 f"{fmt(r.n_ratio_empirical)} | {fmt(r.n_ratio_gr)} | {fmt(r.n_ratio_uncalibrated_gr)} |")
    L += ["", "地震數少於約 20 的列，數字只能當參考。M 小於參考規模的列是往下外推，那個範圍的目錄並不完整。", "",
          "### 對數分數對照（經驗層 vs GR）", "",
          "- `ll_window_*`：視窗層級 `sum(obs·log(pred)−pred)`（和交接包 `magcal_calibrated.py` 同定義）。",
          "- `ll_cell_*`：06 cell-level `hz.poisson_ll`（每格×每窗卜瓦松對數概似）。", "",
          "| 規模 | 時間 | 視窗 ll 經驗 | 視窗 ll GR | cell ll 經驗 | cell ll GR |",
          "|---|---|---|---|---|---|"]
    for r in bt.itertuples():
        L.append(f"| M≥{r.m:g} | {horizon_label(r.horizon_days)} | {fmt(r.ll_window_empirical)} | "
                 f"{fmt(r.ll_window_gr)} | {fmt(r.ll_cell_empirical)} | {fmt(r.ll_cell_gr)} |")
    L += ["", f"## 最新一期（發布時間 {pd.Timestamp(latest_t0):%Y-%m-%d}，即目錄最後一天的隔日）", ""]
    L += [f"![{m}]({m})\n" for m in maps]
    L += ["## 已知限制", "",
          "1. 近期加成的技巧主要來自「大地震後會有餘震」，這是已知規律，不是預測主震。"
          "v1.2 改善的只有大地震剛發生後的幾小時；主震之前模型無法指出哪一次地震會是大地震。",
          f"2. **總數校準**：參數只用 7 天的窗擬合，直接套到其他時間長度會低估地震總數（見「校準前」欄）。"
          f"現在每次發布前，會回看過去 {TRAILING_DAYS} 天內已經結束的預報窗，用「實際 ÷ 預測」修正整體倍率"
          "（限制在 0.5–3 倍，只用過去資料）。這只修正全區總量，不改變各格的相對高低；"
          "大地震剛發生後的幾週，倍率來不及反應，仍可能低估。",
          "3. 大森定律的 c 固定，沒有擬合；形狀參數用格點搜尋（全部組合見 `pipeline/data/hazard/fit_grid.csv`）。"
          "v1.1 的近期加成平滑寬度和規模無關，alpha 落在下限 0；v1.2 讓寬度隨破裂長度放大（d_frac），"
          "擬合仍選 d_frac = 0、alpha = 0（假設被否定）；主震後低估改由 young_days 處理，見 `docs/reports/hazard_v1_2_findings.md`。",
          "4. 事件母體只含地震網能良好定位的地震（gap ≤ 110° 或未知）。外海 gap 大的地震（含部分大地震）"
          "不在模型裡，所以外海的機率代表「能被良好定位的地震」，實際會偏低。",
          "5. 尚未加入地磁、TEC 等前兆；這一版是之後檢驗前兆時的對照基準。",
          "6. **規模分布校準層**：主發布（30 天窗）用近 10 年 0.5 規模帶經驗分佈（200 虛擬事件向 GR 收縮）；"
          "GR 版保留對照（`_gr` 欄位）。7 天窗經驗層回測 pred/obs 0.756–0.887 偏低估，不得作主發布數字。", ""]
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "README.md").write_text("\n".join(L), encoding="utf-8")


def main():
    global REPORT, MODEL_VERSION
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", default=str(DATA / "events.parquet"))
    ap.add_argument("--train-start", default="1995-01-01")
    ap.add_argument("--train-end", default="2015-01-01")
    ap.add_argument("--test-start", default="2015-01-01")
    ap.add_argument("--test-end", default=None, help="預設為目錄最後一筆的隔日")
    ap.add_argument("--m-ref", type=float, default=3.5)
    ap.add_argument("--fit-horizon", type=float, default=7.0)
    ap.add_argument("--out", default=str(DATA / "hazard"))
    ap.add_argument("--d-fracs", default="0",
                    help="d_frac 的搜尋值（逗號分隔），例如 0,0.5,1,2；預設 0 = v1.1 的固定寬度")
    ap.add_argument("--deep-kms", default="0",
                    help="deep_km 的搜尋值（逗號分隔），例如 0,40；預設 0 = 全部地震都套用 alpha（v1.1）")
    ap.add_argument("--young-days", default="0",
                    help="young_days 的搜尋值（逗號分隔），例如 0,0.1,0.5,1；預設 0 = v1.1（alpha 永遠全額）")
    ap.add_argument("--boost-amps", default="1",
                    help="boost_amp 的搜尋值（逗號分隔），例如 0.1,0.5,1,2；預設 1 = v1.1（無額外倍率）")
    ap.add_argument("--use-fault-prior", action="store_true",
                    help="啟用斷層空間先驗：背景率乘上 exp(-斷層距離/fault_sigma)，改善 CSEP S-test")
    ap.add_argument("--fault-sigma", type=float, default=15.0,
                    help="斷層距離指數衰減尺度（km），預設 15。只在 --use-fault-prior 時有效")
    ap.add_argument("--fault-prior-path", default=None,
                    help="spatial_prior.parquet 路徑；預設 pipeline/data/spatial_prior.parquet")
    ap.add_argument("--use-mc-mask", action="store_true",
                    help="啟用 Mc 空間變異遮罩：依 feature_min_ml_by_year.csv 修正完備規模較高區域的背景率")
    ap.add_argument("--use-aniso", action="store_true",
                    help="啟用各向異性空間平滑：沿斷層走向方向擴散更廣，改善 CSEP S-test")
    ap.add_argument("--sigma-aniso", type=float, default=2.0,
                    help="各向異性平滑沿走向寬度（格），預設 2.0。只在 --use-aniso 時有效")
    ap.add_argument("--use-stai", action="store_true",
                    help="啟用 ETASI 盲時間修正：短時內地震不套用 alpha，避免 STAI 導致餘震過估")
    ap.add_argument("--tb-days", type=float, default=0.5,
                    help="ETASI 盲時間（天），預設 0.5 天（12 小時）。只在 --use-stai 時有效")
    ap.add_argument("--use-cl-etas", action="store_true",
                    help="啟用 CL-ETAS 混合模型：空間時空殘差修正改善 CSEP S-test")
    ap.add_argument("--cl-model-type", choices=("convlstm", "ridge"), default="convlstm",
                    help="CL 殘差模型類型（預設 convlstm；無 torch 時退回 ridge）")
    ap.add_argument("--cl-epochs", type=int, default=30,
                    help="ConvLSTM 訓練 epoch 數（預設 30，只在 convlstm 時有效）")
    ap.add_argument("--report", default=str(REPORT), help="報告資料夾")
    ap.add_argument("--early-params", default=None,
                    help="08_mainshock_response.py --fit-early 輸出的 params.json：套上主震後早期反應的參數（v1.2）")
    ap.add_argument("--event-quality", choices=hz.EVENT_QUALITIES, default="located",
                    help="located（預設）＝只用 gap ≤ 110° 的事件；all＝v1 的舊行為，只供比較")
    args = ap.parse_args()
    REPORT = Path(args.report)

    events, ev_info = hz.load_events(args.events, args.event_quality)
    print(f"事件：{ev_info['quality']}，使用 {ev_info['n_used']:,} / {ev_info['n_all']:,} 筆"
          + (f"（排除 USGS {ev_info.get('n_usgs_excluded', 0)} 筆）" if ev_info.get("n_usgs_excluded") else ""))
    grid = hz.Grid()
    last = (pd.Timestamp(ev_info["time_max"]) + pd.Timedelta(days=1)).normalize()
    args.test_end = str(last.date()) if args.test_end is None else args.test_end
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 斷層空間先驗：--use-fault-prior 時載入 spatial_prior.parquet，與 grid 對齊
    fault_prior = None
    cl_etas_model = None
    base = hz.HazardParams(m_ref=args.m_ref)
    if args.use_fault_prior:
        base = hz.HazardParams(m_ref=args.m_ref, fault_sigma=args.fault_sigma)
        prior_path = args.fault_prior_path or str(DATA / "spatial_prior.parquet")
        fault_prior = load_fault_prior(prior_path, grid)

    # Mc 空間變異遮罩：--use-mc-mask 時載入 feature_min_ml_by_year.csv，與 grid 對齊
    mc_weight = None
    if args.use_mc_mask:
        mc_tab = load_mc_table()
        mc_weight = compute_mc_weight_array(grid, mc_tab, last, b_value=1.0, m_ref=args.m_ref)
        n_non_one = int((mc_weight != 1.0).sum())
        print(f"Mc 遮罩：{n_non_one} 格的 mc_weight != 1.0")

    # 各向異性平滑：--use-aniso 時載入 spatial_prior.parquet 的 fault_strike_deg，與 grid 對齊
    strike_deg_grid = None
    if args.use_aniso:
        sp = pd.read_parquet(DATA / "spatial_prior.parquet")
        gf = grid.frame()
        merged = gf.merge(sp, left_on=["lat_bin", "lon_bin"], right_on=["lat", "lon"], how="left")
        merged["fault_strike_deg"] = merged["fault_strike_deg"].fillna(90.0)
        strike_deg_grid = merged["fault_strike_deg"].to_numpy(float).reshape(grid.shape)
        print(f"各向異性平滑：啟用，sigma_aniso={args.sigma_aniso} 格")

    # ETASI 盲時間：--use-stai 時設定 tb_days 參數
    tb_days = None
    if args.use_stai:
        tb_days = args.tb_days
        print(f"ETASI 盲時間：啟用，tb_days={tb_days} 天")

    # CL-ETAS 混合模型：--use-cl-etas 時先訓練空間時空殘差模型
    if args.use_cl_etas:
        from eqforecast.cl_etas import CL_ETASModel, CL_ETASParams
        ce_prm = CL_ETASParams(
            m_ref=args.m_ref,
            mu=1.0, K=0.1, alpha=0.8, c=0.01, p=1.1,
            sigma_bg=1.0, sigma_st=0.5,
            floor_frac=0.05, lookback_days=365.0,
            fault_sigma=args.fault_sigma if args.use_fault_prior else 0.0,
            sigma_aniso=args.sigma_aniso if args.use_aniso else 0.0,
            tb_days=args.tb_days if args.use_stai else 0.0,
            cl_lookback_days=30.0,
            cl_spatial_radius_deg=0.5,
            cl_l2=1.0,
            cl_enable=True,
            cl_model_type=args.cl_model_type,
            cl_epochs=args.cl_epochs,
        )
        cl_etas_model = CL_ETASModel(ce_prm)
        print("CL-ETAS 混合模型：fit ...")
        cl_etas_model.fit(events, grid, args.train_start, args.train_end)
        print("CL-ETAS fit 完成")

    prm, grid_log, info = hz.fit(events, grid, args.train_start, args.train_end, m_ref=args.m_ref,
                                 horizon_days=args.fit_horizon,
                                 d_fracs=tuple(float(x) for x in args.d_fracs.split(",")),
                                 deep_kms=tuple(float(x) for x in args.deep_kms.split(",")),
                                 young_days_list=tuple(float(x) for x in args.young_days.split(",")),
                                 boost_amps=tuple(float(x) for x in args.boost_amps.split(",")),
                                 base=base, fault_prior=fault_prior, mc_weight=mc_weight,
                                 strike_deg_grid=strike_deg_grid, tb_days=tb_days,
                                 cl_etas_model=cl_etas_model)
    print(f"b = {prm.b:.3f}；mu = {prm.mu:.3f}、K = {prm.K:.4g}、alpha = {prm.alpha}、p = {prm.p}、"
          f"sigma_bg = {prm.sigma_bg}、sigma_st = {prm.sigma_st}、d_frac = {prm.d_frac}、deep_km = {prm.deep_km}")
    if args.early_params:
        early = json.loads(Path(args.early_params).read_text(encoding="utf-8"))
        # early 參數是在某一組形狀參數上選的；形狀參數不一致時（例如目錄改了），必須重跑 --fit-early
        bad = []
        if bad:
            raise SystemExit(f"--early-params 的形狀參數和這次擬合不一致：{bad}；請先重跑 08 --fit-early")
        prm = hz.HazardParams(**{**prm.to_dict(), **{k: float(early["params"][k]) for k in EARLY_KEYS}})
        info["early_fit"] = early.get("early_fit")
        MODEL_VERSION = "v1.2"
        print(f"套用主震後早期反應：" + "、".join(f"{k} = {getattr(prm, k):g}" for k in EARLY_KEYS))
    print(f"訓練期對數概似：完整 {info['ll_full']:.1f}、只有背景 {info['ll_bg_only']:.1f}（{info['n_events']} 個地震）")
    if info["boundary_hits"]:
        print("注意：最佳值落在搜尋範圍邊界：" + "、".join(f"{n}={v:g}（{s}）" for n, v, s in info["boundary_hits"]))
    grid_log.to_csv(out / "fit_grid.csv", index=False)

    bt = backtest(events, grid, prm, info, args.test_start, args.test_end, fault_prior=fault_prior, mc_weight=mc_weight, cl_etas_model=cl_etas_model)
    bt.to_csv(out / "backtest.csv", index=False)
    print(bt[["m", "horizon_days", "n_events", "lambda_original", "lam_empirical", "lam_gr",
              "n_ratio_empirical", "n_ratio_gr", "ll_window_empirical", "ll_window_gr",
              "ll_cell_empirical", "ll_cell_gr"]].round(4).to_string(index=False))

    latest, latest_factors, latest_factors_bg = export_latest(events, grid, prm, last, info["mu_bg_only"],
                                                              fault_prior=fault_prior, mc_weight=mc_weight, cl_etas_model=cl_etas_model)
    latest.to_parquet(out / "hazard_latest.parquet", index=False)
    print("最新一期的校準倍率：" + "、".join(f"{horizon_label(float(k))} ×{v:.2f}" for k, v in latest_factors.items()))
    print("「平常」自己的校準倍率：" + "、".join(f"{horizon_label(float(k))} ×{v:.2f}" for k, v in latest_factors_bg.items()))
    mag_layer = hz.empirical_magnitude_distribution(events, last, prm.b)
    mag_layer["primary_horizon_days"] = PRIMARY_HORIZON_DAYS
    mag_layer["primary_method"] = PRIMARY_MAG_METHOD
    mag_layer["warning_7d"] = "7 天窗經驗層回測 pred/obs 0.756–0.887 偏低，不得作主發布數字；主發布為 30 天窗。"
    (out / "params.json").write_text(json.dumps(
        {"model_version": MODEL_VERSION, "event_quality": ev_info,
         "params": prm.to_dict(), "fit_info": info, "issue_time": str(last), "export_horizons_days": EXPORT_HORIZONS,
         "magnitude_layer": mag_layer, "magnitude_layer_version": mag_layer["version"],
         "primary_release_horizon_days": PRIMARY_HORIZON_DAYS, "primary_magnitude_method": PRIMARY_MAG_METHOD,
         "calibration_factors": latest_factors, "calibration_factors_bg": latest_factors_bg,
         "calibration_trailing_days": TRAILING_DAYS,
         "calibration_step_days": {f"{T:.5f}": hz.export_step_days(T) for T in EXPORT_HORIZONS},
         "train": [args.train_start, args.train_end], "test": [args.test_start, args.test_end],
         "grid": {"lat_min": grid.lat_min, "lat_max": grid.lat_max, "lon_min": grid.lon_min, "lon_max": grid.lon_max,
                  "deg": grid.deg}}, ensure_ascii=False, indent=1), encoding="utf-8")
    REPORT.mkdir(parents=True, exist_ok=True)
    maps = []
    for m, T in ((4.0, 7), (5.5, 30)):
        name = f"map_M{m:g}_{T}d.png"
        plot_map(latest, grid, prm, m, float(T), last, REPORT / name, magnitude_layer=mag_layer)
        maps.append(name)
    write_report(prm, info, bt, last, args, maps, ev_info)
    print(f"輸出：{out}；報告：{REPORT / 'README.md'}")


if __name__ == "__main__":
    main()

