"""APP 的計算核心：讀快照、任意規模 m／任意時間 T／任意區域的機率。不依賴 Streamlit，方便測試。

計算鏈（和 pipeline/src/eqforecast/hazard.py 相同，只是改成在 APP 端即時換算）：

    N_ref(格, T)  快照裡有 10 個時間長度（1 小時～30 天）的期望地震數（M≥m_ref，已校準）；
                  中間的 T 用 log T – log N 線性內插（N 隨 T 單調遞增，內插不會破壞單調性）。
    N(格, T, ≥m) = N_ref × 10^(−b (m − m_ref))           古騰堡–芮克特規模分布
    N(區域)      = Σ 格 N(格) × 該格落在區域內的面積比例     區域可以是「點＋半徑」或「線＋寬度」
    P(區域)      = 1 − exp(−N(區域))                       卜瓦松：至少發生一次

「平常時期」對照：快照的 n_bg 欄只有長期背景項、沒有近期活動加成，再換算成「只有背景」模型
自己擬合的水準（見 background_rescale），代表「這個地方平常的機率」。APP 會把兩者並排，讓使用者看出「現在比平常高幾倍」，而不是只看到一個沒有參考點的數字。

限制：
- 區域只算網格範圍（21–26°N、119–123°E）內的部分；超出的部分不計，APP 會提示比例。
- m < m_ref 是往下外推（目錄在小規模不完整）；m 很大時樣本極少，也是外推。
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

KM_PER_DEG = 111.195
SUBSAMPLE = 10  # 每格切成 10×10 個點估算面積比例
PRECURSOR_PRIOR_FILE = "precursor_prior.json"

HORIZON_CHOICES = [  # (天, 標籤)：APP 滑桿的刻度；中間值也能算，只是滑桿上不列
    (1 / 24, "1 小時"), (2 / 24, "2 小時"), (3 / 24, "3 小時"), (6 / 24, "6 小時"), (12 / 24, "12 小時"),
    (1, "1 天"), (2, "2 天"), (3, "3 天"), (5, "5 天"), (7, "7 天"), (10, "10 天"), (14, "14 天"),
    (21, "21 天"), (30, "30 天"),
]


def horizon_label(days):
    for d, label in HORIZON_CHOICES:
        if abs(d - days) < 1e-9:
            return label
    return f"{days * 24:g} 小時" if days < 1 else f"{days:g} 天"


@dataclass
class Snapshot:
    params: dict
    cells: pd.DataFrame        # lat_bin, lon_bin（格的西南角）
    horizons: np.ndarray       # (H,) 天，遞增
    n_ref: np.ndarray          # (格, H) 完整模型
    n_bg: np.ndarray           # (格, H) 只有長期背景
    backtest: pd.DataFrame
    events: pd.DataFrame
    precursor_multiplier: np.ndarray | None = None  # 每格一個乘數；未啟用時全為 1
    precursor_status: dict = field(default_factory=lambda: {"status": "disabled", "reason": "未載入前兆先驗"})

    @property
    def deg(self):
        return float(self.params["grid"]["deg"])

    @property
    def m_ref(self):
        return float(self.params["params"]["m_ref"])

    @property
    def b(self):
        return float(self.params["params"]["b"])

    @property
    def kappa(self):
        """機率換算的群聚係數（params.json 的 probability.kappa；缺則明確報錯）"""
        prob = self.params.get("probability") or {}
        kappa = prob.get("kappa")
        if kappa is None:
            raise ValueError("params 缺少 probability.kappa（機率換算校準值）；2026-12-17 裁決後不得靜默預設 1.0")
        return float(kappa)

    @property
    def issue_time(self):
        return pd.Timestamp(self.params["issue_time"])

    @property
    def centers(self):
        h = self.deg / 2
        return self.cells["lat_bin"].to_numpy() + h, self.cells["lon_bin"].to_numpy() + h


def background_rescale(params):
    """（只針對舊版快照）把匯出的 n_bg 換成「只有背景」模型自己的水準。

    新版快照（params 有 calibration_factors_bg）的 n_bg 已經是只有背景模型自己的數字，回傳 1。
    舊算法還是有偏差（用了完整模型的校準倍率，審查 M5），所以請用 scripts/refresh_bg_calibration.py 更新快照。


    匯出的 n_bg 是完整模型裡的背景項，倍率 mu 是和近期加成一起擬合的；近期加成分走了一部分
    地震，所以 mu 偏小（約 0.54），直接拿來當「平常」會讓每個地方看起來都比平常高約 2 倍。
    只有背景時單獨擬合的倍率是 fit_info.mu_bg_only（約 1.21），用它的比例換算回來。
    """
    if "calibration_factors_bg" in params:
        return 1.0      # 新版快照：n_bg 已經是「只有背景」模型自己的數字（審查 M5），不用再換算
    mu = params.get("params", {}).get("mu")
    mu_bg = params.get("fit_info", {}).get("mu_bg_only")
    if mu and mu_bg:
        return float(mu_bg) / float(mu)
    return 1.0


def to_taipei(ts):
    """快照裡的時間都是不帶時區的 UTC；畫面上顯示台灣時間。"""
    return pd.Timestamp(ts) + pd.Timedelta(hours=8)


def pick_data_dir(base_dir, live_dir):
    """有即時更新的輸出、且發布時間比正式快照新，就用即時版。"""
    base_dir, live_dir = Path(base_dir), Path(live_dir)
    try:
        live = json.loads((live_dir / "params.json").read_text(encoding="utf-8"))
        base = json.loads((base_dir / "params.json").read_text(encoding="utf-8"))
        if pd.Timestamp(live["issue_time"]) > pd.Timestamp(base["issue_time"]) \
                and (live_dir / "hazard_latest.csv").exists():
            return live_dir
    except (FileNotFoundError, KeyError, ValueError):
        pass
    return base_dir


def gap_ratio_at(params, T):
    """即時版的缺口評估（缺口版總數 ÷ 完整版），取最接近 T 的時間長度；沒有評估時回傳 None。"""
    ratios = (params.get("data_status") or {}).get("gap_ratio") or {}
    if not ratios:
        return None
    keys = np.array([float(k) for k in ratios])
    k = list(ratios)[int(np.argmin(np.abs(np.log(keys) - np.log(T))))]
    return float(ratios[k])


def load_snapshot(data_dir):
    d = Path(data_dir)
    params = json.loads((d / "params.json").read_text(encoding="utf-8"))
    latest = pd.read_csv(d / "hazard_latest.csv")
    horizons = np.array(sorted(float(h) for h in params["export_horizons_days"]))
    n_ref = np.column_stack([latest[f"n_ref_{h:.5f}d"].to_numpy(float) for h in horizons])
    n_bg = np.column_stack([latest[f"n_bg_{h:.5f}d"].to_numpy(float) for h in horizons])
    n_bg = n_bg * background_rescale(params)
    backtest = pd.read_csv(d / "backtest.csv")
    ev_path = d / "recent_events.csv"
    events = pd.read_csv(ev_path, parse_dates=["time"]) if ev_path.exists() else pd.DataFrame(
        columns=["time", "lat", "lon", "depth", "ml"])
    cells = latest[["lat_bin", "lon_bin"]].copy()
    prior_path = d / PRECURSOR_PRIOR_FILE
    # 即時地震快照放在 app/live；前兆先驗預設仍由 app/data 單獨供應。
    if d.name.lower() == "live" and not prior_path.exists():
        prior_path = d.parent / "data" / PRECURSOR_PRIOR_FILE
    multiplier, prior_status = load_precursor_prior(
        params.get("precursor_prior"), prior_path, cells, params.get("issue_time"))
    # 非 active 時直接保留原陣列，確保 v1.2 計算路徑完全不變。
    n_ref_adjusted = n_ref * multiplier[:, None] if prior_status["status"] == "active" \
        and np.any(multiplier != 1.0) else n_ref
    params["precursor_prior_status"] = prior_status
    return Snapshot(params, cells, horizons, n_ref_adjusted, n_bg, backtest, events,
                    multiplier, prior_status)


def _utc_naive(value):
    if value is None:
        raise ValueError("時間欄位不可為空")
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError("時間欄位無法解析")
    return ts.tz_convert("UTC").tz_localize(None) if ts.tzinfo is not None else ts


def load_precursor_prior(config, prior_path, cells, reference_time):
    """載入獨立前兆先驗，回傳每格乘數與 disabled/missing/invalid/stale/active 狀態。

    precursor_prior.json 格式：
      {"version": 1, "generated_at": "...", "data_end": "...",
       "cells": [{"lat_bin": 21.0, "lon_bin": 119.0,
                  "signals": {"signal_name": 1.0}}]}
    signals 必須已依事先登錄方向轉成「越大越支持加成」的值；門檻與權重由 params 設定。
    缺格時只讓該格回到 1.0；整份檔案無法對上任何格則視為 invalid。
    """
    ones = np.ones(len(cells), dtype=float)

    def result(status, reason, **extra):
        return ones.copy(), {"status": status, "reason": reason, **extra}

    if config is None:
        return result("disabled", "參數未設定，沿用 v1.2")
    if not isinstance(config, dict):
        return result("invalid", "precursor_prior 參數不是物件")
    enabled = config.get("enabled", False)
    if enabled is False:
        return result("disabled", "前兆先驗開關關閉，沿用 v1.2")
    if enabled is not True:
        return result("invalid", "enabled 必須是布林值")

    path = Path(prior_path)
    if not path.is_file():
        return result("missing", f"找不到 {PRECURSOR_PRIOR_FILE}，沿用 v1.2")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        version = payload.get("version") if isinstance(payload, dict) else None
        if isinstance(version, bool) or version != 1:
            raise ValueError("version 必須為 1")
        generated_at = _utc_naive(payload["generated_at"])
        data_end = _utc_naive(payload["data_end"])
        reference = _utc_naive(reference_time)
        if data_end > reference or generated_at > reference:
            raise ValueError("資料時間晚於預報時間")
        max_age = float(config.get("max_age_days", 14))
        max_boost = float(config.get("max_boost", 1.0))
        weights = config.get("weights", {})
        thresholds = config.get("thresholds", {})
        if isinstance(config.get("max_age_days", 14), bool) or not np.isfinite(max_age) or max_age < 0:
            raise ValueError("max_age_days 必須是非負有限數")
        if isinstance(config.get("max_boost", 1.0), bool) or not np.isfinite(max_boost) or max_boost < 1.0:
            raise ValueError("max_boost 必須是大於或等於 1 的有限數")
        if not isinstance(weights, dict) or not weights:
            raise ValueError("啟用時 weights 必須至少有一個欄位")
        if not isinstance(thresholds, dict):
            raise ValueError("thresholds 必須是物件")
        weights = {str(k): float(v) for k, v in weights.items()}
        thresholds = {str(k): float(v) for k, v in thresholds.items()}
        if any(not np.isfinite(v) for v in [*weights.values(), *thresholds.values()]):
            raise ValueError("weight/threshold 必須是有限數")
        age_days = (reference - data_end).total_seconds() / 86400.0
        if age_days > max_age:
            return result("stale", "前兆資料超過允許天數，沿用 v1.2",
                          data_end=str(data_end), age_days=round(age_days, 3), max_age_days=max_age)

        rows = payload["cells"]
        if not isinstance(rows, list) or not rows:
            raise ValueError("cells 必須是非空清單")
        row_map = {}
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("cells 每列必須是物件")
            key = (round(float(row["lat_bin"]), 6), round(float(row["lon_bin"]), 6))
            if not np.isfinite(key).all():
                raise ValueError("格點座標必須是有限數")
            if key in row_map:
                raise ValueError(f"格點重複：{key}")
            signals = row.get("signals")
            if not isinstance(signals, dict):
                raise ValueError(f"格點 {key} 缺少 signals 物件")
            row_map[key] = signals

        multipliers = ones.copy()
        matched = 0
        for i, cell in enumerate(cells.itertuples(index=False)):
            key = (round(float(cell.lat_bin), 6), round(float(cell.lon_bin), 6))
            signals = row_map.get(key)
            if signals is None or any(name not in signals for name in weights):
                continue
            linear = 0.0
            for name, weight in weights.items():
                if isinstance(signals[name], bool):
                    raise ValueError(f"格點 {key} 的 {name} 必須是數值")
                signal = float(signals[name])
                if not np.isfinite(signal):
                    raise ValueError(f"格點 {key} 的 {name} 不是有限數")
                excess = max(signal - thresholds.get(name, 0.0), 0.0)
                linear += weight * excess
            log_cap = np.log(max_boost)
            multipliers[i] = float(np.exp(np.clip(linear, 0.0, log_cap)))
            matched += 1
        if matched == 0:
            raise ValueError("前兆資料沒有任何格點能對上 APP 網格")
        return multipliers, {"status": "active", "reason": "前兆資料有效",
                             "data_end": str(data_end), "age_days": round(age_days, 3),
                             "matched_cells": matched, "fallback_cells": len(cells) - matched,
                             "multiplier_min": float(multipliers.min()),
                             "multiplier_max": float(multipliers.max())}
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        return result("invalid", f"前兆資料格式或內容無效：{exc}")


def interp_horizon(mat, horizons, T):
    """每一格在時間長度 T（天）的期望數；在 log–log 空間線性內插。T 必須在匯出範圍內。"""
    T = float(T)
    lo, hi = horizons[0], horizons[-1]
    if not (lo * (1 - 1e-9) <= T <= hi * (1 + 1e-9)):
        raise ValueError(f"時間長度 {T} 天超出快照範圍 {lo:.4f}–{hi:g} 天")
    T = min(max(T, lo), hi)
    k = int(np.searchsorted(horizons, T))
    if k < len(horizons) and abs(horizons[k] - T) < 1e-12:
        return mat[:, k].copy()
    k = min(max(k, 1), len(horizons) - 1)
    t0, t1 = horizons[k - 1], horizons[k]
    w = (np.log(T) - np.log(t0)) / (np.log(t1) - np.log(t0))
    y0 = np.log(np.maximum(mat[:, k - 1], 1e-300))
    y1 = np.log(np.maximum(mat[:, k], 1e-300))
    return np.exp(y0 + w * (y1 - y0))


def scale_magnitude(n_ref, m, m_ref, b):
    return np.asarray(n_ref) * 10.0 ** (-b * (m - m_ref))


def magnitude_layer(snap):
    """快照的經驗規模校準層（裁決二）；舊快照沒有這欄時回傳 None（沿用 GR）。"""
    layer = (snap.params or {}).get("magnitude_layer")
    if not isinstance(layer, dict) or not layer.get("bin_edges") or not layer.get("bin_probs"):
        return None
    return layer


def empirical_survival(m, layer, m_ref, b):
    """經驗規模分佈存活機率 S(m)=sum(probs[edges[:-1] >= m])；m<m_ref 用 GR 外推。

    與 pipeline/src/eqforecast/hazard.py 的 empirical_survival 相同定義。
    """
    edges = np.asarray(layer["bin_edges"], float)
    probs = np.asarray(layer["bin_probs"], float)
    m_arr = np.asarray(m, float)
    scalar = m_arr.ndim == 0
    flat = np.atleast_1d(m_arr).ravel()
    out = np.empty(flat.shape, float)
    nan = np.isnan(flat)
    out[nan] = np.nan
    low = (~nan) & (flat < float(m_ref) - 1e-12)
    if low.any():
        out[low] = 10.0 ** (-float(b) * (flat[low] - float(m_ref)))
    hi = (~nan) & (~low)
    if hi.any():
        sel = edges[:-1][None, :] >= flat[hi][:, None] - 1e-12
        out[hi] = sel.astype(float) @ probs
    if scalar:
        return float(out[0])
    return out.reshape(m_arr.shape)


def probability(n, kappa=1.0):
    """期望數 → 至少發生一次的機率。kappa＞1：地震成群發生（複合卜瓦松，每群平均 kappa 個），
    P = 1 − exp(−n / kappa)；kappa = 1 就是一般的卜瓦松。kappa 由 app/probability_calibration.py
    用訓練期真的發生的地震估（docs/reports/probability_calibration.md）。"""
    return -np.expm1(-np.asarray(n, float) / float(kappa))


def expected(snap, m, T, which="full"):
    mat = snap.n_ref if which == "full" else snap.n_bg
    n_ref = interp_horizon(mat, snap.horizons, T)
    layer = magnitude_layer(snap)
    if layer is not None:
        return n_ref * empirical_survival(m, layer, snap.m_ref, snap.b)
    return scale_magnitude(n_ref, m, snap.m_ref, snap.b)


# ---------- 區域 ----------

def _subpoints(snap):
    """每格 SUBSAMPLE×SUBSAMPLE 個子點的經緯度，形狀 (格, S²)。快取在 snap 上。"""
    cache = getattr(snap, "_subpts", None)
    if cache is not None:
        return cache
    off = (np.arange(SUBSAMPLE) + 0.5) / SUBSAMPLE * snap.deg
    oy, ox = np.meshgrid(off, off, indexing="ij")
    lat = snap.cells["lat_bin"].to_numpy()[:, None] + oy.ravel()[None, :]
    lon = snap.cells["lon_bin"].to_numpy()[:, None] + ox.ravel()[None, :]
    snap._subpts = (lat, lon)
    return snap._subpts


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dlat, dlon = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dlat / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def point_weights(snap, lat, lon, radius_km):
    """點震源：以 (lat, lon) 為圓心、半徑 radius_km 的圓，每格落在圓內的面積比例。"""
    plat, plon = _subpoints(snap)
    inside = haversine_km(lat, lon, plat, plon) <= radius_km
    return inside.mean(axis=1)


def _dist_to_polyline_km(plat, plon, line):
    """點到折線的最短距離（km）。區域不大（台灣附近），用以折線中點為準的等距投影近似。"""
    line = np.asarray(line, float)
    lat0 = np.radians(line[:, 0].mean())
    kx = KM_PER_DEG * np.cos(lat0)
    px, py = plon * kx, plat * KM_PER_DEG
    best = np.full(plat.shape, np.inf)
    for (a_lat, a_lon), (b_lat, b_lon) in zip(line[:-1], line[1:]):
        ax_, ay_ = a_lon * kx, a_lat * KM_PER_DEG
        bx_, by_ = b_lon * kx, b_lat * KM_PER_DEG
        dx, dy = bx_ - ax_, by_ - ay_
        L2 = dx * dx + dy * dy
        t = np.zeros_like(px) if L2 == 0 else np.clip(((px - ax_) * dx + (py - ay_) * dy) / L2, 0, 1)
        best = np.minimum(best, np.hypot(px - (ax_ + t * dx), py - (ay_ + t * dy)))
    return best


def line_weights(snap, line, half_width_km):
    """線震源：折線 line=[(lat, lon), ...] 左右各 half_width_km 的帶狀區域，每格的面積比例。"""
    if len(line) < 2:
        raise ValueError("線震源至少要兩個點")
    plat, plon = _subpoints(snap)
    return (_dist_to_polyline_km(plat, plon, line) <= half_width_km).mean(axis=1)


def all_weights(snap):
    return np.ones(len(snap.cells))


def region_area_km2(snap, weights):
    lat_c, _ = snap.centers
    cell_area = (snap.deg * KM_PER_DEG) ** 2 * np.cos(np.radians(lat_c))
    return float((weights * cell_area).sum())


def circle_area_km2(radius_km):
    return float(np.pi * radius_km ** 2)


def line_area_km2(line, half_width_km):
    line = np.asarray(line, float)
    length = float(sum(haversine_km(a[0], a[1], b[0], b[1]) for a, b in zip(line[:-1], line[1:])))
    return 2 * half_width_km * length + np.pi * half_width_km ** 2


# ---------- 區域機率與曲線 ----------

def region_expected(snap, weights, m, T, which="full"):
    return float((weights * expected(snap, m, T, which)).sum())


def region_probability(snap, weights, m, T, which="full"):
    return float(probability(region_expected(snap, weights, m, T, which), snap.kappa))


def curve_vs_magnitude(snap, weights, T, mags):
    """固定地點與時間，機率隨規模門檻變化。回傳 DataFrame(m, p_full, p_bg)。"""
    n_full = (weights * interp_horizon(snap.n_ref, snap.horizons, T)).sum()
    n_bg = (weights * interp_horizon(snap.n_bg, snap.horizons, T)).sum()
    mags = np.asarray(mags, float)
    layer = magnitude_layer(snap)
    if layer is not None:
        s = empirical_survival(mags, layer, snap.m_ref, snap.b)
        n_full_m, n_bg_m = np.asarray(n_full) * s, np.asarray(n_bg) * s
    else:
        n_full_m = scale_magnitude(n_full, mags, snap.m_ref, snap.b)
        n_bg_m = scale_magnitude(n_bg, mags, snap.m_ref, snap.b)
    return pd.DataFrame({"m": mags,
                         "p_full": probability(n_full_m, snap.kappa),
                         "p_bg": probability(n_bg_m, snap.kappa)})


def curve_vs_horizon(snap, weights, m, horizons_days):
    """固定地點與規模，機率隨時間長度變化。"""
    rows = [(T, region_probability(snap, weights, m, T, "full"), region_probability(snap, weights, m, T, "bg"))
            for T in horizons_days]
    return pd.DataFrame(rows, columns=["T", "p_full", "p_bg"])


def magnitude_at_probability(snap, weights, T, p_target, which="full"):
    """反查：在這個地點、這段時間內，機率達 p_target 的最大規模門檻。

    有經驗規模層時用階梯存活函數的邊界反查（與 expected 同一定義）；舊快照用 GR 解析反解。
    """
    mat = snap.n_ref if which == "full" else snap.n_bg
    n_ref = float((weights * interp_horizon(mat, snap.horizons, T)).sum())
    n_target = -np.log1p(-p_target) * snap.kappa
    if n_ref <= 0:
        return float("nan")
    layer = magnitude_layer(snap)
    if layer is None:
        return snap.m_ref + np.log10(n_ref / n_target) / snap.b
    ratio = n_target / n_ref
    if not np.isfinite(ratio) or ratio <= 0:
        return float("nan")
    if ratio > 1.0:
        return snap.m_ref + np.log10(n_ref / n_target) / snap.b
    edges = np.asarray(layer["bin_edges"], float)
    probs = np.asarray(layer["bin_probs"], float)
    surv = np.cumsum(probs[::-1])[::-1]
    ok = np.where(surv >= ratio - 1e-15)[0]
    if len(ok) == 0:
        return float("nan")
    return float(edges[int(ok[-1])])


# ---------- 可信度提示 ----------

def reliability(snap, m, T):
    """回傳這組 (m, T) 的可信度提示：是否外推、回測中最接近那一列的「預測／實際」與地震數。"""
    notes = []
    if m < snap.m_ref:
        notes.append(f"規模門檻低於 M{snap.m_ref:g}：目錄在小規模不完整，這是用規模分布往下外推的。")
    if m >= 6.5:
        notes.append("M6.5 以上在回測期間樣本極少，數字是用規模分布外推的，只能當量級參考。")
    ratio_col = "n_ratio_empirical" if "n_ratio_empirical" in snap.backtest.columns else "n_ratio_full"
    bt = snap.backtest.dropna(subset=[ratio_col])
    row = None
    if len(bt):
        dm = (bt["m"] - m).abs()
        dT = (np.log(bt["horizon_days"]) - np.log(T)).abs()
        row = bt.loc[(dm + dT).idxmin()]
        if row["n_events"] < 20:
            notes.append(f"最接近的回測組（M≥{row['m']:g}、{horizon_label(row['horizon_days'])}）只有 "
                         f"{int(row['n_events'])} 個地震，校準數字不穩。")
        r = row[ratio_col]
        if r > 1.25:
            notes.append(f"回測中這附近的組合系統性高估（預測÷實際 ≈ {r:.2f}），實際機率可能比顯示的低。")
        elif r < 0.8:
            notes.append(f"回測中這附近的組合系統性低估（預測÷實際 ≈ {r:.2f}），實際機率可能比顯示的高。")
    if magnitude_layer(snap) is not None and abs(float(T) - 7.0) < 0.25:
        notes.append("經驗規模校準層在 7 天窗回測 pred/obs 0.756–0.887 偏低，7 天窗不得作主發布（主發布為 30 天窗）。")
    return {"notes": notes, "backtest_row": None if row is None else row.to_dict()}


def format_probability(p):
    if not np.isfinite(p):
        return "—"
    if p >= 0.995:
        return "> 99%"
    if p >= 0.1:
        return f"{p * 100:.0f}%"
    if p >= 0.01:
        return f"{p * 100:.1f}%"
    if p >= 1e-4:
        return f"{p * 100:.2f}%"
    return "< 0.01%"


def format_odds(p):
    """把機率換成「約 N 次裡有 1 次」，比百分比直覺。"""
    if not np.isfinite(p) or p <= 0:
        return "—"
    if p >= 0.5:
        return "比一半還高"
    n = 1 / p
    if n < 10:
        return f"約 {n:.1f} 次裡有 1 次"
    if n < 1e4:
        return f"約 {n:,.0f} 次裡有 1 次"
    return f"約 {n / 1e4:,.0f} 萬次裡有 1 次"


def color_scale(p, p_min=1e-5, p_max=0.3):
    """機率 → RGBA（對數色階，淡黃 → 橘 → 深紅）。低於 p_min 透明。"""
    p = np.asarray(p, float)
    x = np.clip((np.log10(np.maximum(p, 1e-12)) - np.log10(p_min)) / (np.log10(p_max) - np.log10(p_min)), 0, 1)
    stops = np.array([[255, 245, 200], [253, 174, 97], [227, 74, 51], [140, 10, 30]], float)
    pos = x * (len(stops) - 1)
    i = np.minimum(pos.astype(int), len(stops) - 2)
    f = (pos - i)[:, None] if pos.ndim else pos - i
    rgb = stops[i] * (1 - f) + stops[i + 1] * f
    alpha = np.where(p < p_min, 0, 60 + 150 * x)
    return np.column_stack([rgb, alpha]).astype(int) if p.ndim else np.append(rgb, alpha).astype(int)
