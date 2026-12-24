"""手機端計算用的靜態模型檔 base_model.json：伺服器只給地震清單，機率在手機上算。

為什麼需要：原本每 15 分鐘由伺服器跑 live_update.py，把算好的每格期望數（feed.json）發布出去。
改用 Cloudflare 免費方案後，伺服器每次只有 10 ms CPU，不能重算模型；所以伺服器（Cloudflare Worker）
只抓 CWA 有感報告與 USGS 的地震清單，手機拿到清單後，用和 live_update.compute_hazard 相同的公式自己算
（APP 的 src/core/etas.ts）。這個檔案是手機需要的「不會變的部分」，隨網頁一起部署：

- 參數、兩組校準倍率（完整模型、只有背景）、機率換算的 kappa、網格。
- 正式目錄（catalog_base.csv）壓縮成兩部分，兩者合起來和整份目錄算出的結果相同：
  1. 每格的事件數（M≥m_ref、在網格內）：背景發生率只用「發布時間之前的總數」，不需要每一筆。
  2. 正式目錄最後 WINDOW_DAYS 天的事件：近期活動加成只看發布前 lookback（365）天，
     而手機的發布時間一定在正式目錄結束之後。
- 缺口評估對照表：live_update.assess_gap 只和「空窗天數」有關（正式目錄與參數固定），
  手機上每次重算要好幾百次網格計算，所以先在這裡算好每天一個值，手機查表、線性內插。
  內插和逐次重算的差距由 pipeline/tests/test_export_base_model.py 檢查（不到 1 個百分點）。
- 近期地震（正式目錄最後 30 天）與回測表：直接照 feed.json 的格式（export_feed.build_feed）。

重新訓練模型或更新快照（scripts/export_app_snapshot.py）之後要重跑，再重新產生對照資料（export_etas_parity.py）。

用法：
    python app/export_base_model.py --out ../earthquake-risk-app/public/model/base_model.json
    python app/export_base_model.py --gap-max-days 30 --out base_model.json     # 測試用：對照表只算 30 天
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(APP_DIR.parent / "pipeline" / "src"))
import safe_console  # noqa: E402,F401
import export_feed as ef  # noqa: E402
import live_update as lu  # noqa: E402
from eqforecast import hazard as hz  # noqa: E402

VERSION = 1
WINDOW_DAYS = 366          # 近期加成需要的事件：lookback 365 天＋1 天餘裕
RECENT_KEEP_DAYS = ef.RECENT_DAYS + 1   # 近期地震列表：發布前 30 天＋1 天餘裕
GAP_MAX_DAYS = 365         # 對照表涵蓋的空窗天數；超過時手機顯示「無法評估」（正式目錄該更新了）
GAP_STEP_DAYS = 1.0
DEFAULT_OUT = APP_DIR.parent.parent / "earthquake-risk-app" / "public" / "model" / "base_model.json"


def _us(ts):
    """不帶時區的 UTC 時間 → 1970 起算的微秒（整數，JSON 與 JS 的 number 都能精確表示）。"""
    return int(pd.Timestamp(ts).value // 1000)


def _iso_ms(ts):
    return pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _num(x):
    """JSON 沒有 NaN：缺值寫成 null（手機端當成 NaN，和 Python 相同：深度缺值當淺層）。"""
    x = float(x)
    return None if not math.isfinite(x) else x


def horizon_key(T):
    """export_feed 的 undercount 鍵（例：0.04167、0.125、1）。"""
    return f"{float(f'{float(T):.5f}'):g}"


# ---------------- 缺口評估對照表 ----------------

_WORKER = {}


def _init_worker(base_dir):
    _WORKER["params"] = lu.load_params(base_dir)
    _WORKER["base"] = lu.read_base_catalog(base_dir)


def _gap_row(gap_days):
    params, base = _WORKER["params"], _WORKER["base"]
    if gap_days <= 0:
        return [1.0] * len(params["export_horizons_days"])
    r = lu.assess_gap(base, params, gap_days)
    return [r[f"{T:.5f}"] for T in params["export_horizons_days"]]


def gap_table(base_dir, max_days=GAP_MAX_DAYS, step_days=GAP_STEP_DAYS, workers=None, log=print):
    """每 step_days 天一列：assess_gap 的「缺口版總數 ÷ 完整版」（10 個時間長度），第 0 列是 1。

    數值取 6 位有效數字：手機最後顯示的低估比例只到 4 位小數（和 export_feed 相同）。
    """
    gaps = [k * step_days for k in range(int(round(max_days / step_days)) + 1)]
    t = time.time()
    # 每個行程都要載入 pandas／scipy（約 150 MB）；記憶體 8 GB 的筆電開十幾個會被系統砍掉，所以預設最多 4 個
    workers = workers or max(1, min(len(gaps), (os.cpu_count() or 2) - 1, 4))
    if workers == 1:
        _init_worker(base_dir)
        rows = [_gap_row(g) for g in gaps]
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(base_dir),)) as ex:
            rows = list(ex.map(_gap_row, gaps, chunksize=4))
    log(f"缺口對照表：{len(gaps)} 列（0–{max_days:g} 天，每 {step_days:g} 天），{workers} 個行程，{time.time() - t:.0f} 秒")
    return [[float(f"{v:.6g}") for v in row] for row in rows]


def gap_ratio_from_table(gap, gap_days):
    """查表（線性內插）。手機端 src/data/model.ts 的 gapRatioAt 用同一個算式。

    空窗 ≤ 0 時回傳 None（和 assess_gap 回傳空 dict 相同）；超出表的範圍也回傳 None（無法評估）。
    """
    rows, step = gap["ratio"], float(gap["step_days"])
    if not gap_days > 0:
        return None
    x = gap_days / step
    k = math.floor(x)
    if k >= len(rows) - 1:
        return list(rows[-1]) if x == len(rows) - 1 else None
    w = x - k
    return [a + (b - a) * w for a, b in zip(rows[k], rows[k + 1])]


def undercount_from_table(model, gap_days):
    """feed.json 的 undercount_by_horizon（可能低估的比例），和 export_feed.build_feed 相同的鍵與四捨五入。"""
    r = gap_ratio_from_table(model["gap"], gap_days)
    if r is None:
        return {}
    return {k: round(min(max(1.0 - v, 0.0), 1.0), 4) for k, v in zip(model["gap"]["keys"], r)}


# ---------------- 匯出 ----------------

def build_base_model(base_dir=lu.BASE_DIR, gap_max_days=GAP_MAX_DAYS, gap_step_days=GAP_STEP_DAYS, workers=None,
                     log=print):
    base_dir = Path(base_dir)
    params = lu.load_params(base_dir)
    if "calibration_factors_bg" not in params:
        raise ValueError("快照沒有 calibration_factors_bg（舊版快照）：請先用 scripts/refresh_bg_calibration.py 更新")
    prm, grid = lu.hazard_params(params), lu.grid_of(params)
    horizons = [float(T) for T in params["export_horizons_days"]]
    if any(b <= a for a, b in zip(horizons, horizons[1:])):
        raise ValueError("export_horizons_days 必須遞增")
    catalog_end = pd.Timestamp(params["catalog_end"])
    base = lu.read_base_catalog(base_dir)

    # 正式目錄：和 hz.Catalog 相同的篩選（規模有限且 ≥ m_ref、在網格內），依時間排序
    cat = hz.Catalog(base, grid, prm.m_ref)
    n_cells = grid.shape[0] * grid.shape[1]
    counts = np.bincount(cat.flat, minlength=n_cells)
    if len(cat) == 0 or cat.time.max() > np.datetime64(catalog_end, "us"):
        raise ValueError("基礎目錄是空的，或有事件晚於 catalog_end")
    # 事件的原始經緯度與深度：Catalog 只留格子編號，這裡用同樣的篩選從 base 取出，並核對總數與每格數
    ev = base[np.isfinite(base["ml"]) & (base["ml"] >= prm.m_ref)]
    ii, jj, ok = grid.cell_index(ev["lat"].to_numpy(), ev["lon"].to_numpy())
    flat = (ii[ok] * grid.shape[1] + jj[ok]).astype(int)
    if len(flat) != len(cat) or not np.array_equal(np.bincount(flat, minlength=n_cells), counts):
        raise ValueError("篩選後的事件和 hz.Catalog 對不起來")
    ev = ev[ok].sort_values("time", kind="stable")
    ev = ev[ev["time"].to_numpy("datetime64[us]") >= np.datetime64(catalog_end - pd.Timedelta(days=WINDOW_DAYS), "us")]
    depth = ev["depth"] if "depth" in ev.columns else pd.Series(np.nan, index=ev.index)

    # 近期地震列表：正式目錄最後 RECENT_KEEP_DAYS 天，欄位與四捨五入照 export_feed.build_feed
    recent = pd.read_csv(base_dir / "recent_events.csv", parse_dates=["time"])
    recent = recent[(recent["time"] >= catalog_end - pd.Timedelta(days=RECENT_KEEP_DAYS))
                    & (recent["ml"] >= ef.RECENT_MIN_ML)].dropna(subset=["lat", "lon", "ml", "depth"])
    recent = recent.sort_values("time", ascending=False, kind="stable")
    recent_rows = [{"t_us": _us(r.time), "time": ef._iso(r.time), "lat": round(float(r.lat), 4),
                    "lon": round(float(r.lon), 4), "depth_km": round(float(r.depth), 1), "ml": round(float(r.ml), 1),
                    "source": ef._source(r.source)} for r in recent.itertuples()]

    bt_raw = pd.read_csv(base_dir / "backtest.csv")
    ratio_col = "n_ratio_empirical" if "n_ratio_empirical" in bt_raw.columns else "n_ratio_full"
    bt = bt_raw.dropna(subset=["auc_full", ratio_col])
    backtest = [{"m": float(r.m), "horizon_days": float(r.horizon_days), "auc": round(float(r.auc_full), 4),
                 "ratio": round(float(getattr(r, ratio_col)), 4), "n_events": int(r.n_events)} for r in bt.itertuples()]

    frame = grid.frame()
    g = params["grid"]
    prob = params.get("probability") or {}
    if prob.get("kappa") is None:
        raise ValueError("params 缺少 probability.kappa（機率換算校準值）；2026-12-17 裁決後不得靜默預設 1.0")
    kappa = float(prob["kappa"])
    model = {
        "version": VERSION,
        "generated_by": "破專題 app/export_base_model.py",
        "model_version": params.get("model_version"),
        "catalog_end": _iso_ms(catalog_end),
        "catalog_end_us": _us(catalog_end),
        "base_issued_at": ef._iso(params["issue_time"]),
        "grid": {k: float(g[k]) for k in ("lat_min", "lat_max", "lon_min", "lon_max", "deg")},
        "params": {k: float(v) for k, v in prm.to_dict().items()},
        "mu_bg_only": float(params["fit_info"]["mu_bg_only"]),
        "horizons_days": horizons,
        "calibration_full": [float(params["calibration_factors"][f"{T:.5f}"]) for T in horizons],
        "calibration_bg": [float(params["calibration_factors_bg"][f"{T:.5f}"]) for T in horizons],
        "catalog": {"t_start_us": _us(cat.time[0]), "n_events": int(len(cat)), "counts": [int(c) for c in counts]},
        "events": {"t_us": [_us(t) for t in ev["time"]],
                   "lat": [float(v) for v in ev["lat"]], "lon": [float(v) for v in ev["lon"]],
                   "ml": [float(v) for v in ev["ml"]], "depth": [_num(v) for v in depth]},
        # 以下照 feed.json 的格式（手機直接放進 Feed）；b、kappa 和 export_feed 一樣取 4 位小數
        "feed": {
            "grid": {k: float(g[k]) for k in ("lat_min", "lat_max", "lon_min", "lon_max", "deg")},
            "params": {"b": round(prm.b, 4), "m_ref": float(prm.m_ref), "kappa": round(kappa, 4)},
            "cells": {"lat": [round(float(v), 4) for v in frame["lat_bin"]],
                      "lon": [round(float(v), 4) for v in frame["lon_bin"]]},
            "catalog_source": "中央氣象署地震目錄（GDMS 正式目錄）",
            "source_names": dict(ef.SOURCE_NAMES),
            "recent_days": ef.RECENT_DAYS, "recent_min_ml": ef.RECENT_MIN_ML, "recent_max": ef.RECENT_MAX,
            "recent": recent_rows,
            "backtest": backtest,
        },
        "gap": {"proxy_ml": lu.GAP_PROXY_ML, "step_days": float(gap_step_days), "max_days": float(gap_max_days),
                "keys": [horizon_key(T) for T in horizons],
                "ratio": gap_table(base_dir, gap_max_days, gap_step_days, workers=workers, log=log)},
    }
    return model


def write_model(model, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(model, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n",
                   encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(lu.BASE_DIR), help="快照資料夾（預設 app/data）")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--gap-max-days", type=float, default=GAP_MAX_DAYS)
    ap.add_argument("--gap-step-days", type=float, default=GAP_STEP_DAYS)
    ap.add_argument("--workers", type=int, default=None, help="缺口對照表的平行行程數（預設 min(CPU 數 − 1, 4)）")
    a = ap.parse_args()
    model = build_base_model(a.data, a.gap_max_days, a.gap_step_days, workers=a.workers)
    out = write_model(model, a.out)
    print(f"base_model.json：{out}（{out.stat().st_size / 1024:.0f} KB）；正式目錄到 {model['catalog_end']}、"
          f"{model['catalog']['n_events']} 筆（最後 {WINDOW_DAYS} 天 {len(model['events']['t_us'])} 筆）、"
          f"近期地震 {len(model['feed']['recent'])} 筆")


if __name__ == "__main__":
    main()
