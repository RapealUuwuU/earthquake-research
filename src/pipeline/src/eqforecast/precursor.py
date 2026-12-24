"""泛用前兆檢定（07_hazard_precursor.py 的核心）：任何「日期 × 網格」特徵檔 → 風險函數發生率倍率的檢定。

為什麼要泛化：地磁之後還要檢定 b 值、ETAS 殘差靜默、電離層 EIA、GNSS 慢滑移。每個候選都走同一套流程
（事先登錄 → 訓練期擬合 → 測試期資訊增益 → 循環時間平移，見 modifier.py），結果才能互相比較，
也才算得出總共做了幾個檢定（多重比較）。每個候選的定義寫在 pipeline/configs/precursor_*.json：
**先提交設定檔、再執行檢定**，git 紀錄就是事先登錄的證明；報告會寫出設定檔的提交編號，
設定檔有未提交的修改時會在報告標示「不算事先登錄」。

特徵檔（parquet）：lat_bin、lon_bin（網格左下角，同 hazard.Grid.frame）、time_bin（日期）＋特徵欄。
    timing = "daily"：time_bin 當天的觀測值（當天結束才知道）→ 取發布時間之前 L 天的平均（不含發布當天），
                     L 由 lookbacks 指定（地磁的做法）。
    timing = "asof"：time_bin 當天 00:00（UTC）以前的資料就算得出的值 → 取 time_bin ≤ 發布時間、
                     且距發布時間不超過 max_age_days 的最新一筆。目錄衍生的特徵（b 值、靜默）用這種。
沒有值的格窗（NaN）不納入；「只有截距」與「截距＋特徵」兩個模型用同一批格窗。
"""
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from . import hazard as hz
from . import modifier as md

DEFAULTS = {
    "timing": "daily",
    "lookbacks": [7, 30],
    "min_frac": 0.5,            # daily：視窗內有值的天數至少要占多少
    "clip": None,               # 每日值先截在 ±clip（None = 不截）
    "max_age_days": 7.0,        # asof：最新一筆最多可以舊幾天
    "horizon_days": 7.0,
    "start": "2015-01-01",
    "split": "2021-01-01",
    "end": None,                # 測試期最晚到哪天（None = 目錄最後一天）
    "n_shifts": 200,
    "min_shift": 8,             # 循環平移最少幾個發布時間（特徵記憶越長，這個要越大）
    "seed": 42,
    "alpha": 0.05,
    "event_quality": None,      # None = 沿用 params.json 記錄的事件母體
    "csv": None,                # 結果表；None = pipeline/data/precursors/<name>.csv
    "report_dir": None,         # 報告資料夾；None = docs/reports/precursor_<name>
    "expected_sign": {},        # 欄位 → "negative"／"positive"：事先登錄的方向
    "hypothesis": "",
    "definition": [],
    "method_notes": [],
    "limitations": [],
}
TIMINGS = ("daily", "asof")


def load_spec(path):
    """讀設定檔並補預設值；格式錯誤時直接報錯（寧可不跑，也不要跑錯）。"""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    spec = {**DEFAULTS, **raw}
    for k in ("name", "title", "features", "columns", "tests"):
        if k not in spec:
            raise ValueError(f"{path}：缺少 {k}")
    if spec["timing"] not in TIMINGS:
        raise ValueError(f"{path}：timing 必須是 {TIMINGS} 之一")
    cols = list(spec["columns"])
    tests = []
    for i, t in enumerate(spec["tests"]):
        t = {"columns": cols, "lookbacks": spec["lookbacks"], "primary": False, **t}
        if "m" not in t or "label" not in t:
            raise ValueError(f"{path}：第 {i + 1} 個檢定缺少 m 或 label")
        bad = [c for c in t["columns"] if c not in cols]
        if bad:
            raise ValueError(f"{path}：檢定「{t['label']}」用到未定義的欄位 {bad}")
        if spec["timing"] == "daily":
            badl = [L for L in t["lookbacks"] if L not in spec["lookbacks"]]
            if badl:
                raise ValueError(f"{path}：檢定「{t['label']}」用到未定義的視窗 {badl}")
        tests.append(t)
    if sum(bool(t["primary"]) for t in tests) != 1:
        raise ValueError(f"{path}：必須剛好指定一個主要檢定（primary: true）")
    spec["tests"] = tests
    bad = {c: s for c, s in spec["expected_sign"].items() if c not in cols or s not in ("negative", "positive")}
    if bad:
        raise ValueError(f"{path}：expected_sign 有誤 {bad}")
    spec["_path"] = str(Path(path).resolve())
    return spec


def resolve(path, base_dir, **subs):
    """展開 {params_dir} 之類的代號與環境變數；相對路徑以 base_dir 為準。"""
    p = os.path.expandvars(str(path).format(**subs))
    p = Path(p)
    return p if p.is_absolute() else Path(base_dir) / p


def feature_names(spec, cols, lookbacks):
    """特徵名稱；daily 的順序是「視窗在外、欄位在內」（與舊版地磁報告相同）。"""
    if spec["timing"] == "daily":
        return [f"{c}｜前 {L} 天" for L in lookbacks for c in cols]
    return list(cols)


def daily_cube(feat, grid, cols, clip=None):
    """網格日特徵 → (天, 格, 欄) 的陣列與對應日期（缺的日子是 NaN）。"""
    t = pd.to_datetime(feat["time_bin"]).dt.normalize()
    days = pd.date_range(t.min(), t.max(), freq="D")
    i = np.rint((feat["lat_bin"].to_numpy(float) - grid.lat_min) / grid.deg).astype(int)
    j = np.rint((feat["lon_bin"].to_numpy(float) - grid.lon_min) / grid.deg).astype(int)
    ni, nj = grid.shape
    ok = (i >= 0) & (i < ni) & (j >= 0) & (j < nj)
    d = ((t - days[0]).dt.days).to_numpy()
    cube = np.full((len(days), ni * nj, len(cols)), np.nan)
    for k, c in enumerate(cols):
        v = feat[c].to_numpy(float)[ok]
        cube[d[ok], (i * nj + j)[ok], k] = v if clip is None else np.clip(v, -clip, clip)
    return cube, days


def _take_rows(a, rows):
    """a[rows]，超出範圍的列回傳 NaN（發布時間在特徵期間之外）。"""
    out = np.full((len(rows),) + a.shape[1:], np.nan)
    ok = (rows >= 0) & (rows < a.shape[0])
    out[ok] = a[rows[ok]]
    return out


def asof_fill(cube, max_age_days):
    """沿時間往後補值，最多補 max_age_days 天：第 d 列 = d 以前（含 d）最近一筆、且不超過 max_age 天的值。"""
    T = cube.shape[0]
    flat = cube.reshape(T, -1)
    filled = pd.DataFrame(flat).ffill(limit=int(max_age_days)).to_numpy()
    return filled.reshape(cube.shape)


def build_features(spec, feat, grid, t0s):
    """回傳 (X (發布時間, 格, 特徵), 名稱, 欄位 → 名稱索引的對照)。只用發布時間之前已知的資料。"""
    cols = list(spec["columns"])
    cube, days = daily_cube(feat, grid, cols, spec["clip"])
    rows = ((pd.DatetimeIndex(t0s).normalize() - days[0]).days).to_numpy()
    if spec["timing"] == "daily":
        # rolling_before 的第 d 列只用 d−L … d−1；發布時間可能在最後一天的隔天，所以多補一列
        pad = np.concatenate([cube, np.full((1,) + cube.shape[1:], np.nan)])
        parts = [_take_rows(md.rolling_before(pad, L, spec["min_frac"]), rows) for L in spec["lookbacks"]]
        names = feature_names(spec, cols, spec["lookbacks"])
    else:
        parts = [_take_rows(asof_fill(cube, spec["max_age_days"]), rows)]
        names = feature_names(spec, cols, None)
    return np.concatenate(parts, axis=2), names, days


def test_indices(spec, test, names):
    want = feature_names(spec, test["columns"], test["lookbacks"])
    return [names.index(n) for n in want]


def issue_times(spec, catalog_end, days):
    """發布時間：spec 的 start 起每 horizon 天一個，限制在特徵期間與目錄期間內（和舊版 07 相同）。"""
    h = pd.Timedelta(days=spec["horizon_days"])
    end = catalog_end
    if spec["timing"] == "daily":
        end = min(end, days[-1] + pd.Timedelta(days=1))
        first = days[0] + pd.Timedelta(days=max(spec["lookbacks"]))
    else:
        end = min(end, days[-1] + pd.Timedelta(days=spec["max_age_days"] + 1))
        first = days[0]
    if spec["end"]:
        end = min(end, pd.Timestamp(spec["end"]))
    t0s = hz.issue_times(spec["start"], end, spec["horizon_days"])
    hh = np.timedelta64(int(spec["horizon_days"] * 86400), "s")
    return t0s[(t0s + hh <= np.datetime64(end, "us")) & (t0s >= np.datetime64(first, "us"))]


def hazard_offsets(cat, prm, t0s, horizon_days):
    """每個發布時間的風險函數期望次數 N0（M≥m_ref，含滾動校準），形狀 (發布時間, 格)。"""
    n0 = np.empty((len(t0s), cat.grid.shape[0] * cat.grid.shape[1]))
    for k, t in enumerate(t0s):
        a, b = hz.expected_ref(cat, t, horizon_days, prm)
        n0[k] = (a + b).ravel() * hz.trailing_factor(cat, t, horizon_days, prm)
    return n0


def git_provenance(path):
    """設定檔最後一次提交的編號，以及目前有沒有未提交的修改（判斷是不是事先登錄）。"""
    p = Path(path)
    # 換行統一成 LF 再算：Windows 簽出時 git 會改成 CRLF，不統一的話同一份設定檔的雜湊會和登錄時對不上
    digest = hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]
    try:
        commit = subprocess.run(["git", "log", "-1", "--format=%h %cs", "--", p.name], cwd=p.parent,
                                capture_output=True, text=True, timeout=30).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", p.name], cwd=p.parent,
                               capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit, dirty = "", "?"
    return {"sha256_12": digest, "commit": commit or "（未提交）", "committed_clean": bool(commit) and not dirty}


def run(spec, events_path, params_path, base_dir, features_path=None, n_shifts=None, log=print):
    """照設定檔做全部檢定。回傳 (結果 DataFrame, 係數 dict, 摘要 dict)。"""
    meta = json.loads(Path(params_path).read_text(encoding="utf-8"))
    quality = spec["event_quality"] or meta.get("event_quality", {}).get("quality", "all")
    if "event_quality" not in meta and spec["event_quality"] is None:
        log("注意：params.json 是 v1 產生的（沒有記錄事件母體），沿用 all。建議先重跑 06_hazard_model.py。")
    events, ev_info = hz.load_events(events_path, quality)
    log(f"事件：{ev_info['quality']}，使用 {ev_info['n_used']:,} / {ev_info['n_all']:,} 筆")
    prm = hz.HazardParams(**meta["params"])
    grid = hz.Grid(**meta["grid"]) if "grid" in meta else hz.Grid()
    cat = hz.Catalog(events, grid, prm.m_ref)

    fpath = Path(features_path) if features_path else resolve(spec["features"], base_dir)
    cols = list(spec["columns"])
    feat = pd.read_parquet(fpath, columns=["lat_bin", "lon_bin", "time_bin"] + cols)
    t = pd.to_datetime(feat["time_bin"]).dt.normalize()
    days = pd.date_range(t.min(), t.max(), freq="D")
    t0s = issue_times(spec, events["time"].max().normalize(), days)
    if len(t0s) == 0:
        raise SystemExit("沒有任何發布時間落在特徵期間與目錄期間內")
    T, C = len(t0s), grid.shape[0] * grid.shape[1]
    h = np.timedelta64(int(spec["horizon_days"] * 86400), "s")
    log(f"發布時間 {T} 個（{pd.Timestamp(t0s[0]).date()} ～ {pd.Timestamp(t0s[-1]).date()}），"
        f"每個 {spec['horizon_days']:g} 天、{C} 格")

    n0 = hazard_offsets(cat, prm, t0s, spec["horizon_days"])
    X, names, _ = build_features(spec, feat, grid, t0s)
    is_train = t0s < np.datetime64(spec["split"], "us")
    if is_train.all() or (~is_train).all():
        raise SystemExit(f"切點 {spec['split']} 沒有把發布時間分成訓練與測試兩段")
    covered = np.isfinite(X).all(axis=2)
    log(f"有完整特徵的格窗：{covered.mean() * 100:.1f}%（訓練 {covered[is_train].sum()}、測試 {covered[~is_train].sum()}）")

    n_shifts = spec["n_shifts"] if n_shifts is None else n_shifts
    rows, betas, nulls = [], {}, {}
    for test in spec["tests"]:
        idx = test_indices(spec, test, names)
        m = float(test["m"])
        y = np.stack([cat.counts(tt, tt + h, min_ml=m) for tt in t0s]).reshape(T, C)
        off = np.log(np.clip(hz.scale_magnitude(n0, m, prm.m_ref, prm.b), 1e-300, None))
        real, null, p = md.circular_shift_test(X[:, :, idx], y, off, is_train, ~is_train, n_shifts=n_shifts,
                                               min_shift=spec["min_shift"], seed=spec["seed"])
        beta = None if real["beta"] is None else dict(zip(["截距"] + [names[k] for k in idx],
                                                          [float(v) for v in real["beta"]]))
        r = {"id": test.get("id", ""), "primary": bool(test["primary"]), "m": m, "features": test["label"],
             "train_events": real["n_train_events"], "test_events": real["n_test_events"],
             "train_rows": real["n_train_rows"], "test_rows": real["n_test_rows"],
             "gain_test": real["gain"], "gain_train": real.get("train_gain", np.nan),
             "null_median": float(np.median(null)) if len(null) else np.nan,
             "null_p95": float(np.quantile(null, 0.95)) if len(null) else np.nan,
             "n_shifts": len(null), "p": p}
        rows.append(r)
        nulls[test["label"]] = null
        if beta is not None:
            betas[(m, test["label"])] = beta
        log(f"M≥{m:g}｜{test['label']}：測試地震 {r['test_events']}、增益 {r['gain_test']:+.4f}"
            f"（平移中位數 {r['null_median']:+.4f}、95% {r['null_p95']:+.4f}）p = {p:.3f}")
    res = pd.DataFrame(rows)
    info = {"events": ev_info, "t0_first": str(pd.Timestamp(t0s[0]).date()), "t0_last": str(pd.Timestamp(t0s[-1]).date()),
            "n_issue": int(T), "n_train_issue": int(is_train.sum()), "n_test_issue": int((~is_train).sum()),
            "coverage": float(covered.mean()), "coverage_train": int(covered[is_train].sum()),
            "coverage_test": int(covered[~is_train].sum()), "names": names, "features_path": str(fpath),
            "feature_days": [str(days[0].date()), str(days[-1].date())], "n_shifts": int(n_shifts),
            "provenance": git_provenance(spec["_path"]), "params_version": meta.get("model_version", "?")}
    return res, betas, info


def verdict(spec, res, betas):
    """主要檢定的判定：p < alpha、測試增益 > 0、而且（有登錄方向時）係數方向和登錄的一致，三者都成立才算支持。"""
    pr = res[res["primary"]].iloc[0]
    reasons = []
    ok = True
    if not np.isfinite(pr["p"]):
        return False, ["樣本不足，無法檢定"]
    if pr["p"] >= spec["alpha"]:
        ok = False
        reasons.append(f"p = {pr['p']:.3f} ≥ {spec['alpha']:g}")
    if not pr["gain_test"] > 0:
        ok = False
        reasons.append(f"測試增益 {pr['gain_test']:+.4f} ≤ 0")
    beta = betas.get((pr["m"], pr["features"]), {})
    for col, sign in spec["expected_sign"].items():
        for name, v in beta.items():
            if name == col or name.startswith(col + "｜"):
                if (v < 0) != (sign == "negative"):
                    ok = False
                    reasons.append(f"{name} 的係數 {v:+.3f} 方向和事先登錄的「{'負' if sign == 'negative' else '正'}」相反")
    return ok, reasons


def _f(v, nd=4):
    return "—" if pd.isna(v) else f"{v:+.{nd}f}"


def _p(v):
    return "—" if pd.isna(v) else f"{v:.3f}"


def render(spec, res, betas, info, run_note=""):
    """Markdown 報告。"""
    prov = info["provenance"]
    ok, reasons = verdict(spec, res, betas)
    pr = res[res["primary"]].iloc[0]
    timing = ("每日值取發布前視窗平均" if spec["timing"] == "daily"
              else f"發布時間已知的最新值（最多舊 {spec['max_age_days']:g} 天）")
    L = [f"# {spec['title']}", "",
         f"> 由 `pipeline/src/07_hazard_precursor.py --spec {Path(spec['_path']).name}` 產生"
         f"（{pd.Timestamp.now():%Y-%m-%d %H:%M}）。重新執行會覆寫本檔。", ""]
    if prov["committed_clean"]:
        L += [f"> 事先登錄：設定檔 `{Path(spec['_path']).name}` 在提交 {prov['commit']} 固定"
              f"（SHA-256 前 12 碼 {prov['sha256_12']}），檢定在提交之後才執行。", ""]
    else:
        L += [f"> ⚠ 設定檔有未提交的修改（SHA-256 前 12 碼 {prov['sha256_12']}）：這次執行**不算事先登錄**。", ""]
    if run_note:
        L += [f"> {run_note}", ""]
    L += ["## 結論", "",
          f"- 主要檢定（M≥{pr['m']:g}｜{pr['features']}）：測試增益 {_f(pr['gain_test'])} nat／地震，"
          f"p = {_p(pr['p'])}（平移 {int(pr['n_shifts'])} 次），測試地震 {pr['test_events']} 個。",
          f"- 判定：**{'支持' if ok else '不支持'}**「{spec['hypothesis']}」" + ("" if ok else f"（{'；'.join(reasons)}）") + "。",
          f"- 本候選共做 {len(res)} 個檢定；跨候選的多重比較見 `docs/reports/precursor_registry.md`。", "",
          "## 事先登錄的定義", ""]
    L += [f"- {d}" for d in spec["definition"]]
    signs = "、".join(f"{c} 係數為{'負' if s == 'negative' else '正'}" for c, s in spec["expected_sign"].items())
    L += [f"- 登錄的方向：{signs or '（未指定）'}；判定規則：p < {spec['alpha']:g}、測試增益 > 0、方向一致，三者都成立才算支持。", "",
          "## 做法", "",
          "把特徵當成風險函數發生率的倍率 N = N0 × exp(b0 + b·x)，N0 是風險函數（v1.2，含滾動校準）的期望次數，"
          "b 用訓練期擬合，再看測試期每個地震平均多得到多少資訊（nat）。p 值來自把特徵沿時間整段循環平移後重做。", "",
          f"- 預報窗 {spec['horizon_days']:g} 天；訓練 {info['t0_first']} ～ {spec['split']}（{info['n_train_issue']} 個發布時間），"
          f"測試 {spec['split']} ～ {info['t0_last']}（{info['n_test_issue']} 個）",
          f"- 事件母體：{info['events']['quality']}（{info['events']['n_used']:,} / {info['events']['n_all']:,} 筆），風險函數參數 {info['params_version']}",
          f"- 特徵檔：`{Path(info['features_path']).name}`（{info['feature_days'][0]} ～ {info['feature_days'][1]}），{timing}",
          f"- 有完整特徵的格窗：{info['coverage'] * 100:.1f}%（訓練 {info['coverage_train']:,}、測試 {info['coverage_test']:,}）；其餘不納入",
          f"- 循環平移：{info['n_shifts']} 次、最少平移 {spec['min_shift']} 個發布時間（約 {spec['min_shift'] * spec['horizon_days']:g} 天）"]
    L += [f"- {n}" for n in spec["method_notes"]]
    L += ["", "## 結果", "",
          "| | 規模 | 特徵 | 訓練地震 | 測試地震 | 測試增益 | 訓練增益 | 平移中位數 | 平移 95% | p |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in res.itertuples():
        L.append(f"| {'**主要**' if r.primary else '輔助'} | M≥{r.m:g} | {r.features} | {r.train_events} | {r.test_events} | "
                 f"{_f(r.gain_test)} | {_f(r.gain_train)} | {_f(r.null_median)} | {_f(r.null_p95)} | {_p(r.p)} |")
    L += ["", f"增益：每個測試期地震平均多得到的資訊（nat）；0 = 和沒加特徵一樣，負值 = 加了反而變差。"
          f"主要檢定以外的 {len(res) - 1} 列是輔助檢定，個別的小 p 值要考慮多重比較。", "",
          "## 係數（標準化後；正值代表特徵越高、發生率越高）", ""]
    for (m, label), b in betas.items():
        L.append(f"- M≥{m:g}｜{label}：" + "、".join(f"{k} {v:+.3f}" for k, v in b.items()))
    if spec["limitations"]:
        L += ["", "## 限制", ""]
        L += [f"{i}. {x}" for i, x in enumerate(spec["limitations"], 1)]
    return "\n".join(L) + "\n"
