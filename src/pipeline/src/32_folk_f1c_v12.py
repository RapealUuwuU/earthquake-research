"""兩點一線取中心：中點命中率 vs 風險函數 v1.2 的預期（事先登錄 pipeline/configs/folk_claims_f1c_v12.json）。

證據地位（登錄檔 evidence_class）：既有資料上的事後敏感度分析，不是前瞻、不是盲測。
顯著也只代表「中點命中率超過 v1.2 的預期」，不能寫成「兩點一線被證實」。

和 22_folk_f1c.py 的差別只有參考模型：
    F1c：自己擬合的簡化 ETAS 型模型（測試期整體低估 40%，關卡沒過）
    這裡：風險函數 v1.2（hz.expected_ref × 滾動校準），每格 30 天期望數換到 M≥4.5，在 20 km 圓上積分，
          P = 1 − exp(−N/κ)。配對、命中定義（但只算網格內的地震）、翻轉檢定都沿用 21、22 號程式。

用法：
    python pipeline/src/32_folk_f1c_v12.py --selftest     # 合成資料檢查（不讀真實目錄）
    python pipeline/src/32_folk_f1c_v12.py                # 只判一次：結果已存在就拒絕
輸出：docs/reports/folk_claims/results_f1c_v12.json、F1C_V12.md（數字全由本程式產生）
"""
import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
import safe_console  # noqa: E402,F401
from eqforecast import hazard as hz  # noqa: E402


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, SRC / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


f22 = _load("folk22", "22_folk_f1c.py")
fk = f22.fk

BASE_DIR = SRC.parents[1]
SPEC = BASE_DIR / "pipeline" / "configs" / "folk_claims_f1c_v12.json"
OUT_JSON = BASE_DIR / "docs" / "reports" / "folk_claims" / "results_f1c_v12.json"
OUT_MD = BASE_DIR / "docs" / "reports" / "folk_claims" / "F1C_V12.md"
DAY = fk.DAY
M_TARGET, WINDOW_DAYS, RADIUS_KM = 4.5, 30.0, 20.0
PRIMARY = ("2015-01-01", "2026-08-31")
AUX_PERIOD = ("2011-01-01", "2026-08-31")
CATALOG_END = "2026-09-30"
N_DISK = 400
KM_PER_DEG = 111.195
TRAILING_DAYS, STEP_DAYS = 730.0, 7.0


# ------------------------------------------------------------------ v1.2 在圓上的期望數


def disk_offsets(n=N_DISK, radius=RADIUS_KM):
    """向日葵排列：n 個點均勻分布在半徑 radius 的圓內。回傳 (北向 km, 東向 km)。"""
    k = np.arange(n) + 0.5
    r = radius * np.sqrt(k / n)
    th = k * np.pi * (3 - np.sqrt(5))
    return r * np.cos(th), r * np.sin(th)


DN, DE = disk_offsets()


class V12Field:
    """v1.2 在任一時刻的「每平方公里 30 天 M≥4.5 期望數」，以及在 20 km 圓上的積分。"""

    def __init__(self, cat, prm, grid):
        self.cat, self.prm, self.grid = cat, prm, grid
        ni, nj = grid.shape
        lat_c = grid.lat_min + (np.arange(ni) + 0.5) * grid.deg
        area = (grid.deg * KM_PER_DEG) ** 2 * np.cos(np.radians(lat_c))
        self.cell_area = np.repeat(area, nj)                       # 每格面積（km²），攤平順序同 grid.frame()
        self.h = np.timedelta64(int(round(WINDOW_DAYS * 86400)), "s")
        self.step = np.timedelta64(int(round(STEP_DAYS * 86400)), "s")
        self.span = np.timedelta64(int(round(TRAILING_DAYS * 86400)), "s")
        self._totals, self._factor = {}, {}
        self.scale = 10 ** (-prm.b * (M_TARGET - prm.m_ref))

    def _window_totals(self, t):
        key = int(t.astype("int64"))
        if key not in self._totals:
            a, b = hz.expected_ref(self.cat, t, WINDOW_DAYS, self.prm)
            self._totals[key] = (float(a.sum() + b.sum()), float(self.cat.counts(t, t + self.h).sum()))
        return self._totals[key]

    def factor(self, day):
        """hz.trailing_factor(cat, day, 30, prm) 的同一個算法（加總順序相同），回看窗的總數快取起來重用。"""
        day = np.datetime64(day, "us")
        key = int(day.astype("int64"))
        if key not in self._factor:
            pred = obs = 0.0
            t, lo = day - self.h, day - self.span
            while t >= lo:
                p_, o_ = self._window_totals(t)
                pred += p_
                obs += o_
                t = t - self.step
            self._factor[key] = hz.recalibration_factor(pred, obs)
        return self._factor[key]

    def density(self, issue):
        """發布時間 issue 的每格密度（每 km²、30 天、M≥4.5）。滾動校準在 issue 當天 UTC 00:00 算。"""
        issue = np.datetime64(issue, "us")
        a, b = hz.expected_ref(self.cat, issue, WINDOW_DAYS, self.prm)
        f = self.factor(issue.astype("datetime64[D]").astype("datetime64[us]"))
        return ((a + b).ravel() * f * self.scale) / self.cell_area

    def disk_expected(self, dens, plat, plon):
        """每個點 (plat, plon) 的 20 km 圓內期望數。網格外的部分貢獻 0。"""
        plat, plon = np.atleast_1d(np.asarray(plat, float)), np.atleast_1d(np.asarray(plon, float))
        la = plat[:, None] + DN[None, :] / KM_PER_DEG
        lo = plon[:, None] + DE[None, :] / (KM_PER_DEG * np.cos(np.radians(plat[:, None])))
        i, j, ok = self.grid.cell_index(la.ravel(), lo.ravel())
        flat = np.where(ok, i * self.grid.shape[1] + j, 0)
        val = np.where(ok, dens[flat], 0.0).reshape(la.shape)
        return val.mean(axis=1) * np.pi * RADIUS_KM ** 2


def expected_at(field, t0_s, plat, plon):
    """每個 (t0, 點) 的 v1.2 期望數；同一個 t0 共用一次 expected_ref。t0_s 是 UTC 秒。"""
    t0_s, plat, plon = (np.asarray(x, float) for x in (t0_s, plat, plon))
    out = np.empty(len(t0_s))
    keys, inv = np.unique(t0_s, return_inverse=True)
    for k, s in enumerate(keys):
        sel = inv == k
        issue = np.datetime64(int(round(s * 1e6)), "us") + np.timedelta64(1, "s")
        out[sel] = field.disk_expected(field.density(issue), plat[sel], plon[sel])
    return out


# ------------------------------------------------------------------ 主流程


def in_grid(lat, lon, g):
    return (lat >= g.lat_min) & (lat < g.lat_max) & (lon >= g.lon_min) & (lon < g.lon_max)


def git_commit(path):
    rel = Path(path).relative_to(BASE_DIR).as_posix()
    out = subprocess.run(["git", "log", "-1", "--format=%h %cI", "--", rel], cwd=BASE_DIR,
                         capture_output=True, text=True, encoding="utf-8").stdout.strip()
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=BASE_DIR).returncode != 0
    return out, dirty


def run(spec):
    for p in (SPEC, Path(__file__).resolve()):
        c, dirty = git_commit(p)
        if not c or dirty:
            raise SystemExit(f"{p.name} 還沒提交或有未提交的修改：先登錄、再執行")
    events_path = BASE_DIR / "pipeline" / "data" / "events.parquet"
    if hashlib.sha256(events_path.read_bytes()).hexdigest() != spec["data"]["events_sha256"]:
        raise SystemExit("目錄 sha256 和登錄不同")
    meta = json.loads((BASE_DIR / "pipeline" / "data" / "hazard" / "params.json").read_text(encoding="utf-8"))
    prm = hz.HazardParams(**meta["params"])
    grid = hz.Grid(**meta["grid"]) if "grid" in meta else hz.Grid()
    kappa = float(json.loads((BASE_DIR / "app" / "data" / "params.json").read_text(encoding="utf-8"))["probability"]["kappa"])
    assert abs(kappa - 1.7683) < 1e-9, f"κ 和登錄不同：{kappa}"
    ev, info = hz.load_events(events_path, "located")
    ev = ev[ev["time"] < CATALOG_END].reset_index(drop=True)
    cat = hz.Catalog(ev, grid, prm.m_ref)
    field = V12Field(cat, prm, grid)
    rng = np.random.default_rng(int(spec["seed"]))
    region = {"lat_min": grid.lat_min, "lat_max": grid.lat_max, "lon_min": grid.lon_min, "lon_max": grid.lon_max}

    # 命中目錄：located ML ≥ 4.5、網格內
    h = ev[(ev["ml"] >= M_TARGET) & in_grid(ev["lat"].to_numpy(), ev["lon"].to_numpy(), grid)]
    hits = f22.Catalog(fk.epoch_s(h["time"]), h["lat"], h["lon"], h["ml"])
    # F1 配對：1995 起
    f = h[h["time"] >= "1995-01-01"].sort_values("time")
    t, lat, lon = fk.epoch_s(f["time"]), f["lat"].to_numpy(float), f["lon"].to_numpy(float)
    P = f22.pair_setup(t, lat, lon, region)
    t0_all = t[P["ib"]]
    print(f"命中目錄 {len(h)} 筆；配對 {len(P['ia'])}", flush=True)

    def period_mask(per):
        return (t0_all >= f22.ts(per[0])) & (t0_all < f22.ts(per[1]))

    # 校準關卡（主要期間、seed + 1）
    rng_c = np.random.default_rng(int(spec["seed"]) + 1)
    ct, cla, clo = f22.draw_samples(rng_c, region, PRIMARY, hits.t, hits.lat, hits.lon)
    print(f"校準樣本 {len(ct)}：計算 v1.2 預期…", flush=True)
    cy = hits.hit(ct, cla, clo).astype(float)
    cn = expected_at(field, ct, cla, clo)
    cp, cp1 = -np.expm1(-cn / kappa), -np.expm1(-cn)
    half = len(cy) // 2
    ratio = float(cy.sum() / cp.sum())
    calib = {"n": int(len(cy)), "observed": int(cy.sum()), "expected": float(cp.sum()), "ratio": ratio,
             "ratio_uniform": float(cy[:half].sum() / cp[:half].sum()), "ratio_near": float(cy[half:].sum() / cp[half:].sum()),
             "ratio_kappa1": float(cy.sum() / cp1.sum()), "pass": bool(0.8 <= ratio <= 1.25)}
    print(f"校準：實際 / 預期 = {ratio:.3f}（關卡 0.8～1.25：{'過' if calib['pass'] else '沒過'}）", flush=True)

    def evaluate(per, label):
        m = period_mask(per)
        Q = {k: v[m] for k, v in P.items()}
        t0, ia, ib, d = t0_all[m], Q["ia"], Q["ib"], Q["d"]
        grp = f22.months(t0)
        print(f"[{label}] 配對 {len(t0)}（{len(set(grp))} 個月份群）：計算 v1.2 預期…", flush=True)

        def yp(la, lo, tt):
            n = expected_at(field, tt, la, lo)
            return hits.hit(tt, la, lo).astype(float), -np.expm1(-n / kappa), -np.expm1(-n)
        y_m, p_m, p_m1 = yp(Q["mla"], Q["mlo"], t0)
        y_c1, p_c1, _ = yp(Q["c1a"], Q["c1o"], t0)
        y_c2, p_c2, _ = yp(Q["c2a"], Q["c2o"], t0)
        res_m = y_m - p_m
        res_c = ((y_c1 - p_c1) + (y_c2 - p_c2)) / 2
        r = {"n_pairs": int(len(t0)), "n_clusters": int(len(set(grp))),
             "hit_mid": float(y_m.mean()), "expected_mid": float(p_m.mean()),
             "hit_ctrl": float(((y_c1 + y_c2) / 2).mean()), "expected_ctrl": float(((p_c1 + p_c2) / 2).mean()),
             "F1c_v12": f22.flip_mean(res_m, grp, rng),
             "F1c_v12_kappa1": f22.flip_mean(y_m - p_m1, grp, rng),
             "F1c_v12_ctrl": f22.flip_mean(res_m - res_c, grp, rng)}
        brg = fk.bearing(lat[ia], lon[ia], lat[ib], lon[ib])
        e1 = fk.destination(lat[ib], lon[ib], brg, d / 2)
        e2 = fk.destination(lat[ia], lon[ia], brg + 180, d / 2)
        ok = f22.in_box(*e1, region) & f22.in_box(*e2, region)
        y_e1, p_e1, _ = yp(e1[0][ok], e1[1][ok], t0[ok])
        y_e2, p_e2, _ = yp(e2[0][ok], e2[1][ok], t0[ok])
        res_e = ((y_e1 - p_e1) + (y_e2 - p_e2)) / 2
        r["F1d_v12"] = {**f22.flip_mean(res_m[ok] - res_e, grp[ok], rng), "hit_ext": float(((y_e1 + y_e2) / 2).mean()),
                        "expected_ext": float(((p_e1 + p_e2) / 2).mean())}
        return r

    primary = evaluate(PRIMARY, "主要 2015 起")
    aux = evaluate(AUX_PERIOD, "輔助 2011 起")
    p = primary["F1c_v12"]
    if not calib["pass"]:
        verdict = "v1.2 在這個問題上不夠準，判斷不了"
    elif p["p"] < float(spec["primary"]["alpha"]) and p["stat"] > 0:
        verdict = "中點命中率超過 v1.2 的預期（事後敏感度分析，不代表兩點一線成立）"
    else:
        verdict = "中點命中率沒有超過 v1.2 的預期：F1c 的「判斷不了」可以用參考模型低估解釋"
    return {"spec_commit": git_commit(SPEC)[0], "code_commit": git_commit(Path(__file__).resolve())[0],
            "events": info, "kappa": kappa, "calibration": calib, "primary": primary, "auxiliary_2011": aux,
            "verdict": verdict, "evidence_class": spec["evidence_class"]["label"],
            "field_cache": {"expected_ref_windows": len(field._totals), "factor_days": len(field._factor)}}


def render(r):
    c, p, a = r["calibration"], r["primary"], r["auxiliary_2011"]
    s = p["F1c_v12"]
    L = ["# 兩點一線：中點命中率 vs 風險函數 v1.2 的預期（F1c 換參考模型）", "",
         f"> 事先登錄：`pipeline/configs/folk_claims_f1c_v12.json`（{r['spec_commit']}），程式 `pipeline/src/32_folk_f1c_v12.py`（{r['code_commit']}）。"
         "本檔由程式產生，數字不手改。",
         f"> **證據地位：{r['evidence_class']}。** 不是前瞻檢定，也不是樣本外盲測；資料（F1、F1c、事後探索）都已經看過，"
         "v1.2 的形狀參數也是看過 2015 年以後的回測才選的。**顯著也不代表「兩點一線被證實」**：中點離兩個地震都近、"
         "餘震區形狀等解釋都沒有排除。", "",
         "## 一句話", "",
         f"**{r['verdict']}。** 主要期間（2015-01-01 起）{p['n_pairs']:,} 對：中點命中 {p['hit_mid']:.1%}、"
         f"v1.2 預期 {p['expected_mid']:.1%}，差 R = {s['stat']:+.4f}（單尾 p = {s['p']:.4f}）。"
         f"校準關卡：實際 / 預期 = {c['ratio']:.3f}（{'過' if c['pass'] else '沒過'}，及格 0.8～1.25；F1c 原本的參考模型是 1.40）。", "",
         "## 校準關卡（主要期間隨機樣本）", "",
         "| 項目 | 值 |", "|---|---|",
         f"| 樣本 | {c['n']:,}（一半網格內均勻、一半近期地震旁） |",
         f"| 實際命中 / v1.2 預期 | {c['observed']:,} / {c['expected']:,.1f} = **{c['ratio']:.3f}** |",
         f"| 只看均勻點 / 只看近期地震旁 | {c['ratio_uniform']:.3f} / {c['ratio_near']:.3f} |",
         f"| κ = 1（純卜瓦松，輔助） | {c['ratio_kappa1']:.3f} |", "",
         "## 主要與輔助結果", "",
         "| 檢定 | 期間 | 配對 | 統計量 | p | 說明 |", "|---|---|---|---|---|---|"]
    for lab, per, x in (("主要", "2015 起", p), ("輔助", "2011 起", a)):
        L += [f"| F1c-v12 中點 − v1.2 預期（{lab}） | {per} | {x['n_pairs']:,} | {x['F1c_v12']['stat']:+.4f} | {x['F1c_v12']['p']:.4f} | "
              f"中點 {x['hit_mid']:.3f}、預期 {x['expected_mid']:.3f} |",
              f"| κ = 1 版本 | {per} | {x['n_pairs']:,} | {x['F1c_v12_kappa1']['stat']:+.4f} | {x['F1c_v12_kappa1']['p']:.4f} | 輔助 |",
              f"| F1c-v12-ctrl 再扣垂直對照點殘差 | {per} | {x['n_pairs']:,} | {x['F1c_v12_ctrl']['stat']:+.4f} | {x['F1c_v12_ctrl']['p']:.4f} | "
              f"對照點 實際 {x['hit_ctrl']:.3f}、預期 {x['expected_ctrl']:.3f} |",
              f"| F1d-v12 中點 − 延長線外側（殘差） | {per} | {x['F1d_v12']['n']:,} | {x['F1d_v12']['stat']:+.4f} | {x['F1d_v12']['p']:.4f} | "
              f"外側 實際 {x['F1d_v12']['hit_ext']:.3f}、預期 {x['F1d_v12']['expected_ext']:.3f} |"]
    L += ["", "## 怎麼讀", "",
          "- 判定只看主要那一列與校準關卡（登錄的規則）；其他列只報告，不改判定。",
          "- F1c-v12-ctrl 問的是「中點是不是比同樣靠近兩個地震的對照點更特別」：它不顯著時，中點效應最簡單的解釋仍是「離兩個地震都近」。",
          "- 命中只算 v1.2 網格內的地震（F1c 另外算了網格外 2° 內的），兩邊定義一致，但和 F1c 的命中率不能逐位比較。",
          "- 滾動校準倍率在 t0 當天 UTC 00:00 計算（事先寫明的近似）；圓上積分用 400 個點。", "",
          "## 不能拿來說的話", "",
          "- 不能說「兩點一線被證實」或「翻案」。",
          "- 不能說「中點有特殊意義」。這一題最多只說得出「比 v1.2 預期多或沒有多」。", ""]
    return "\n".join(L)


# ------------------------------------------------------------------ 自我檢查（合成資料，不讀真實目錄）


def selftest():
    grid = hz.Grid()
    rng = np.random.default_rng(0)
    n = 4000
    t0 = pd.Timestamp("2010-01-01")
    times = t0 + pd.to_timedelta(rng.uniform(0, 6 * 365 * 86400, n), unit="s")
    ev = pd.DataFrame({"time": times, "lat": rng.uniform(21, 26, n), "lon": rng.uniform(119, 123, n),
                       "ml": np.round(3.45 + rng.exponential(0.5, n), 1), "depth": 10.0}).sort_values("time")
    prm = hz.HazardParams(m_ref=3.5, b=0.84, mu=0.4, K=0.045, alpha=1.2, c=0.01, p=0.7, sigma_bg=0.5, sigma_st=0.5,
                          deep_km=40.0, young_days=0.5, boost_amp=0.1, floor_frac=0.05)
    cat = hz.Catalog(ev, grid, prm.m_ref)
    fld = V12Field(cat, prm, grid)
    # 1. 滾動校準和 hz.trailing_factor 完全相同
    for d in ("2014-03-01", "2014-03-08", "2015-07-02"):
        a = fld.factor(np.datetime64(d, "us"))
        b = hz.trailing_factor(cat, np.datetime64(d, "us"), WINDOW_DAYS, prm, trailing_days=TRAILING_DAYS, step_days=STEP_DAYS)
        assert a == b, (d, a, b)
    # 2. 均勻密度時，圓內期望數 = 密度 × 圓面積（遠離網格邊界）
    dens = np.full(grid.shape[0] * grid.shape[1], 1e-3)
    got = fld.disk_expected(dens, [23.5, 24.1], [121.0, 120.3])
    assert np.allclose(got, 1e-3 * np.pi * RADIUS_KM ** 2, rtol=1e-12), got
    # 3. 網格外的點貢獻 0：圓心在角落時約剩 1/4
    corner = fld.disk_expected(dens, [21.0], [119.0])[0] / (1e-3 * np.pi * RADIUS_KM ** 2)
    assert 0.2 < corner < 0.3, corner
    # 4. 不偷看未來：發布時間之後的假地震不改變預期
    s0 = fk.epoch_s([pd.Timestamp("2015-06-01")])
    base = expected_at(fld, s0, [23.5], [121.5])
    fake = pd.DataFrame({"time": [pd.Timestamp("2015-06-03")], "lat": [23.5], "lon": [121.5], "ml": [7.0], "depth": [10.0]})
    cat2 = hz.Catalog(pd.concat([ev, fake]).sort_values("time"), grid, prm.m_ref)
    after = expected_at(V12Field(cat2, prm, grid), s0, [23.5], [121.5])
    assert np.array_equal(base, after), (base, after)
    # 5. t0 那一刻的地震（b）有算進去：在 t0 放一個 M6，預期要變大
    s1 = fk.epoch_s([pd.Timestamp("2015-06-01 12:00:00")])
    b6 = pd.DataFrame({"time": [pd.Timestamp("2015-06-01 12:00:00")], "lat": [23.5], "lon": [121.5], "ml": [6.0], "depth": [10.0]})
    cat3 = hz.Catalog(pd.concat([ev, b6]).sort_values("time"), grid, prm.m_ref)
    with_b = expected_at(V12Field(cat3, prm, grid), s1, [23.5], [121.5])[0]
    without = expected_at(fld, s1, [23.5], [121.5])[0]
    assert with_b > 2 * without, (with_b, without)
    print("selftest OK：滾動校準相同、圓上積分正確、網格外為 0、不偷看未來、t0 的地震有算進去")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        selftest()
        return
    if OUT_JSON.exists():
        raise SystemExit(f"{OUT_JSON} 已存在：只判一次")
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    r = run(spec)
    OUT_JSON.write_text(json.dumps(r, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    OUT_MD.write_text(render(r), encoding="utf-8")
    print(f"判定：{r['verdict']}")
    print(f"寫出 {OUT_MD}")


if __name__ == "__main__":
    main()
