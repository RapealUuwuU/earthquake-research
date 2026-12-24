"""手機端計算（APP 的 src/core/etas.ts、src/data/model.ts）與 Worker 解析（worker/src/sources.ts）的對照資料。

做法：拿手機實際用的 base_model.json，配上幾組「Worker 給的暫時事件」與發布時間，用 live_update **原本的流程**
算答案——暫時事件累積檔 → 篩選與去重（provisional_and_events）→ compute_hazard（每格期望數，全精度）；
近期地震列表與資料狀態則實際跑一次 live_update.update ＋ export_feed.build_feed（和舊的 feed.json 同一條路）。
APP 的 src/data/model.parity.test.ts 用同樣的輸入在 TS 重算，要求每格相對誤差 < 1e-9。

缺口評估：手機查 base_model.json 的對照表（export_base_model.gap_ratio_from_table），不重跑 assess_gap。
對照資料同時記下查表值（TS 要完全相同）與 assess_gap 的逐次重算值（只供參考；兩者差距由 Python 測試檢查）。

另附 USGS CSV 與 CWA JSON 的解析案例：Worker 的解析結果要和 live_update.parse_usgs_csv／parse_cwa_json 相同。

用法（改了 hazard.py、live_update.py、export_base_model.py 或 APP 的 etas.ts／model.ts 任一邊之後）：
    python app/export_base_model.py --out ../earthquake-risk-app/public/model/base_model.json
    python app/export_etas_parity.py --model ../earthquake-risk-app/public/model/base_model.json \
        --out ../earthquake-risk-app/src/core/__fixtures__/etas_parity.json
"""
import argparse
import io
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(APP_DIR.parent / "pipeline" / "src"))
import safe_console  # noqa: E402,F401
import export_base_model as ebm  # noqa: E402
import export_feed as ef  # noqa: E402
import hazard_core as hc  # noqa: E402
import live_update as lu  # noqa: E402
from eqforecast import hazard as hz  # noqa: E402

SIG = 13   # 答案的有效位數：相對誤差 5e-14，遠小於測試門檻 1e-9，檔案小一些

# 2026-11-20 本機累積的暫時事件（app/live/provisional_events.csv 的副本）：CWA 有感報告＋USGS，真實資料
REAL_STORE_CSV = """time,lat,lon,depth,ml,source,source_id,fetched_at
2026-09-21 21:16:13,23.21,120.54,7.5,4.2,CWA,E-A0015-001:115064,2026-11-15 04:39:02
2026-09-27 07:33:02,23.7,121.61,36.9,4.4,CWA,E-A0015-001:115065,2026-11-20 17:42:54
2026-09-28 18:20:45,23.75,121.81,16.3,5.0,CWA,E-A0015-001:115066,2026-11-20 17:42:54
2026-09-30 05:00:24,23.75,122.93,13.3,5.9,CWA,E-A0015-001:115067,2026-11-20 17:42:54
2026-09-30 05:00:25,23.7912,122.8982,10.0,5.5,USGS,us6000tyhk,2026-11-20 17:42:54
2026-09-30 10:37:46,23.7788,122.8538,10.0,4.6,USGS,us6000u0sh,2026-11-20 17:42:54
2026-09-30 12:02:58,23.738,122.8634,10.0,4.0,USGS,us6000tyjm,2026-11-20 17:42:54
2026-10-06 08:41:08,22.29,120.11,34.1,4.5,CWA,E-A0015-001:115068,2026-11-20 17:42:54
2026-10-13 09:30:10,23.56,121.45,33.8,4.3,CWA,E-A0015-001:115069,2026-11-20 17:42:54
2026-10-17 03:13:18,24.4933,121.7931,68.864,4.4,USGS,us6000u2xx,2026-11-20 17:42:54
2026-10-23 20:48:17,23.88,121.9,15.4,5.0,CWA,E-A0015-001:115070,2026-11-20 17:42:54
2026-10-23 20:48:17,23.8739,121.9086,18.165,4.8,USGS,us6000u4gm,2026-11-20 17:42:54
2026-10-23 20:58:01,23.7912,121.9786,10.0,5.0,USGS,us6000u4gs,2026-11-20 17:42:54
2026-10-23 20:58:03,23.89,121.9,16.8,4.8,CWA,E-A0015-001:115071,2026-11-20 17:42:54
2026-10-24 01:25:57,23.18,120.74,5.0,4.0,CWA,E-A0015-001:115072,2026-11-20 17:42:54
2026-10-28 06:19:23,23.8619,122.457,38.643,4.5,USGS,us7000twjn,2026-11-20 17:42:54
2026-10-29 06:38:47,23.19,120.74,5.0,4.0,CWA,E-A0015-001:115073,2026-11-20 17:42:54
2026-10-29 20:37:43,24.17,121.83,22.7,4.4,CWA,E-A0015-001:115074,2026-11-20 17:42:54
2026-11-01 08:20:07,24.89,122.11,119.5,5.6,CWA,E-A0015-001:115075,2026-11-20 17:42:54
2026-11-01 08:20:07,24.8987,122.075,123.592,4.9,USGS,us7000tunq,2026-11-20 17:42:54
2026-11-02 02:23:08,24.2782,122.2017,59.124,4.1,USGS,us7000tutf,2026-11-20 17:42:54
2026-11-03 06:11:56,23.19,121.35,15.3,3.7,CWA,E-A0016-001:115000:2026-11-03T06:11:56,2026-11-20 17:42:54
2026-11-03 15:22:04,24.4281,121.8693,12.86,4.3,USGS,us7000tva4,2026-11-20 17:42:54
2026-11-03 15:22:05,24.44,121.84,15.2,4.5,CWA,E-A0015-001:115076,2026-11-20 17:42:54
2026-11-06 00:37:40,22.662,121.1634,10.0,4.2,USGS,us7000twdk,2026-11-20 17:42:54
2026-11-06 00:37:41,22.69,121.05,7.9,4.4,CWA,E-A0015-001:115077,2026-11-20 17:42:54
2026-11-06 04:01:13,24.01,121.63,23.0,4.0,CWA,E-A0015-001:115078,2026-11-20 17:42:54
2026-11-09 04:21:57,23.59,120.72,11.0,4.2,CWA,E-A0015-001:115079,2026-11-20 17:42:54
2026-11-15 23:47:07,23.02,120.14,14.0,4.0,CWA,E-A0015-001:115080,2026-11-20 17:42:54
"""

# 合成事件：大地震剛發生（淺層 M6.8 與它的 USGS 重複）、餘震、深源 M6.3、去重的邊界（12 秒不算重複）、
# 範圍外、發布時間之後、深度缺值、M<m_ref、網格邊界上（lat = 26.0 在範圍內但不在任何一格）
T_SYN = "2026-12-03T06:15:00Z"
SYNTHETIC = [
    ("E-A0015-001:115090", "CWA", "2026-12-03T05:35:00.000Z", 23.95, 121.62, 12.0, 6.8),
    ("us7000syn1", "USGS", "2026-12-03T05:35:04.120Z", 23.98, 121.70, 10.0, 6.6),
    ("E-A0016-001:115201", "CWA", "2026-12-03T05:50:30.000Z", 24.02, 121.66, 8.5, 5.1),
    ("E-A0016-001:115202", "CWA", "2026-12-03T06:05:10.000Z", 23.90, 121.58, None, 4.4),
    ("E-A0016-001:115203", "CWA", "2026-12-03T06:10:00.000Z", 23.97, 121.64, 6.0, 3.2),
    ("us7000syn2", "USGS", "2026-12-03T04:15:00.500Z", 24.60, 122.10, 90.5, 6.3),
    ("us7000syn3", "USGS", "2026-12-03T03:00:12.000Z", 22.80, 120.40, 15.0, 4.2),
    ("E-A0015-001:115089", "CWA", "2026-12-03T03:00:00.000Z", 22.81, 120.41, 11.0, 4.3),
    ("us7000syn4", "USGS", "2026-12-02T12:00:00.000Z", 26.30, 121.50, 10.0, 4.6),
    ("E-A0015-001:115091", "CWA", "2026-12-03T06:20:00.000Z", 23.96, 121.63, 9.0, 4.9),
    ("us7000syn5", "USGS", "2026-11-30T10:00:00.250Z", 23.50, 119.00, 20.0, 4.0),
    ("us7000syn6", "USGS", "2026-12-01T00:00:00.000Z", 26.00, 121.20, 10.0, 4.5),
]

USGS_SAMPLE = (
    "time,latitude,longitude,depth,mag,magType,nst,gap,dmin,rms,net,id,updated,place,type,horizontalError,"
    "depthError,magError,magNst,status,locationSource,magSource\n"
    '2026-11-03T15:22:04.417Z,24.4281,121.8693,12.86,4.3,mb,45,93,0.512,0.71,us,us7000tva4,'
    '2026-11-04T15:30:12.040Z,"22 km SE of Yilan, Taiwan",earthquake,5.6,3.9,0.112,23,reviewed,us,us\n'
    '2026-11-06T00:37:40.000Z,22.662,121.1634,10,4.25,mb,30,110,1.2,0.8,us,us7000twdk,'
    '2026-11-07T01:00:00.000Z,"10 km E of Taitung City, Taiwan",earthquake,7.1,1.9,0.09,35,reviewed,us,us\n'
    '2026-11-09T21:05:59.999Z,23.1,121.4,,3.6,ml,,,,,us,us7000nodp,2026-11-09T22:00:00.000Z,'
    '"Taiwan region",earthquake,,,,,automatic,us,us\n')


def _cwa_record(no, origin, lat, lon, depth, mag, stations=2):
    info = {"OriginTime": origin, "Source": "中央氣象署",
            "Epicenter": {"Location": "花蓮縣政府南南東 21.4 公里 (位於花蓮縣壽豐鄉)", "EpicenterLatitude": lat,
                          "EpicenterLongitude": lon},
            "EarthquakeMagnitude": {"MagnitudeType": "芮氏規模", "MagnitudeValue": mag}}
    if depth is not ...:
        info["FocalDepth"] = depth
    rec = {"ReportType": "地震報告", "ReportColor": "綠色", "ReportContent": "11/16-07:47 嘉義縣義竹鄉發生規模4.0有感地震",
           "ReportImageURI": "https://example.invalid/report.png", "EarthquakeInfo": info,
           "Intensity": {"ShakingArea": [{"AreaDesc": "最大震度3級地區", "CountyName": "嘉義縣", "AreaIntensity": "3級",
                                          "EqStation": [{"StationName": f"測站{k}", "StationID": f"S{k:03d}",
                                                         "SeismicIntensity": "2級", "StationLatitude": 23.3,
                                                         "StationLongitude": 120.2,
                                                         "pga": {"EWComponent": 1.5, "NSComponent": 1.2,
                                                                 "VComponent": 0.4, "IntScaleValue": 2}}
                                                        for k in range(stations)]}]}}
    if no is not None:
        rec = {"EarthquakeNo": no, **rec}
    return rec


CWA_SAMPLE = json.dumps({"success": "true", "result": {"resource_id": "E-A0015-001"}, "records": {
    "datasetDescription": "地震報告", "Earthquake": [
        _cwa_record(115080, "2026-11-16 07:47:07", 23.02, 120.14, 14.0, 4.0),
        _cwa_record(115081, "2026-11-17T01:02:03+08:00", "23.5", "121.25", "8.3", "4.6"),
        _cwa_record(115082, "2026-11-18 12:00:00", 24.1, 121.7, ..., 3.9),          # 沒有 FocalDepth → NaN
        _cwa_record(115083, "壞掉的時間", 24.1, 121.7, 10.0, 4.1),                    # 解析失敗 → 跳過
        _cwa_record(None, "2026-11-19 03:04:05", 22.9, 120.3, 12.0, 3.5),            # 沒有編號 → 用 UTC 時間
        _cwa_record(115000, "2026-11-20 10:00:00", 23.3, 121.4, 9.0, 3.4),          # 小區域報告：編號都是 115000，
        _cwa_record(115000, "2026-11-21 11:30:15", 23.4, 121.5, 7.0, 3.6),          # 要加上時間才不會互相覆蓋
        {"EarthquakeNo": 115084, "EarthquakeInfo": {"OriginTime": "2026-11-19 05:00:00", "FocalDepth": 5.0,
                                                    "Epicenter": {"EpicenterLatitude": 24.0,
                                                                  "EpicenterLongitude": 121.0}}},  # 沒有規模 → 跳過
    ]}}, ensure_ascii=False)


def _sig(values):
    return [float(f"{float(v):.{SIG}g}") for v in values]


def _iso_ms(ts):
    return pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _utc_naive(s):
    return pd.Timestamp(s).tz_convert("UTC").tz_localize(None) if pd.Timestamp(s).tzinfo else pd.Timestamp(s)


def real_store():
    """真實累積檔 → Worker 的事件格式（id、source、time、lat、lon、depth、ml、fetched_at）。"""
    d = pd.read_csv(io.StringIO(REAL_STORE_CSV), parse_dates=["time", "fetched_at"])
    return [{"id": r.source_id, "source": r.source, "time": _iso_ms(r.time), "lat": float(r.lat), "lon": float(r.lon),
             "depth": None if pd.isna(r.depth) else float(r.depth), "ml": float(r.ml), "fetched_at": _iso_ms(r.fetched_at)}
            for r in d.itertuples()]


def synthetic_store():
    fetched = "2026-12-03T06:14:30.000Z"
    return real_store() + [{"id": i, "source": s, "time": t, "lat": la, "lon": lo, "depth": dp, "ml": m,
                            "fetched_at": fetched} for i, s, t, la, lo, dp, m in SYNTHETIC]


def store_frame(events):
    """Worker 的事件 → live_update 的累積檔欄位（不帶時區的 UTC）。"""
    if not events:
        return lu.typed(pd.DataFrame())
    df = pd.DataFrame({"time": [_utc_naive(e["time"]) for e in events],
                       "lat": [e["lat"] for e in events], "lon": [e["lon"] for e in events],
                       "depth": [np.nan if e["depth"] is None else e["depth"] for e in events],
                       "ml": [e["ml"] for e in events], "source": [e["source"] for e in events],
                       "source_id": [e["id"] for e in events],
                       "fetched_at": [_utc_naive(e["fetched_at"]) for e in events]})
    return lu.typed(df)


def run_case(name, events, t0, model, base_dir, params_override=None, matrices=("n_full", "n_bg")):
    t0 = _utc_naive(t0)
    params = lu.load_params(base_dir)
    if params_override:
        params = dict(params, params={**params["params"], **params_override})
    store = store_frame(events)
    base = lu.read_base_catalog(base_dir)
    catalog_end = pd.Timestamp(params["catalog_end"])
    prov, _, all_events = lu.provisional_and_events(store, base, catalog_end, t0, params["grid"])
    latest = lu.compute_hazard(all_events, params, t0)
    horizons = params["export_horizons_days"]
    out = {"name": name, "issued_at": ef._iso(t0), "events": events,
           "params_override": params_override or None,
           "merged_ids": sorted(str(x) for x in prov["source_id"]) if len(prov) else []}
    if "n_full" in matrices:
        out["n_full"] = [_sig(row) for row in np.column_stack([latest[f"n_ref_{T:.5f}d"] for T in horizons])]
    if "n_bg" in matrices:
        out["n_bg"] = [_sig(row) for row in np.column_stack([latest[f"n_bg_{T:.5f}d"] for T in horizons])]

    if params_override is None:
        # 近期地震與資料狀態：實際跑一次舊流程（live_update.update → hazard_core.load_snapshot → export_feed.build_feed）
        with tempfile.TemporaryDirectory() as tmp:
            store.to_csv(Path(tmp) / "provisional_events.csv", index=False, date_format="%Y-%m-%d %H:%M:%S.%f")
            status = lu.update(now=t0, base_dir=base_dir, live_dir=tmp, network=False, log=lambda *_: None)
            feed = ef.build_feed(hc.load_snapshot(tmp))
        ds = feed["data_status"]
        gap_days = max((t0 - catalog_end) / pd.Timedelta(days=1), 0.0)
        out["data_status"] = {"catalog_end": ds["catalog_end"], "gap_days": ds["gap_days"],
                              "n_provisional": ds["n_provisional"], "sources": ds["sources"],
                              "undercount_by_horizon": ebm.undercount_from_table(model, gap_days)}
        out["undercount_exact"] = ds["undercount_by_horizon"]
        out["recent"] = feed["recent"]
        out["n_provisional_by_source"] = status["n_provisional_by_source"]
    return out


def parse_cases():
    usgs = lu.parse_usgs_csv(USGS_SAMPLE)
    cwa = lu.parse_cwa_json(CWA_SAMPLE, "E-A0015-001")

    def rows(df):
        return [{"id": r.source_id, "source": r.source, "time": _iso_ms(r.time), "lat": float(r.lat),
                 "lon": float(r.lon), "depth": None if pd.isna(r.depth) else float(r.depth), "ml": float(r.ml)}
                for r in df.itertuples()]
    return {"usgs_csv": USGS_SAMPLE, "usgs_expected": rows(usgs),
            "cwa_dataset": "E-A0015-001", "cwa_json": CWA_SAMPLE, "cwa_expected": rows(cwa)}


def unit_cases():
    """個別函式的對照（除錯用）：高斯平滑、大森積分、高斯–勒讓德節點。"""
    rng = np.random.default_rng(20261122)
    field = np.zeros((7, 6))
    field[rng.integers(0, 7, 12), rng.integers(0, 6, 12)] += rng.random(12) * 5
    smooth = [{"sigma": s, "field": field.tolist(), "out": hz._smooth(field.copy(), s).tolist()} for s in (0.25, 0.5, 1.0, 2.0)]
    ages = [1e-4, 0.01, 0.5, 3.0, 40.0, 300.0]
    omori = [{"age": a, "T": T, "c": 0.01, "p": p, "tau": tau,
              "omori": float(hz.omori_integral(np.array([a]), T, 0.01, p)[0]),
              "decayed": float(hz.decayed_omori_integral(np.array([a]), T, 0.01, p, tau)[0])}
             for a in ages for T in (1 / 24, 3.0, 30.0) for p in (0.7, 1.0, 1.2) for tau in (0.1, 2.0)]
    x, w = np.polynomial.legendre.leggauss(48)
    return {"smooth": smooth, "omori": omori, "gl48": {"x": x.tolist(), "w": w.tolist()}}


def build(model_path, base_dir=lu.BASE_DIR):
    model = json.loads(Path(model_path).read_text(encoding="utf-8"))
    real, syn = real_store(), synthetic_store()
    cases = [
        run_case("real-2026-11-20 store at 2026-11-22T08:00Z", real, "2026-11-22T08:00:00Z", model, base_dir),
        run_case("synthetic big shallow + deep + duplicates", syn, T_SYN, model, base_dir),
        run_case("long gap (2027-06-30)", real, "2027-06-30T23:45:00Z", model, base_dir, matrices=("n_full",)),
        run_case("other branches: d_frac=1, young_days=0, deep_km=0", syn, T_SYN, model, base_dir,
                 params_override={"d_frac": 1.0, "young_days": 0.0, "deep_km": 0.0}, matrices=("n_full",)),
        run_case("no provisional events, 2026-10-01", [], "2026-10-01T00:00:00Z", model, base_dir,
                 matrices=("n_full",)),
        run_case("gap beyond the table (2027-11-01)", real, "2027-11-01T00:00:00Z", model, base_dir, matrices=()),
    ]
    return {"generated_by": "破專題 app/export_etas_parity.py", "tolerance": 1e-9,
            "model": model, "cases": cases, "parse": parse_cases(), "units": unit_cases()}


def build_live(model_path, url, base_dir=lu.BASE_DIR, get=lu._get):
    """線上驗證：抓 Worker 現在的 events.json，用同一個流程算答案（發布時間＝updated_at 取到 15 分鐘）。

    產生的檔案是那一刻真實資料的快照，放進 APP 的對照測試，證明「Cloudflare 上的真資料」手機算的也和 Python 一樣。
    """
    model = json.loads(Path(model_path).read_text(encoding="utf-8"))
    doc = json.loads(get(url))
    if doc.get("version") != 1 or not doc.get("updated_at"):
        raise ValueError("events.json 版本不對，或 Worker 還沒有成功抓到資料")
    t0 = _utc_naive(doc["updated_at"]).floor(lu.ISSUE_STEP)
    case = run_case(f"live {url} ({doc['updated_at']})", doc["events"], t0, model, base_dir)
    case["doc"] = doc
    return {"generated_by": "破專題 app/export_etas_parity.py --live", "tolerance": 1e-9, "source_url": url,
            "model_catalog_end": model["catalog_end"], "cases": [case]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="export_base_model.py 產生的 base_model.json")
    ap.add_argument("--data", default=str(lu.BASE_DIR))
    ap.add_argument("--out", required=True)
    ap.add_argument("--live", default=None, metavar="URL",
                    help="改成線上驗證：抓這個 events.json（Worker 的網址）產生單一案例的對照資料")
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = build_live(a.model, a.live, Path(a.data)) if a.live else build(a.model, Path(a.data))
    out.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print(f"對照資料：{out}（{out.stat().st_size // 1024} KB）")


if __name__ == "__main__":
    main()
