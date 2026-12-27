# N-2 GNSS-TEC full test (TASK-20261225-025 item 1) — opened per Xie approval in _25.
# Implements frozen spec: specs/2026-12-25_n2_tec_prereg/N-2_GNSS-TEC_preregistration.md
# NO parameter tuning after test opens. Failures are recorded, not adjusted.
#
# Data acquisition notes (frozen spec section 3.1 says full_listing.csv; that listing URL is 404).
# Verified 2026-12-26 against aiub.unibe.ch S3 bucket (anonymous list, prefix CODE/):
#   1998-2022: CODG{doy:03d}0.{yy:02d}I.Z  (legacy IONEX, unix compress .Z, LZW)
#   2023-2025: COD0OPSFIN_{YYYY}{DDD:03d}0000_01D_01H_GIM.INX.gz (gzip)
# Both verified to contain the same IONEX v1 grid layout used by the pilot parser.
# .Z decompression uses the `unlzw3` package (installed to %TEMP%\pylibs at run time).
# Raw GIM files are NEVER written to disk (parse from memory) — CODE redistribution terms.
import gzip
import io
import json
import math
import re
import sys
import time
import urllib.request
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

UL = Path(os.environ.get("TEMP", ".")) / "pylibs2"  # %TEMP%\pylibs 內的 unlzw3 毀損（僅剩 tests），改用 pylibs2 重裝 2026-12-27
if UL.exists() and str(UL) not in sys.path:
    sys.path.insert(0, str(UL))
import unlzw3  # noqa: E402

WORK = Path(os.environ.get("TEMP", ".")) / "tec_test"
KP_FILE = Path(os.environ.get("TEMP", ".")) / "tec_pilot" / "Kp_ap_Ap_SN_F107_since_1932.txt"
MEMMAP = WORK / "n2_mean_maps.f32"
PROGRESS = WORK / "n2_progress.json"
DATES_TXT = WORK / "n2_dates.txt"

# IONEX v1 grid (frozen)
LATS = [87.5 - 2.5 * i for i in range(71)]
LONS = [-180.0 + 5.0 * j for j in range(72)]
N_LAT, N_LON = len(LATS), len(LONS)
N_CELLS = N_LAT * N_LON

def build_days():
    import datetime
    start = datetime.date(1998, 5, 1)   # CODE GIMs start 1998-05 (spec section 2)
    end = datetime.date(2025, 12, 31)   # spec sample bound
    days = []
    d = start
    while d <= end:
        days.append(d)
        d += datetime.timedelta(days=1)
    return days

def file_url_and_kind(d):
    doy = d.timetuple().tm_yday
    yy = d.year % 100
    if d.year >= 2023:
        name = f"COD0OPSFIN_{d.year}{doy:03d}0000_01D_01H_GIM.INX.gz"
        return f"https://download.aiub.unibe.ch/CODE/{d.year}/{name}", "gz", name
    name = f"CODG{doy:03d}0.{yy:02d}I.Z"
    return f"https://download.aiub.unibe.ch/CODE/{d.year}/{name}", "z", name

def parse_ionex_text(text):
    days = {}
    lines = text.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if "START OF TEC MAP" in line:
            i += 1
            # epoch line
            m = re.match(r"\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", lines[i])
            cur_key = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
            i += 1
            grid = []
            while i < n and "END OF TEC MAP" not in lines[i]:
                l = lines[i]
                if "LAT/LON1/LON2/DLON/H" in l:
                    i += 1
                    vals = []
                    try:
                        while len(vals) < N_LON and i < n:
                            vals += [float(v) for v in lines[i].split()]
                            i += 1
                    except ValueError:
                        break
                    if len(vals) >= N_LON:
                        grid.append([v / 10.0 for v in vals[:N_LON]])
                else:
                    i += 1
            if len(grid) == N_LAT:
                days.setdefault(cur_key, []).append(np.array(grid, dtype=np.float32))
            continue
        i += 1
    return days

def fetch_one(d):
    doy = d.timetuple().tm_yday
    cands = [file_url_and_kind(d)]
    alt = (f"https://download.aiub.unibe.ch/CODE/{d.year}/COD0OPSFIN_{d.year}{doy:03d}0000_01D_01H_GIM.INX.gz",
           "gz",
           f"COD0OPSFIN_{d.year}{doy:03d}0000_01D_01H_GIM.INX.gz")
    if alt not in cands:
        cands.append(alt)  # late-2022 legacy naming gap; spec section 3.1 final product
    last_err = "unreachable"
    for url, kind, name in cands:
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "n2-tec-test/1.0 (research; contact: local)"})
                with urllib.request.urlopen(req, timeout=90) as r:
                    raw = r.read()
                days = parse_ionex_text(
                    (gzip.decompress(raw) if kind == "gz" else unlzw3.unlzw(raw)).decode("ascii", "replace")
                )
                key = (d.year, d.month, d.day)
                grids = days.get(key)
                if not grids:
                    # some files carry only next-day 00:00 epochs; treat as missing
                    return d.isoformat(), None, f"no-epoch-for-date ({name})"
                if len(grids) < 10:
                    return d.isoformat(), None, f"only-{len(grids)}-epochs ({name})"
                # Pre-2014 CODE final GIMs are 2-hourly (12 epochs/day); 2015+ are 1-hourly.
                # Daily mean uses available epochs (spec: mean, not max). Recorded in report.
                mm = np.mean(np.stack(grids), axis=0).astype(np.float32)
                return d.isoformat(), mm, None
            except Exception as e:  # noqa: BLE001 - record and retry
                err = f"{type(e).__name__}: {e}"
                last_err = f"{err} ({name})"
                if "404" in err:
                    break  # try next candidate
                if attempt == 2:
                    break
                time.sleep(2 * (attempt + 1))
    return d.isoformat(), None, last_err

def cmd_download():
    WORK.mkdir(parents=True, exist_ok=True)
    days = build_days()
    if not DATES_TXT.exists():
        DATES_TXT.write_text("\n".join(d.isoformat() for d in days), encoding="utf-8")
    progress = json.loads(PROGRESS.read_text(encoding="utf-8")) if PROGRESS.exists() else {}
    todo = [d for d in days if progress.get(d.isoformat()) != "ok"]
    print(f"total days {len(days)}, todo {len(todo)}", flush=True)
    if not MEMMAP.exists():
        mm = np.full((len(days), N_LAT, N_LON), np.nan, dtype=np.float32)
        mm.tofile(MEMMAP)
        del mm
    arr = np.memmap(MEMMAP, dtype=np.float32, mode="r+", shape=(len(days), N_LAT, N_LON))
    date_idx = {d.isoformat(): i for i, d in enumerate(days)}
    done = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=6) as ex:
        for iso, mm, err in ex.map(fetch_one, todo):
            i = date_idx[iso]
            if mm is not None:
                arr[i] = mm
                progress[iso] = "ok"
            else:
                progress[iso] = f"missing:{err}"
            done += 1
            if done % 50 == 0:
                arr.flush()
                PROGRESS.write_text(json.dumps(progress), encoding="utf-8")
                el = time.time() - t0
                rate = done / el
                left = (len(todo) - done) / rate if rate else 0
                print(f"[{done}/{len(todo)}] {iso} {'ok' if mm is not None else err} | eta {left/3600:.2f}h", flush=True)
    arr.flush()
    PROGRESS.write_text(json.dumps(progress), encoding="utf-8")
    n_ok = sum(1 for v in progress.values() if v == "ok")
    print(f"download phase done: ok={n_ok}/{len(days)}", flush=True)

def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))

def load_kp():
    kp = {}
    with open(KP_FILE, "r", errors="replace") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            y, mo, d = int(p[0]), int(p[1]), int(p[2])
            kps = [float(v) for v in p[7:15]]
            ap = float(p[23])
            kp[(y, mo, d)] = (max(kps), ap)
    return kp

def is_storm(kp, k):
    import datetime
    cur = kp.get(k)
    if cur and (cur[0] >= 5.0 or cur[1] >= 50.0):
        return True
    prev = (datetime.date(*k) - datetime.timedelta(days=1))
    pk = (prev.year, prev.month, prev.day)
    pcur = kp.get(pk)
    return bool(pcur and (pcur[0] >= 5.0 or pcur[1] >= 50.0))

def cmd_analyze():
    days = build_days()
    progress = json.loads(PROGRESS.read_text(encoding="utf-8"))
    arr = np.memmap(MEMMAP, dtype=np.float32, mode="r", shape=(len(days), N_LAT, N_LON))
    V = np.array(arr).reshape(len(days), N_CELLS)
    valid = np.array([progress.get(d.isoformat()) == "ok" for d in days])
    idx_map = {d.isoformat(): i for i, d in enumerate(days)}
    print(f"days total={len(days)} valid={valid.sum()}", flush=True)

    cols = [f"{a}_{b}" for a in range(N_LAT) for b in range(N_LON)]
    df = pd.DataFrame(V, index=pd.Index([d.isoformat() for d in days], name="date"), columns=cols)
    print("rolling MED ...", flush=True)
    MED = df.rolling(31, center=True, min_periods=1).median()
    print("rolling MAD ...", flush=True)
    resid = df - MED
    MAD = resid.abs().rolling(31, center=True, min_periods=1).median()
    with np.errstate(invalid="ignore", divide="ignore"):
        A = resid / (1.4826 * MAD.replace(0.0, np.nan))
    S_global = A.max(axis=1, skipna=True)
    print("A matrix built", flush=True)

    kp = load_kp()
    keys = [(d.year, d.month, d.day) for d in days]
    storm = np.array([is_storm(kp, k) for k in keys])

    blank = pd.read_csv(WORK / "blank_m60.csv")
    bev = pd.to_datetime(blank["time"], utc=True).dt.tz_localize(None)
    clearance = np.zeros(len(days), dtype=bool)
    bev_dates = bev.dt.date.values
    day_dates = pd.to_datetime(df.index).values.astype("datetime64[D]")  # pandas 3: 字串 index，不用 astype datetime64[D]
    for bd in bev_dates:
        d0 = np.datetime64(bd, "D") - np.timedelta64(10, "D")
        d1 = np.datetime64(bd, "D") + np.timedelta64(30, "D")
        clearance |= (day_dates >= d0) & (day_dates <= d1)
    print(f"storm days={storm.sum()} clearance days={clearance.sum()}", flush=True)

    bg_mask = valid & ~storm & ~clearance
    bg_S = S_global[bg_mask].dropna().values
    n_bg = len(bg_S)
    print(f"background days used: {n_bg}", flush=True)
    EMPTY_BG = n_bg == 0
    if EMPTY_BG:
        print("WARNING: frozen background definition yields N_bg=0 (global M>=6.0 every ~3 days; -10/+30d clearance covers all); q95/bootstrap/binomial NOT computable; descriptive-only outputs", flush=True)
    if EMPTY_BG:
        q95 = float("nan")
        q99 = float("nan")
        boot = {3: None, 7: None, 15: None}
    else:
        s_sorted = np.sort(bg_S)
        q95 = s_sorted[math.ceil(0.95 * n_bg) - 1]
        q99 = s_sorted[math.ceil(0.99 * n_bg) - 1]
        print(f"S_global background: mean={bg_S.mean():.3f} sd={bg_S.std(ddof=1):.3f} min={bg_S.min():.3f} max={bg_S.max():.3f}")
        print(f"raw q95={q95:.3f} q99={q99:.3f}")

        rng = np.random.default_rng(20261225)
        boot = {}
        for b in (3, 7, 15):
            nb = math.ceil(n_bg / b)
            blocks = [s_sorted[i * b:(i + 1) * b] for i in range(nb)]
            q = []
            for _ in range(10000):
                idx_b = rng.integers(0, nb, nb)
                sample = np.concatenate([blocks[i] for i in idx_b])[:n_bg]
                q.append(np.sort(sample)[math.ceil(0.95 * n_bg) - 1])
            q = np.array(sorted(q))
            boot[b] = q
            print(f"block={b}d B=10000: q95 median={np.median(q):.3f} 5%={q[int(0.05*len(q))]:.3f} 95%={q[int(0.95*len(q))]:.3f}")


    ev = pd.read_csv(WORK / "events_m65.csv")
    ev_time = pd.to_datetime(ev["time"], utc=True).dt.tz_localize(None)
    cell_lat = np.array([87.5 - 2.5 * i for i in range(N_LAT)])
    cell_lon = np.array([-180.0 + 5.0 * j for j in range(N_LON)])
    CLAT = np.repeat(cell_lat, N_LON)
    CLON = np.tile(cell_lon, N_LAT)
    r = 6371.0088
    A_np = A.values.astype(np.float32)
    rows = []
    for k in range(len(ev)):
        t = ev_time.iloc[k]
        edate = t.date()
        lat, lon, mag = ev["latitude"].iloc[k], ev["longitude"].iloc[k], ev["mag"].iloc[k]
        p1 = math.radians(lat)
        a = np.sin(np.radians(CLAT - lat) / 2) ** 2 + math.cos(p1) * np.cos(np.radians(CLAT)) * np.sin(np.radians(CLON - lon) / 2) ** 2
        dist = 2 * r * np.arcsin(np.sqrt(a))
        mask = dist <= 1000.0
        vals = []
        storm_flag = False
        for delta in range(5, 0, -1):
            dd = np.datetime64(edate, "D") - np.timedelta64(delta, "D")
            iso = str(dd)[:10]
            j = idx_map.get(iso)
            if j is None or not valid[j]:
                vals.append(np.nan)
                continue
            if storm[j]:
                storm_flag = True
            vals.append(float(np.nanmax(A_np[j][mask])))
        s_valid = [s for s in vals if not np.isnan(s)]
        s_event = max(s_valid) if s_valid else np.nan
        if np.isnan(s_event):
            pval = np.nan
            detected = False
        else:
            if EMPTY_BG:
                pval = np.nan
                detected = False
            else:
                pval = (1 + int(np.sum(bg_S >= s_event))) / (n_bg + 1)
                detected = s_event > q95
        rows.append(dict(date=edate.isoformat(), lat=lat, lon=lon, mag=mag,
                         s_dm5=vals[0], s_dm4=vals[1], s_dm3=vals[2], s_dm2=vals[3], s_dm1=vals[4],
                         n_days=len(s_valid), s_event=s_event, p_value=pval,
                         detected_q95=bool(detected), storm_in_window=storm_flag))
    res = pd.DataFrame(rows)
    out_csv = Path(r"C:\Users\asazile_uwu_furry520\earthquake-research\results\2026-12-25_n2_tec_test_events.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_csv, index=False)
    if EMPTY_BG:
        ev_ = res.dropna(subset=["s_event"])
        sens = ev_[~ev_["storm_in_window"]]
        summary = dict(n_days=int(len(days)), n_valid=int(valid.sum()), n_bg=0,
                       storm_days=int(storm.sum()), clearance_days=int(clearance.sum()),
                       frozen_note="background empty under frozen definition (global M>=6.0, -10/+30d clearance); q95/q99/bootstrap/binomial/p-values NOT computable; descriptive only; spec unchanged; awaiting verdict",
                       s_global_mean=None, s_global_sd=None, s_global_min=None, s_global_max=None,
                       q95_raw=None, q99_raw=None, q95_boot7_median=None, q95_boot3_median=None, q95_boot15_median=None,
                       events_total=int(len(res)), events_evaluable=int(len(ev_)),
                       detected=None, binomial_p=None, median_p=None, n_p_lt_005=None, n_p_lt_001=None,
                       sens_excl_storm_n=int(len(sens)), sens_excl_storm_detected=None,
                       s_event_median=float(ev_["s_event"].median()), s_event_max=float(ev_["s_event"].max()))
        (WORK / "n2_test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"events total={len(res)} evaluable={len(ev_)}; background empty - descriptive only")
        print(f"s_event median={ev_['s_event'].median():.3f} max={ev_['s_event'].max():.3f}; sensitivity(excl storm-window) n={len(sens)}")
        print("summary written to", WORK / "n2_test_summary.json")
        return

    ev_ = res.dropna(subset=["s_event"])
    n_ev = len(ev_)
    n_det = int(ev_["detected_q95"].sum())
    from scipy.stats import binomtest
    bt = binomtest(n_det, n_ev, 0.05, alternative="greater") if n_ev else None
    print(f"events total={len(res)} evaluable={n_ev} detected(S_event>q95={q95:.3f})={n_det} ({100*n_det/max(n_ev,1):.2f}%)")
    if bt:
        print(f"binomial test vs 5% (interpretation): p={bt.pvalue:.4g}")
    print(f"median p_value={ev_['p_value'].median():.4f}; #p<0.05={int((ev_['p_value']<0.05).sum())}; #p<0.01={int((ev_['p_value']<0.01).sum())}")
    sens = ev_[~ev_["storm_in_window"]]
    n_det2 = int(sens["detected_q95"].sum())
    print(f"sensitivity excl. storm-window events: n={len(sens)} detected={n_det2} ({100*n_det2/max(len(sens),1):.2f}%)")
    summary = dict(n_days=int(len(days)), n_valid=int(valid.sum()), n_bg=int(n_bg),
                   s_global_mean=float(bg_S.mean()), s_global_sd=float(bg_S.std(ddof=1)),
                   s_global_min=float(bg_S.min()), s_global_max=float(bg_S.max()),
                   q95_raw=float(q95), q99_raw=float(q99),
                   q95_boot7_median=float(np.median(boot[7])),
                   q95_boot3_median=float(np.median(boot[3])),
                   q95_boot15_median=float(np.median(boot[15])),
                   events_total=int(len(res)), events_evaluable=int(n_ev),
                   detected=n_det, binomial_p=float(bt.pvalue) if bt else None,
                   median_p=float(ev_["p_value"].median()),
                   n_p_lt_005=int((ev_["p_value"] < 0.05).sum()),
                   n_p_lt_001=int((ev_["p_value"] < 0.01).sum()),
                   sens_excl_storm_n=int(len(sens)), sens_excl_storm_detected=n_det2)
    (WORK / "n2_test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("summary written to", WORK / "n2_test_summary.json")

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "download"
    if mode == "download":
        cmd_download()
    elif mode == "analyze":
        cmd_analyze()
    else:
        raise SystemExit(f"unknown mode {mode}")

if __name__ == "__main__":
    main()


