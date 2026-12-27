# N-2 GNSS-TEC regional-clearance null (v2) — implements frozen spec:
#   specs/2026-12-27_n2_tec_prereg_regional/N-2_GNSS-TEC_preregistration_regional_v2.md
# v1 (n2_tec_test.py) untouched. NO tuning after freeze; failures recorded, not adjusted.
# A-matrix pipeline identical to v1 (pandas rolling 31d, center=True, 1.4826*MAD).
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from n2_tec_test import (  # noqa: E402
    DATES_TXT, KP_FILE, MEMMAP, PROGRESS, WORK,
    LATS, LONS, N_LAT, N_LON, N_CELLS,
    build_days, haversine_km, load_kp, is_storm,
)

RESULTS = Path(__file__).resolve().parent.parent / "results"
RNG_SEED = 20261227
N_BOOT = 1000  # spec: B=1,000, exploratory, R=1000 only

def build_A():
    days = build_days()
    progress = json.loads(PROGRESS.read_text(encoding="utf-8"))
    arr = np.memmap(MEMMAP, dtype=np.float32, mode="r", shape=(len(days), N_LAT, N_LON))
    V = np.array(arr).reshape(len(days), N_CELLS)
    valid = np.array([progress.get(d.isoformat()) == "ok" for d in days])
    idx_map = {d.isoformat(): i for i, d in enumerate(days)}
    cols = [f"{a}_{b}" for a in range(N_LAT) for b in range(N_LON)]
    df = pd.DataFrame(V, index=pd.Index([d.isoformat() for d in days], name="date"), columns=cols)
    print("rolling MED ...", flush=True)
    MED = df.rolling(31, center=True, min_periods=1).median()
    print("rolling MAD ...", flush=True)
    resid = df - MED
    MAD = resid.abs().rolling(31, center=True, min_periods=1).median()
    with np.errstate(invalid="ignore", divide="ignore"):
        A = resid / (1.4826 * MAD.replace(0.0, np.nan))
    print("A matrix built", flush=True)
    return days, valid, idx_map, A

def analyze_R(A, days, valid, idx_map, storm, blank_t, blank_lat, blank_lon, events, R, bootstrap=False):
    A_np = A.values.astype(np.float32)
    cell_lat = np.array([87.5 - 2.5 * i for i in range(N_LAT)])
    cell_lon = np.array([-180.0 + 5.0 * j for j in range(N_LON)])
    CLAT = np.repeat(cell_lat, N_LON)
    CLON = np.tile(cell_lon, N_LAT)
    day_dates = pd.to_datetime([d.isoformat() for d in days]).values.astype("datetime64[D]")
    ev_time = pd.to_datetime(events["time"], utc=True).dt.tz_localize(None)
    rows = []
    rng = np.random.default_rng(RNG_SEED)
    t_start = time.time()
    for k in range(len(events)):
        t = ev_time.iloc[k]
        edate = t.date()
        lat, lon, mag = events["latitude"].iloc[k], events["longitude"].iloc[k], events["mag"].iloc[k]
        # cells within R of this epicenter
        p1 = math.radians(lat)
        a = np.sin(np.radians(CLAT - lat) / 2) ** 2 + math.cos(p1) * np.cos(np.radians(CLAT)) * np.sin(np.radians(CLON - lon) / 2) ** 2
        dist = 2 * 6371.0088 * np.arcsin(np.sqrt(a))
        mask = dist <= float(R)
        cols = np.flatnonzero(mask)
        S_all = np.nanmax(A_np[:, cols], axis=1)
        # event window D-5..D-1
        vals, storm_flag = [], False
        for delta in range(5, 0, -1):
            dd = np.datetime64(edate, "D") - np.timedelta64(int(delta), "D")
            iso = str(dd)[:10]
            j = idx_map.get(iso)
            if j is None or not valid[j]:
                vals.append(np.nan)
                continue
            if storm[j]:
                storm_flag = True
            vals.append(float(S_all[j]))
        s_valid = [s for s in vals if not np.isnan(s)]
        s_event = max(s_valid) if s_valid else np.nan
        # per-event regional clearance: no M>=6.0 within R of epicenter in [d-10, d+30]
        bd = np.array([haversine_km(lat, lon, la, lo) for la, lo in zip(blank_lat, blank_lon)])
        near_idx = np.flatnonzero(bd <= float(R))
        excluded = np.zeros(len(days), dtype=bool)
        for bi in near_idx:
            b = blank_t[bi]
            d0, d1 = b - np.timedelta64(10, "D"), b + np.timedelta64(30, "D")
            excluded |= (day_dates >= d0) & (day_dates <= d1)
        bg_mask = valid & ~storm & ~excluded
        bg_S = S_all[bg_mask]
        bg_S = bg_S[~np.isnan(bg_S)]
        n_bg = int(len(bg_S))
        if n_bg > 0:
            s_sorted = np.sort(bg_S)
            q95 = float(s_sorted[math.ceil(0.95 * n_bg) - 1])
            p_val = float((1 + int(np.sum(bg_S >= s_event))) / (n_bg + 1)) if not np.isnan(s_event) else np.nan
            detected = bool(s_event > q95) if not np.isnan(s_event) else False
        else:
            q95, p_val, detected = np.nan, np.nan, False
        row = dict(date=edate.isoformat(), lat=lat, lon=lon, mag=mag,
                   s_dm5=vals[0], s_dm4=vals[1], s_dm3=vals[2], s_dm2=vals[3], s_dm1=vals[4],
                   n_days=len(s_valid), s_event=s_event, n_bg=n_bg, q95=q95,
                   p_value=p_val, detected_q95=detected, storm_in_window=storm_flag)
        if bootstrap and n_bg > 0:
            blocks = [s_sorted[i:i + 7] for i in range(0, n_bg, 7)]
            nb = len(blocks)
            qs = np.empty(N_BOOT)
            kth = math.ceil(0.95 * n_bg) - 1
            for b in range(N_BOOT):
                pick = rng.integers(0, nb, nb)
                sample = np.empty(sum(len(blocks[i]) for i in pick))
                pos = 0
                for i in pick:
                    bi = blocks[i]
                    sample[pos:pos + len(bi)] = bi
                    pos += len(bi)
                qs[b] = np.partition(sample[:n_bg], kth)[kth]
            row["q95_boot_median"] = float(np.median(qs))
            row["q95_boot_p05"] = float(np.quantile(qs, 0.05))
            row["q95_boot_p95"] = float(np.quantile(qs, 0.95))
        rows.append(row)
        if (k + 1) % 100 == 0:
            print(f"R={R} {k+1}/{len(events)} ({time.time()-t_start:.0f}s)", flush=True)
    res = pd.DataFrame(rows)
    ev_ = res.dropna(subset=["s_event"])
    n_ev = len(ev_)
    n_det = int(ev_["detected_q95"].sum())
    from scipy.stats import binomtest
    bt = binomtest(n_det, n_ev, 0.05, alternative="greater") if n_ev else None
    sens = ev_[~ev_["storm_in_window"]]
    n_det2 = int(sens["detected_q95"].sum())
    summary = dict(R=R, events_total=int(len(res)), events_evaluable=int(n_ev),
                   n_bg_median=float(ev_["n_bg"].median()) if n_ev else None,
                   q95_median=float(ev_["q95"].median()) if n_ev else None,
                   s_event_median=float(ev_["s_event"].median()) if n_ev else None,
                   detected=n_det, detected_frac=float(n_det / n_ev) if n_ev else None,
                   binomial_p=float(bt.pvalue) if bt else None,
                   median_p=float(ev_["p_value"].median()) if n_ev else None,
                   n_p_lt_005=int((ev_["p_value"] < 0.05).sum()) if n_ev else None,
                   n_p_lt_001=int((ev_["p_value"] < 0.01).sum()) if n_ev else None,
                   sens_excl_storm_n=int(len(sens)), sens_excl_storm_detected=n_det2)
    if bootstrap:
        summary["q95_boot_median_median"] = float(ev_["q95_boot_median"].median()) if n_ev else None
        summary["q95_boot_jaccard_note"] = "B=1000, exploratory, threshold stability only"
    return res, summary

def main():
    days, valid, idx_map, A = build_A()
    kp = load_kp()
    keys = [(d.year, d.month, d.day) for d in days]
    storm = np.array([is_storm(kp, k) for k in keys])
    blank = pd.read_csv(WORK / "blank_m60.csv")
    blank_t = pd.to_datetime(blank["time"], utc=True).dt.tz_localize(None).values.astype("datetime64[D]")
    blank_lat = blank["latitude"].values
    blank_lon = blank["longitude"].values
    events = pd.read_csv(WORK / "events_m65.csv")
    print(f"days={len(days)} valid={valid.sum()} storm={storm.sum()} events={len(events)} blanks={len(blank)}", flush=True)
    summaries = {}
    RESULTS.mkdir(parents=True, exist_ok=True)
    for R, boot in ((1000, True), (350, False), (1500, False)):  # 1000=primary (frozen), others exploratory
        res, summ = analyze_R(A, days, valid, idx_map, storm, blank_t, blank_lat, blank_lon, events, R, bootstrap=boot)
        if R == 1000:
            out_csv = RESULTS / "2026-12-27_n2_tec_v2_events.csv"
        else:
            out_csv = RESULTS / f"2026-12-27_n2_tec_v2_events_R{R}.csv"
        res.to_csv(out_csv, index=False)
        summaries[str(R)] = summ
        print(f"R={R}: evaluable={summ['events_evaluable']} detected={summ['detected']} ({summ['detected_frac']:.4f}) binomial_p={summ['binomial_p']:.4g}", flush=True)
    (WORK / "n2_v2_summary.json").write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    print("summary written to", WORK / "n2_v2_summary.json")

if __name__ == "__main__":
    main()
