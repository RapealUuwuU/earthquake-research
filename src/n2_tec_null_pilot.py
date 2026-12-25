# N-2 GNSS-TEC null calibration pilot (TASK-20261225-024 item 4)
# Pilot only: background days 2026-08-01..2026-09-30; event test window NOT opened.
# Implements frozen spec: specs/2026-12-25_n2_tec_prereg/N-2_GNSS-TEC_preregistration.md
import gzip
import math
import re
import statistics
from pathlib import Path

TEC_DIR = Path(r"C:\Users\asazile_uwu_furry520\AppData\Local\Temp\tec_pilot")
KP_FILE = TEC_DIR / "Kp_ap_Ap_SN_F107_since_1932.txt"

# IONEX v1 grid (frozen)
LATS = [87.5 - 2.5 * i for i in range(71)]
LONS = [-180.0 + 5.0 * j for j in range(72)]
N_LAT, N_LON = len(LATS), len(LONS)

def parse_ionex(path):
    """Return dict epoch_index -> 2D list [lat][lon] VTEC in TECU."""
    with gzip.open(path, "rt", errors="replace") as f:
        lines = f.readlines()
    days = {}
    i = 0
    cur_epoch = None
    cur_year = cur_doy = None
    while i < len(lines):
        line = lines[i]
        if "START OF TEC MAP" in line:
            cur_epoch = []
            i += 1
            continue
        if "EPOCH OF CURRENT MAP" in line and cur_epoch is not None:
            m = re.match(r"\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", line)
            y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            cur_key = (y, mo, d)
            i += 1
            # read 71 LAT blocks
            grid = []
            while i < len(lines) and "END OF TEC MAP" not in lines[i]:
                l = lines[i]
                if "LAT/LON1/LON2/DLON/H" in l:
                    i += 1
                    vals = []
                    while len(vals) < N_LON and i < len(lines):
                        vals += [float(v) for v in lines[i].split()]
                        i += 1
                    grid.append([v / 10.0 for v in vals])  # IONEX stores 0.1 TECU
                else:
                    i += 1
            days.setdefault(cur_key, []).append(grid)
            cur_epoch = None
            continue
        i += 1
    return days

def load_kp(path):
    kp = {}
    with open(path, "r", errors="replace") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            y, mo, d = int(p[0]), int(p[1]), int(p[2])
            kps = [float(v) for v in p[7:15]]
            ap = float(p[23])
            kp[(y, mo, d)] = (max(kps), ap)
    return kp

def doy_to_key(y, doy):
    import datetime
    dt = datetime.date(y, 1, 1) + datetime.timedelta(days=doy - 1)
    return (dt.year, dt.month, dt.day)

def main():
    # parse all available final GIM files
    daily = {}  # key -> list of epoch grids
    for f in sorted(TEC_DIR.glob("COD0OPSFIN_*.INX.gz")):
        m = re.match(r"COD0OPSFIN_(\d{4})(\d{3})0000", f.name)
        y, doy = int(m.group(1)), int(m.group(2))
        key = doy_to_key(y, doy)
        for k, grids in parse_ionex(f).items():
            daily[k] = grids
    print(f"parsed days: {len(daily)}")

    # daily mean map per day
    mean_map = {}
    epoch_counts = {}
    for k, grids in sorted(daily.items()):
        n_ep = len(grids)
        epoch_counts[k] = n_ep
        if n_ep < 20:
            continue
        mm = [[0.0] * N_LON for _ in range(N_LAT)]
        for g in grids:
            for a in range(N_LAT):
                row = g[a]
                mrow = mm[a]
                for b in range(N_LON):
                    mrow[b] += row[b]
        inv = 1.0 / n_ep
        mean_map[k] = [[v * inv for v in row] for row in mm]
    print(f"days with >=20 epochs: {len(mean_map)}")
    ec = list(epoch_counts.values())
    print(f"epochs/day: min={min(ec)} max={max(ec)}")

    kp = load_kp(KP_FILE)

    def is_storm(k):
        if k not in kp:
            return False
        kmax, ap = kp[k]
        return kmax >= 5.0 or ap >= 50.0

    keys = sorted(mean_map)
    key_idx = {k: i for i, k in enumerate(keys)}

    def baseline_stats(k):
        i = key_idx[k]
        win = keys[max(0, i - 15): i + 16]
        med = [[0.0] * N_LON for _ in range(N_LAT)]
        mad = [[0.0] * N_LON for _ in range(N_LAT)]
        for a in range(N_LAT):
            for b in range(N_LON):
                vals = [mean_map[w][a][b] for w in win]
                medv = statistics.median(vals)
                dev = [abs(v - medv) for v in vals]
                med[a][b] = medv
                mad[a][b] = statistics.median(dev)
        return med, mad

    target = [k for k in keys if (k[1], k[2]) >= (8, 1) and (k[1], k[2]) <= (9, 30) and k[0] == 2026]
    print(f"target background days (Aug-Sep 2026): {len(target)}")

    # storm exclusion (day itself or previous calendar day)
    import datetime
    storm_days = [k for k in keys if is_storm(k)]
    excluded = set()
    for k in storm_days:
        excluded.add(k)
        nxt = datetime.date(*k) + datetime.timedelta(days=1)
        excluded.add((nxt.year, nxt.month, nxt.day))
    print(f"storm days in window: {sorted(storm_days)}")
    print(f"excluded (incl. day after storm): {sorted(excluded)}")

    results = []
    for k in target:
        med, mad = baseline_stats(k)
        s_glob = None
        n_valid = 0
        for a in range(N_LAT):
            for b in range(N_LON):
                m = mad[a][b]
                if m == 0.0:
                    continue
                av = (mean_map[k][a][b] - med[a][b]) / (1.4826 * m)
                n_valid += 1
                if s_glob is None or av > s_glob:
                    s_glob = av
        storm = k in excluded
        results.append((k, s_glob, n_valid, storm))

    bg = [r for r in results if not r[3]]
    print(f"\nbackground days used (non-storm): {len(bg)} / {len(results)}")
    svals = sorted(r[1] for r in bg)
    n = len(svals)
    mean = sum(svals) / n
    sd = (sum((v - mean) ** 2 for v in svals) / (n - 1)) ** 0.5
    q95 = svals[math.ceil(0.95 * n) - 1]
    q99 = svals[math.ceil(0.99 * n) - 1]
    print(f"S_global (max MAD-normalized anomaly over all 5112 cells):")
    print(f"  n={n} mean={mean:.3f} sd={sd:.3f} min={svals[0]:.3f} max={svals[-1]:.3f}")
    print(f"  empirical 95% quantile (raw): {q95:.3f}")
    print(f"  empirical 99% quantile (raw): {q99:.3f}")

    # block bootstrap (block=7d), 1000 resamples, for 95% quantile stability
    import random
    random.seed(20261225)
    boots = []
    b = 7
    nb = math.ceil(n / b)
    blocks = [svals[i * b:(i + 1) * b] for i in range(nb)]
    for _ in range(1000):
        sample = []
        while len(sample) < n:
            sample += random.choice(blocks)
        sample = sample[:n]
        boots.append(sorted(sample)[math.ceil(0.95 * n) - 1])
    boots.sort()
    print(f"  block-bootstrap(7d, B=1000) 95% quantile: median={boots[500]:.3f} 5%={boots[50]:.3f} 95%={boots[950]:.3f}")

    print("\nper-day detail (storm-excluded days marked [storm, excluded]):")
    for k, s, nv, storm in results:
        tag = " [storm, excluded]" if storm else ""
        print(f"  {k[0]}-{k[1]:02d}-{k[2]:02d}: S_global={s:.3f} valid_cells={nv}{tag}")

if __name__ == "__main__":
    main()
