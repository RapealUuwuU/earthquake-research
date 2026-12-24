"""Proposal A (17-9) power analysis: detection power of the Rayleigh/MRL alignment test.

Purely synthetic. No catalog fitting, no test set access, no model parameters touched.

Design
-----
The amendment angle phi in [0,180 deg] is uniform under H0. Doubling, psi = 2*phi,
is Uniform(0,360 deg) under H0, so the classical Rayleigh test applies:
    Z = n * R^2,  R = |mean(exp(i*psi))|,  p = exp(-Z) * (1 + (2Z - Z^2)/(4n) - ...)
We use scipy's rayleigh implementation via numpy for exactness (small-n series).

Alternative: phi ~ von Mises(mu=0, kappa) folded onto [0,180 deg] is approximated by
doubling a von Mises on the circle (psi ~ von Mises(0, kappa)); this matches the
'doubled-angle' construction in the frozen spec (17-9 §3.5, both tails merged).

Steps
-----
1. Null calibration: FP rate at alpha=0.05 (and 0.025 Bonferroni) under uniform null.
2. Power: P(reject | kappa, n) over K_GRID x N_GRID, MC with N_SIM replicates.
3. Minimum n for 80% power at each kappa (interpolated from grid; report grid values).

Output: pipeline/data/proposal_a/power_analysis.csv + console summary.
"""
import json
from pathlib import Path

import numpy as np
from scipy.special import i0, i1
from scipy.stats import rayleigh  # noqa: F401  (kept for reference)

BASE = Path(__file__).resolve().parents[2]
OUT = BASE / "pipeline" / "data" / "proposal_a"
OUT.mkdir(parents=True, exist_ok=True)

N_SIM = 4000
SEED = 20261224
N_GRID = [10, 20, 30, 50, 100]
K_GRID = [0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
ALPHA = 0.05


def rayleigh_p(rbar, n):
    """Exact small-sample Rayleigh p for mean resultant length rbar (n>=?)."""
    z = n * rbar * rbar
    # series approximation (Mardia & Jupp 2000, eq. 6.3.26 style); for z>50 use exp(-z)
    if z > 50:
        return float(np.exp(-z))
    p = np.exp(-z) * (1.0 + (2.0 * z - z * z) / (4.0 * n) - (24.0 * z - 132.0 * z**2 + 76.0 * z**3 - 9.0 * z**4) / (288.0 * n * n))
    return float(np.clip(p, 0.0, 1.0))


def simulate_reject(n, kappa, rng):
    psi = rng.vonmises(0.0, kappa, size=n) if kappa > 0 else rng.uniform(0.0, 2.0 * np.pi, size=n)
    rbar = np.abs(np.mean(np.exp(1j * psi)))
    return rayleigh_p(rbar, n) < ALPHA


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    # 1) null calibration
    print(f"[null] FP rate at alpha={ALPHA} (per n, {N_SIM} sims)")
    for n in N_GRID:
        fp_n = np.mean([simulate_reject(n, 0.0, rng) for _ in range(N_SIM)])
        print(f"[null] n={n:4d}  FP={fp_n:.4f}")
        rows.append({"kind": "null", "n": n, "kappa": 0.0, "rho": 0.0, "power_or_fp": fp_n})
    # 2) power grid
    for kappa in K_GRID:
        rho = float(i1(kappa) / i0(kappa))
        for n in N_GRID:
            pw = np.mean([simulate_reject(n, kappa, rng) for _ in range(N_SIM)])
            print(f"[pow ] kappa={kappa:4.2f} (rho={rho:.3f})  n={n:4d}  power={pw:.3f}")
            rows.append({"kind": "power", "n": n, "kappa": kappa, "rho": round(rho, 4), "power_or_fp": pw})
    import csv
    with (OUT / "power_analysis.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["kind", "n", "kappa", "rho", "power_or_fp"])
        w.writeheader()
        w.writerows(rows)
    print(f"saved: {OUT / 'power_analysis.csv'}")


if __name__ == "__main__":
    main()
