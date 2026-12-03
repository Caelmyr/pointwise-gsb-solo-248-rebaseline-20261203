"""Exact verification of the bench-11 joint fit and probe witness."""
import sys
from pathlib import Path
sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.optimize import minimize_scalar
from lbtask import (load, render, conds, wl_name, AXIS, OUT)

info, sci, sup = load("bench-11")
cs = conds(info)
print("rows:")
for i, c in enumerate(cs):
    print(f"  idx{i} frame {c[0]} plane={c[1]} wl={c[2]} dial={c[3]} {c[4]}")

obs = [sci[i].astype(np.int64) for i in range(4)]
labels = [f"{c[0]} {wl_name(c[2])} dial{c[3]:+g}" for c in cs]


def check(a, b, sign=+1, tag=""):
    print(f"\n=== a={a} b={b} probe_sign={sign:+d} {tag} ===")
    c0, r = a, a + b
    worst = 0
    for i, (fid, plane, lam, d0, lab) in enumerate(cs):
        d = sign * d0
        raw = render(0.0, c0 + d, r, lam, rounded=False)
        o = obs[i]
        line = f"  {labels[i]:22s} "
        for rname in ("floor_half", "rint", "trunc"):
            pred = render(0.0, c0 + d, r, lam, rounded=True, rounding=rname)
            err = pred - o
            mx = int(np.max(np.abs(err)))
            n1 = int(np.sum(np.abs(err) > 1))
            worst = max(worst, mx)
            line += f"|{rname}:max{mx},>1:{n1}| "
        rmse = float(np.sqrt(np.mean((raw - o.astype(float)) ** 2)))
        line += f"rawRMSE={rmse:.4f} ctrObs={o[AXIS,AXIS]:6d} ctrPred={render(0,c0+d,r,lam,rounded=True)[AXIS,AXIS]:6d}"
        print(line)
    print(f"  WORST max|err| over all frames/roundings(floor_half) = {worst}")


check(1080, 1515, +1, "JOINT SOLUTION")
check(1080, 1515, -1, "SIGN-REVERSED PROBE HYPOTHESIS")

# Independent per-frame absolute centre-OPD fit with b fixed at 1515 (r=2595).
print("\nIndependent per-frame centre-path fits (b fixed 1515):")
for i, (fid, plane, lam, d, lab) in enumerate(cs):
    o = obs[i].astype(float)
    sel = (sup[i] > 0) & (o > 200)

    def fun(cbase):
        raw = render(0.0, cbase + d, 2595.0, lam, rounded=False)
        return float(np.sqrt(np.mean((raw[sel] - o[sel]) ** 2)))

    res = minimize_scalar(fun, bounds=(600, 2000), method="bounded",
                          options={"xatol": 1e-7})
    print(f"  {labels[i]:22s} fitted base centre OPD c={res.x:9.4f} nm "
          f"(implied centre absolute {res.x + d:9.4f}, rmse {res.fun:.4f})")

# Phase rotation check from the recorded probe itself.
print("\nProbe phase rotations at +137 nm:")
for lam in (660.0, 850.0):
    print(f"  lambda={lam:g} nm: delta phase centre = "
          f"{137.0/lam:+.6f} cycles = {360*137.0/lam:+.3f} deg")
