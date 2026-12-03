"""Compute per-band trustworthy usable stroke ranges and the joint decision."""
import sys
from pathlib import Path
sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from lbtask import onaxis_ratio, BANDS, STROKE_LO, STROKE_HI, MIN_ONAX, OUT

A, B = 1080.0, 1515.0
R = A + B  # 2595 nm right absolute


def curve(wl, n=24001):
    d = np.linspace(STROKE_LO, STROKE_HI, n)
    s = np.array([onaxis_ratio(A, R, wl, float(x)) for x in d])
    return d, s


def intervals(d, s, thr=MIN_ONAX):
    """Half-open contiguous ranges (inclusive-ish) where s>=thr."""
    ok = s >= thr
    out = []
    i = 0
    n = len(d)
    step = d[1] - d[0]
    while i < n:
        if ok[i]:
            j = i
            while j + 1 < n and ok[j + 1]:
                j += 1
            out.append((d[i] - step / 2, d[j] + step / 2,
                        float(s[i:j + 1].max()), float(d[i:j + 1][np.argmax(s[i:j + 1])])))
            i = j + 1
        else:
            i += 1
    return out


results = {}
for name, wl in BANDS.items():
    d, s = curve(wl)
    results[name] = (d, s)
    iv = intervals(d, s)
    imax = int(np.argmax(s))
    print(f"\n=== {name} lambda={wl:g} nm  (c0={A}, r={R}) ===")
    print(f"  global max S={s[imax]:.6f} at delta={d[imax]:+.3f} nm")
    print(f"  samples at return dials: S(+217.5)={onaxis_ratio(A,R,wl,217.5):.6f} "
          f"S(-207.5)={onaxis_ratio(A,R,wl,-207.5):.6f}")
    print(f"  intervals S>={MIN_ONAX}:")
    for lo, hi, mx, at in iv:
        print(f"    delta in [{lo:8.2f}, {hi:8.2f}] nm  (width {hi-lo:6.2f})  "
              f"peak {mx:.4f} @ {at:+.2f}")
    # exact threshold crossings via fine scan + brent
    for lo, hi, _, _ in iv:
        # refine boundaries
        def f(x):
            return onaxis_ratio(A, R, wl, x) - MIN_ONAX
        from scipy.optimize import brentq
        try:
            xlo = brentq(f, lo - 1, lo + 1, xtol=1e-9)
        except Exception:
            xlo = lo
        try:
            xhi = brentq(f, hi - 1, hi + 1, xtol=1e-9)
        except Exception:
            xhi = hi
        print(f"      refined crossings: [{xlo:+.4f}, {xhi:+.4f}]")

# Joint intersection of feasible sets
db, sb = results["blue"]; dn, sn = results["nir"]
# common grid
d共同 = np.linspace(STROKE_LO, STROKE_HI, 120001)
sb2 = np.array([onaxis_ratio(A, R, BANDS["blue"], float(x)) for x in d共同])
sn2 = np.array([onaxis_ratio(A, R, BANDS["nir"], float(x)) for x in d共同])
both = (sb2 >= MIN_ONAX) & (sn2 >= MIN_ONAX)
print("\n=== JOINT (both bands >=0.90) ===")
if both.any():
    iv = intervals(d共同, both.astype(float), 0.5)
    for lo, hi, _, _ in iv:
        seg = slice(np.searchsorted(d共同, lo), np.searchsorted(d共同, hi) + 1)
        i = np.argmin(np.maximum(1 - sb2[seg], 1 - sn2[seg]))  # not used
        # best balanced point: maximize min(Sb,Sn)
        mm = np.minimum(sb2, sn2)
        k = int(np.argmax(mm))
        print(f"  joint interval approx [{lo:.3f},{hi:.3f}]")
        print(f"  best balanced delta={d共同[k]:+.3f}: S_blue={sb2[k]:.5f} S_nir={sn2[k]:.5f} "
              f"min={mm[k]:.5f}")
else:
    mm = np.minimum(sb2, sn2)
    k = int(np.argmax(mm))
    print("  NO delta satisfies both bands at 0.90 in [-300,300].")
    print(f"  best compromise delta={d共同[k]:+.3f}: S_blue={sb2[k]:.5f} "
          f"S_nir={sn2[k]:.5f} min={mm[k]:.5f}")
    # For each band's own optimum, report the OTHER band's loss.
    for name, s in (("blue", sb2), ("nir", sn2)):
        kk = int(np.argmax(s))
        other = "nir" if name == "blue" else "blue"
        so = sn2[kk] if other == "nir" else sb2[kk]
        print(f"  choose {name}-opt delta={d共同[kk]:+.2f}: S_{name}={s[kk]:.5f} "
              f"-> S_{other}={so:.5f} (loss vs its max "
              f"{sn2.max() if other=='nir' else sb2.max():.5f})")

# Save curve data for the record
np.savez(OUT / "stroke_curves.npz", delta=d共同, blue=sb2, nir=sn2,
         a=A, b=B, r=R)
print("\nsaved", OUT / "stroke_curves.npz")
