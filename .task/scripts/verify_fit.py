"""Verify the fitted (a,b)=(1080,1515) against all four bench-11 frames,
check rounding conventions, and test the probe sign / alias alternatives."""
import sys
from pathlib import Path
sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from lbmodel import load_observation, render_adus

info, sci, sup = load_observation("/tmp/lb_task/extract/bench-11")
conds = [(r["wavelength_nm"], float(r["mirror_measured_centre_path_nm"]))
         for r in info["science_rows"]]
labels = ["1100 blue d0", "1101 blue d+137", "1102 nir d0", "1103 nir d+137"]
obs = [sci[i].astype(np.int64) for i in range(4)]


def round_variants(x):
    return {
        "rint_banker": np.rint(x).astype(np.int64),
        "floor_half": np.floor(x + 0.5).astype(np.int64),
        "trunc": np.floor(x).astype(np.int64),
    }


def check(a, b, sign=+1, tag=""):
    print(f"\n=== candidate a={a} b={b} probe_sign={sign:+d} {tag} ===")
    c, r = a, a + b
    for i, (lam, d0) in enumerate(conds):
        d = sign * d0
        raw = render_adus(0.0, c + d, r, lam, rounded=False)
        o = obs[i]
        for name, pred in round_variants(raw).items():
            err = pred - o
            mx = int(np.max(np.abs(err)))
            n1 = int(np.sum(np.abs(err) > 1))
            n0 = int(np.sum(err == 0))
            if name == "floor_half":
                print(f"  {labels[i]:16s} [{name:12s}] max|err|={mx:3d}  "
                      f"pixels|err|>1={n1:5d}  exact={n0:5d}/16384  "
                      f"predCenter={pred[64,64]:6d} obsCenter={o[64,64]:6d}")
        # raw (unrounded) rmse
        print(f"  {'':16s} [raw float]   rmse={np.sqrt(np.mean((raw-o)**2)):8.4f} "
              f"max|raw-obs|={np.max(np.abs(raw-o)):7.3f}")


check(1080, 1515, +1, "JOINT FIT")
check(1080, 1515, -1, "WRONG PROBE SIGN")

# What does the +137 probe actually imply per band? Compare centre-pixel and
# whole-frame phase rotation by fitting c independently on each pair with b fixed.
from scipy.optimize import minimize_scalar

def frame_rmse_c(c, lam, d, i, rounding=False):
    r = 2595.0
    raw = render_adus(0.0, c + d, r, lam, rounded=False)
    o = obs[i].astype(float)
    sel = (sup[i] > 0) & (o > 200)
    return float(np.sqrt(np.mean((raw[sel] - o[sel]) ** 2)))

for lam, i0, i1 in [(660.0, 0, 1), (850.0, 2, 3)]:
    for i, d in [(i0, 0.0), (i1, 137.0)]:
        res = minimize_scalar(lambda c: frame_rmse_c(c, lam, d, i),
                               bounds=(600, 2000), method="bounded",
                               options={"xatol": 1e-6})
        print(f"band {lam:.0f} frame {labels[i]:16s}: fitted absolute centre OPD "
              f"c+d_eff={res.x:9.3f} (rmse {res.fun:.4f})")
