"""Fit adjacent OPD increments a = p_centre-p_left, b = p_right-p_centre
from bench-11's four focal frames (2 wavelengths x dial 0/+137)."""
import sys
from pathlib import Path
sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.optimize import least_squares

from lbmodel import (load_observation, render_adus, GRID, PROBE_NM,
                     ADJ_MIN, ADJ_MAX, K_ADU)

ZDIR = "/tmp/lb_task/extract/bench-11"
info, sci, sup = load_observation(ZDIR)

# frame: (wavelength, dial) in science_rows order
conds = [(r["wavelength_nm"], float(r["mirror_measured_centre_path_nm"]))
         for r in info["science_rows"]]
print("conditions:", conds)
obs = [sci[i].astype(np.float64) for i in range(4)]
mask = [sup[i].astype(bool) for i in range(4)]
print("support counts:", [int(m.sum()) for m in mask])


def predict(a, b, rounding=True):
    """a=c (centre vs left, dial0); b=right-centre."""
    c, r = a, a + b
    out = []
    for (lam, d) in conds:
        out.append(render_adus(0.0, c + d, r, lam, rounded=rounding).astype(float))
    return out


def residuals_vec(x, rounding=True, pixels=None):
    a, b = x
    preds = predict(a, b, rounding=rounding)
    res = []
    for i in range(4):
        p = preds[i]
        o = obs[i]
        if pixels is not None:
            p = p[pixels[i]]; o = o[pixels[i]]
        res.append((p - o).ravel())
    return np.concatenate(res)


def score(x, rounding=True):
    r = residuals_vec(x, rounding=rounding)
    return float(np.sqrt(np.mean(r ** 2))), float(np.max(np.abs(r))), float(np.sum(np.abs(r) > 1.5))


# ---- coarse global grid, vectorized over candidates via on-the-fly loop ----
# Use a subset of high-information pixels for the coarse search: all pixels with
# observed ADU > 300 in any frame (fringe structure), plus centre neighbourhood.
pix = []
for i in range(4):
    sel = mask[i] & (obs[i] > 200)
    pix.append(sel)
    print(f"frame {i}: informative pixels (>200 ADU)={int(sel.sum())}")

grid = np.arange(ADJ_MIN, ADJ_MAX + 0.5, 5.0)
best = []
for a in grid:
    for b in grid:
        r = residuals_vec((a, b), rounding=False, pixels=pix)
        rmse = np.sqrt(np.mean(r ** 2))
        best.append((rmse, a, b))
best.sort()
print("\nTop coarse candidates (RMSE on informative px, unrounded model):")
for rmse, a, b in best[:12]:
    print(f"  a={a:7.1f} b={b:7.1f} rmse={rmse:9.3f}")
