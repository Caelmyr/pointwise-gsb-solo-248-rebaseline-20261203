"""Exhaustive 1 nm enumeration of joint (a,b) solutions over the card range.

Scores all four bench-11 frames on a curated set of high-information pixels via
batched vectorized evaluation of the quadratic focal model, then verifies every
candidate below a loose threshold with full-frame integer residuals.
"""
import sys, json
from pathlib import Path
sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from lbtask import load, BASIS, K_ADU, AXIS, OUT

info, sci, sup = load("bench-11")
conds = [(r["wavelength_nm"], float(r["mirror_measured_centre_path_nm"]))
         for r in info["science_rows"]]
obs = [sci[i].astype(np.float64) for i in range(4)]

# Curated pixel set: union of strongest fringe pixels per frame (obs>1500),
# capped to 400 per frame for speed; plus centre row/col samples.
curated = []
for i in range(4):
    f = obs[i]
    ys, xs = np.where(f > 1500)
    sel = np.argsort(f[ys, xs])[::-1][:400]
    py = [ys[sel]]; px = [xs[sel]]
    # axis cross samples (matched y,x pairs)
    py.append(np.full(65, AXIS)); px.append(np.arange(32, 97))          # centre row y=64, x 32..96
    py.append(np.arange(32, 97)); px.append(np.full(65, AXIS))          # centre col x=64, y 32..96
    py = np.concatenate(py); px = np.concatenate(px)
    curated.append((py, px))

# basis values at curated pixels: Bp[f][p, island]
Bp = []
for i, (py, px) in enumerate(curated):
    Bp.append(np.stack([BASIS[j][py, px] for j in range(3)], axis=1))  # (P,3)
Op = [obs[i][py, px] for i, (py, px) in enumerate(curated)]

a_grid = np.arange(650, 1951, 1.0)
b_grid = np.arange(650, 1951, 1.0)
A, B = np.meshgrid(a_grid, b_grid, indexing="xy")  # both (1301,1301)
M = A.size
print("grid points:", M, flush=True)

best = []
CH = 200_000
for start in range(0, M, CH):
    sl = slice(start, min(start + CH, M))
    aa = A.ravel()[sl]; bb = B.ravel()[sl]
    m = aa.size
    sse = np.zeros(m)
    npix = 0
    for fi, (lam, d) in enumerate(conds):
        zL = np.ones(m, dtype=complex)
        zC = np.exp(2j * np.pi * (aa + d) / lam)      # centre gets the dial only
        zR = np.exp(2j * np.pi * (aa + bb) / lam)     # right island unchanged
        Z = np.stack([zL, zC, zR], axis=1)          # (m,3)
        F = Z @ Bp[fi].T                              # (m,P)
        pred = K_ADU * (np.abs(F) ** 2)
        r = pred - Op[fi][None, :]
        sse += np.sum(r * r, axis=1)
        npix += r.shape[1]
    rmse = np.sqrt(sse / npix)
    idx = np.argsort(rmse)[:10]
    for k in idx:
        best.append((float(rmse[k]), float(aa[k]), float(bb[k])))
    print(f"chunk {start//CH+1}/{(M+CH-1)//CH} done; best so far "
          f"{min(b[0] for b in best):.4f} at {min(best)[1:]}", flush=True)

best.sort()
print("\nTop 20 curated-RMSE candidates:")
for rmse, a, b in best[:20]:
    print(f"  a={a:7.1f} b={b:7.1f} curatedRMSE={rmse:8.4f}")

# Full-frame integer verification of unique low candidates
from lbtask import render
seen = set()
verified = []
for rmse, a, b in best[:40]:
    key = (int(round(a)), int(round(b)))
    if key in seen: continue
    seen.add(key)
    maxerr = 0; nbig = 0
    for i, (lam, d) in enumerate(conds):
        pred = render(0.0, key[0] + d, key[0] + key[1], lam, rounded=True)
        err = pred - sci[i].astype(np.int64)
        maxerr = max(maxerr, int(np.max(np.abs(err))))
        nbig += int(np.sum(np.abs(err) > 1))
    verified.append({"a": key[0], "b": key[1], "curated_rmse": rmse,
                    "full_max_abs_err": maxerr, "full_pixels_gt1": nbig})
    print(f"VERIFY a={key[0]} b={key[1]} curated={rmse:.3f} "
          f"fullMaxErr={maxerr} pxErr>1={nbig}")

(OUT / "joint_solutions.json").write_text(
    json.dumps({"top": [{"a": a, "b": b, "rmse": r} for r, a, b in best[:40]],
                "verified": verified}, indent=2), encoding="utf-8")
print("wrote", OUT / "joint_solutions.json")
