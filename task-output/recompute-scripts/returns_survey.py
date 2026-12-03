"""Survey all five return ZIPs: shapes, masks, focal consistency with the
bench-11 fitted paths (a=1080,b=1515) at each return's own recorded dial,
and relay pupil/stop frame statistics."""
import sys
from pathlib import Path
sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from lbtask import load, conds, render, wl_name, ZIP_STEMS, AXIS

A, B = 1080.0, 1515.0
C0, R0 = A, A + B

for stem in ZIP_STEMS[1:]:
    info, sci, sup = load(stem)
    cs = conds(info)
    print(f"\n################ {stem}  science.shape={sci.shape} sup.shape={sup.shape} "
          f"dtype={sci.dtype}/{sup.dtype}")
    for i, c in enumerate(cs):
        fid, plane, lam, dial, lab = c
        m = sup[i].astype(bool)
        f = sci[i].astype(np.int64)
        print(f" idx{i} f{fid} {plane:16s} wl={lam:g} dial={dial:+.1f} "
              f"maskSum={int(m.sum()):6d} maskUniq={np.unique(sup[i]).tolist()[:5]} "
              f"min={f.min():6d} max={f.max():6d} ctr={f[AXIS,AXIS]:6d}")
        if plane == "focal":
            # predict under SAME baseline piece with this return's dial
            pred = render(0.0, C0 + dial, R0, lam, rounded=True)
            raw = render(0.0, C0 + dial, R0, lam, rounded=False)
            err = pred - f
            bad_outside = int(np.sum((~m) & (f > 0)))
            print(f"      model(a=1080,b=1515,dial{dial:+.1f}) on-mask: "
                  f"max|err|={np.max(np.abs(err[m])):4d} |err|>1={int(np.sum(np.abs(err[m])>1)):6d} "
                  f"rmse={np.sqrt(np.mean((raw[m]-f[m].astype(float))**2)):.3f} "
                  f"predCtr={pred[AXIS,AXIS]:6d} obsCtr={f[AXIS,AXIS]:6d} "
                  f"positiveOutsideMask={bad_outside}")
