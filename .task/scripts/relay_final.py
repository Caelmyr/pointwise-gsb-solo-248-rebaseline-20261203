"""Final relay throughput sign-off table.

Primary denominator = bright source-pupil pixels INSIDE the work-card assessment
region (the three 8x16 islands = 384 px); the four fiducial marks are outside
the assessment and are checked separately. Masked stop pixels keep both states.
"""
import sys, json
from pathlib import Path
sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from lbtask import (load, ZIP_STEMS, MARKS_XY, ASSESS_XYXY, BRIGHT_CODE,
                     MIN_PUPIL_IN_STOP, OUT)

X0, Y0, X1, Y1 = ASSESS_XYXY


def pyjson(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    raise TypeError(type(o))


def mark_measure(f, m, mx, my, win=4):
    ylo, yhi = max(0, my - win), min(128, my + win + 1)
    xlo, xhi = max(0, mx - win), min(128, mx + win + 1)
    sub = f[ylo:yhi, xlo:xhi].astype(float)
    sub = np.where(m[ylo:yhi, xlo:xhi] > 0, sub, -1.0)
    hot = sub > 3000
    if hot.sum() == 0:
        return {"present": False, "max": int(f[ylo:yhi, xlo:xhi].max())}
    ys, xs = np.where(hot)
    return {"present": True, "max": int(sub.max()),
            "cx": round(float(xlo + xs.mean()), 2),
            "cy": round(float(ylo + ys.mean()), 2), "n_hot": int(hot.sum())}


final = {}
for stem in ZIP_STEMS[1:]:
    info, sci, sup = load(stem)
    fp, mp = sci[2], sup[2]
    fs, ms = sci[3], sup[3]
    fid_p = info["science_rows"][2]["frame_id"]
    fid_s = info["science_rows"][3]["frame_id"]
    dial = info["science_rows"][0]["mirror_measured_centre_path_nm"]

    marks = []
    marks_ok = True
    for mx, my in MARKS_XY:
        a = mark_measure(fp, mp, mx, my); b = mark_measure(fs, ms, mx, my)
        co = (a["present"] and b["present"] and
              abs(a["cx"] - b["cx"]) <= 1.0 and abs(a["cy"] - b["cy"]) <= 1.0 and
              abs(a["cx"] - mx) <= 1.0 and abs(a["cy"] - my) <= 1.0 and
              abs(b["cx"] - mx) <= 1.0 and abs(b["cy"] - my) <= 1.0)
        marks_ok &= co
        marks.append({"xy": [mx, my], "pupil": a, "stop": b, "co_located": co})

    region = np.zeros((128, 128), bool); region[Y0:Y1, X0:X1] = True
    p_src = (fp > BRIGHT_CODE) & (mp > 0) & region
    s_open = (fs > BRIGHT_CODE) & (ms > 0) & region
    s_masked = (ms == 0) & region
    s_dark = (ms > 0) & region & (fs <= BRIGHT_CODE)

    n = int(p_src.sum())
    n_open = int((p_src & s_open).sum())
    n_closed = int((p_src & s_dark).sum())
    n_unk = int((p_src & s_masked).sum())
    flo, fhi = n_open / n, (n_open + n_unk) / n

    # stop aperture rectangle geometry inside region (bright stop body)
    ys, xs = np.where(s_open)
    stop_rect = ({"x0": int(xs.min()), "x1_excl": int(xs.max() + 1),
                  "y0": int(ys.min()), "y1_excl": int(ys.max() + 1)}
                 if len(xs) else None)
    # masked block geometry (full frame, not just region)
    ym, xm = np.where(ms == 0)
    mask_rect = ({"x0": int(xm.min()), "x1_excl": int(xm.max() + 1),
                  "y0": int(ym.min()), "y1_excl": int(ym.max() + 1),
                  "px": int(len(xm))} if len(xm) else None)
    # pupil island column clusters within region
    colsum = p_src.sum(axis=0)
    cols = np.where(colsum > 0)[0]
    clusters = []
    if len(cols):
        s = cols[0]; pr = cols[0]
        for c in cols[1:]:
            if c - pr > 3:
                clusters.append([int(s), int(pr + 1)]); s = c
            pr = c
        clusters.append([int(s), int(pr + 1)])
    island_rows = []
    for (cx0, cx1) in clusters:
        sub = p_src[:, cx0:cx1]
        island_rows.append({
            "x_range_excl": [cx0, cx1], "area_px": int(sub.sum()),
            "on_open": int((sub & s_open[:, cx0:cx1]).sum()),
            "on_dark_closed": int((sub & s_dark[:, cx0:cx1]).sum()),
            "on_masked": int((sub & s_masked[:, cx0:cx1]).sum()),
        })

    if flo >= MIN_PUPIL_IN_STOP:
        verdict = "AUTO_PASS"
    elif fhi < MIN_PUPIL_IN_STOP:
        verdict = "EMPIRICAL_FAIL"
    else:
        verdict = "AMBIGUOUS_COVER"

    final[stem] = {
        "dial_nm": dial, "pupil_frame_id": fid_p, "stop_frame_id": fid_s,
        "marks_ok": bool(marks_ok), "marks": marks,
        "assessment_region_xyxy_half_open": [X0, Y0, X1, Y1],
        "bright_threshold_code_gt": BRIGHT_CODE,
        "source_pupil_area_px": n,
        "stop_open_rect_in_region": stop_rect,
        "stop_mask_block_fullframe": mask_rect,
        "islands": island_rows,
        "on_open": n_open, "on_dark_closed": n_closed, "on_masked": n_unk,
        "fraction_confirmed": round(flo, 6),
        "fraction_lower_all_masked_closed": round(flo, 6),
        "fraction_upper_all_masked_open": round(fhi, 6),
        "requirement": MIN_PUPIL_IN_STOP,
        "verdict": verdict,
        "auto_qualifies": verdict == "AUTO_PASS",
    }
    print(f"{stem} dial={dial:+.1f} marks_ok={marks_ok} | "
          f"N={n} open={n_open} dark={n_closed} masked={n_unk} | "
          f"f=[{flo:.4f},{fhi:.4f}] -> {verdict}")
    print(f"   stopRect={stop_rect} maskBlock={mask_rect}")
    for ir in island_rows:
        print(f"   island {ir}")

(OUT / "relay_signoff.json").write_text(
    json.dumps(final, ensure_ascii=False, indent=2, default=pyjson), encoding="utf-8")
print("wrote", OUT / "relay_signoff.json")
