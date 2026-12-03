"""Relay pupil/stop throughput QC per work-card conjugate_relay spec."""
import sys, json
from pathlib import Path
sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from lbtask import (load, ZIP_STEMS, MARKS_XY, ASSESS_XYXY, BRIGHT_CODE,
                     MIN_PUPIL_IN_STOP, OUT)

X0, Y0, X1, Y1 = ASSESS_XYXY  # half-open x0,y0,x1,y1
AX = slice(Y0, Y1); BX = slice(X0, X1)


def mark_measure(f, m, mx, my, win=4):
    """Locate the small fiducial mark near declared (mx,my) [x,y]."""
    ylo, yhi = max(0, my - win), min(128, my + win + 1)
    xlo, xhi = max(0, mx - win), min(128, mx + win + 1)
    sub = f[ylo:yhi, xlo:xhi].astype(float)
    sub_m = m[ylo:yhi, xlo:xhi] > 0
    sub = np.where(sub_m, sub, -1)
    # mark is a compact bright blob; centroid of pixels above 3000
    hot = sub > 3000
    if hot.sum() == 0:
        return {"present": False, "max": int(f[ylo:yhi, xlo:xhi].max()),
                "cx": None, "cy": None, "n_hot": 0}
    ys, xs = np.where(hot)
    cx = xlo + float(xs.mean()); cy = ylo + float(ys.mean())
    return {"present": True, "max": int(sub.max()), "cx": round(cx, 2),
            "cy": round(cy, 2), "n_hot": int(hot.sum()),
            "dx": round(cx - mx, 2), "dy": round(cy - my, 2)}


report = {}
for stem in ZIP_STEMS[1:]:
    info, sci, sup = load(stem)
    fp, mp = sci[2], sup[2]
    fs, ms = sci[3], sup[3]
    rp = info["science_rows"][2]; rs = info["science_rows"][3]
    rec = {"pupil_frame_id": rp["frame_id"], "stop_frame_id": rs["frame_id"]}

    # ---- marks ----
    marks = []
    marks_ok = True
    for k, (mx, my) in enumerate(MARKS_XY):
        mpk = mark_measure(fp, mp, mx, my)
        msk = mark_measure(fs, ms, mx, my)
        same_loc = (mpk["present"] and msk["present"]
                    and abs(mpk["cx"] - msk["cx"]) <= 1.0
                    and abs(mpk["cy"] - msk["cy"]) <= 1.0
                    and abs(mpk["dx"]) <= 1.5 and abs(mpk["dy"]) <= 1.5
                    and abs(msk["dx"]) <= 1.5 and abs(msk["dy"]) <= 1.5)
        marks_ok &= same_loc
        marks.append({"declared_xy": [mx, my], "pupil": mpk, "stop": msk,
                      "co_located": bool(same_loc)})
    rec["marks"] = marks
    rec["marks_all_present_and_co-located"] = bool(marks_ok)

    # ---- threshold bodies under own masks ----
    p_src = (fp > BRIGHT_CODE) & (mp > 0)
    s_open = (fs > BRIGHT_CODE) & (ms > 0)
    s_valid = ms > 0
    s_masked = ms == 0
    s_dark = s_valid & (fs <= BRIGHT_CODE)

    # body bboxes (thresholded)
    def bbox(mask):
        ys, xs = np.where(mask)
        if len(ys) == 0:
            return None
        return {"x0": int(xs.min()), "x1_excl": int(xs.max() + 1),
                "y0": int(ys.min()), "y1_excl": int(ys.max() + 1), "n": int(len(ys))}

    rec["pupil_bright_body"] = bbox(p_src)
    rec["stop_open_body"] = bbox(s_open)
    rec["stop_masked_region"] = bbox(s_masked)
    rec["counts"] = {
        "pupil_source_px": int(p_src.sum()),
        "stop_open_px": int(s_open.sum()),
        "stop_dark_valid_px": int(s_dark.sum()),
        "stop_masked_px": int(s_masked.sum()),
        "pupil_src_in_assess": int((p_src[AX, BX]).sum()),
        "pupil_src_outside_assess": int(p_src.sum() - p_src[AX, BX].sum()),
    }

    # ---- overlap of pupil source with stop states at same grid coords ----
    ps = p_src
    n_src = int(ps.sum())
    n_open = int((ps & s_open).sum())
    n_closed = int((ps & s_dark).sum())
    n_unknown = int((ps & s_masked).sum())
    rec["overlap"] = {
        "n_source": n_src,
        "n_on_open_stop": n_open,
        "n_on_dark_closed_stop": n_closed,
        "n_on_masked_stop": n_unknown,
        "f_confirmed_open": round(n_open / n_src, 6) if n_src else None,
        "f_lower_masked_as_closed": round(n_open / n_src, 6) if n_src else None,
        "f_upper_masked_as_open": round((n_open + n_unknown) / n_src, 6) if n_src else None,
        "requirement": MIN_PUPIL_IN_STOP,
    }
    flo = n_open / n_src if n_src else 0
    fhi = (n_open + n_unknown) / n_src if n_src else 0
    if flo >= MIN_PUPIL_IN_STOP:
        verdict = "AUTO_PASS"
    elif fhi < MIN_PUPIL_IN_STOP:
        verdict = "EMPIRICAL_FAIL"
    else:
        verdict = "AMBIGUOUS_MASK"
    rec["qualification"] = verdict
    rec["auto_qualifies"] = bool(flo >= MIN_PUPIL_IN_STOP)

    # per-island breakdown using declared island rectangles (pupil source may shift;
    # assign each source pixel to nearest nominal island x-band by clustering columns)
    colsum = p_src.sum(axis=0)
    cols = np.where(colsum > 0)[0]
    clusters = []
    if len(cols):
        start = cols[0]; prev = cols[0]
        for c in cols[1:]:
            if c - prev > 3:
                clusters.append((start, prev + 1)); start = c
            prev = c
        clusters.append((start, prev + 1))
    rec["pupil_column_clusters"] = [{"x0": a, "x1_excl": b,
                                     "n": int(p_src[:, a:b].sum()),
                                     "open": int((p_src[:, a:b] & s_open[:, a:b]).sum()),
                                     "dark": int((p_src[:, a:b] & s_dark[:, a:b]).sum()),
                                     "masked": int((p_src[:, a:b] & s_masked[:, a:b]).sum())}
                                    for a, b in clusters]
    report[stem] = rec
    print(f"\n===== {stem} =====")
    print(f" marks all co-located: {marks_ok}")
    for mk in marks:
        print(f"   mark {mk['declared_xy']}: pupil=({mk['pupil']['cx']},{mk['pupil']['cy']}) "
              f"max{mk['pupil']['max']} | stop=({mk['stop']['cx']},{mk['stop']['cy']}) "
              f"max{mk['stop']['max']} co={mk['co_located']}")
    print(f" pupil body bbox: {rec['pupil_bright_body']}")
    print(f" stop open bbox:  {rec['stop_open_body']}")
    print(f" stop masked bbox: {rec['stop_masked_region']}")
    print(f" counts: {rec['counts']}")
    print(f" overlap: {rec['overlap']}")
    print(f" column clusters:")
    for cl in rec["pupil_column_clusters"]:
        print("   ", cl)
    print(f" VERDICT: {verdict}")

(OUT / "relay_qc.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
print("\nwrote", OUT / "relay_qc.json")
