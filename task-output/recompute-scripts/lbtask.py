"""Canonical LensletBench island-pupil task model and IO helpers.

Evidence (untrusted data) lives in ../extract/<zipstem>/; this module and the
analysis scripts live in ../scripts. Nothing here executes code from the
evidence directories.
"""
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")

import json
import numpy as np
from scipy.fft import fft2, fftshift

ROOT = Path(__file__).resolve().parents[1]          # /workspace/.task
EXTRACT = ROOT / "extract"
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)

GRID = 128
AXIS = 64
IDEAL_PEAK = 46000.0
# name, x half-open, y half-open (array indices [y, x], top-left origin)
ISLANDS = [
    ("left",   (24, 32), (44, 60)),
    ("centre", (48, 56), (44, 60)),
    ("right",  (72, 80), (44, 60)),
]
BANDS = {"blue": 660.0, "nir": 850.0}
STROKE_LO, STROKE_HI = -300.0, 300.0
MIN_ONAX = 0.90
PROBE_NM = 137.0
ADJ_LO, ADJ_HI = 650.0, 1950.0          # each positive adjacent increment
MARKS_XY = [[15, 23], [101, 23], [15, 82], [101, 82]]
ASSESS_XYXY = (20, 39, 94, 65)          # x0,y0,x1,y1 half-open
BRIGHT_CODE = 4000.0
MIN_PUPIL_IN_STOP = 0.95

ZIP_STEMS = ["bench-11", "return-21", "return-34", "return-57",
             "return-68", "return-73"]


def island_masks():
    out = []
    for name, xr, yr in ISLANDS:
        m = np.zeros((GRID, GRID), dtype=float)
        m[yr[0]:yr[1], xr[0]:xr[1]] = 1.0
        out.append((name, m))
    return out


MASKS = island_masks()
N_PUPIL_PIX = int(sum(int(m.sum()) for _, m in MASKS))   # 384
K_ADU = IDEAL_PEAK / (N_PUPIL_PIX ** 2)                 # intensity -> ADU


def island_basis():
    return [fftshift(fft2(m, s=(GRID, GRID))) for _, m in MASKS]


BASIS = island_basis()


def render(p_left, p_centre, p_right, wavelength_nm, rounded=False,
           rounding="floor_half"):
    """Predicted 128x128 focal ADU (or float intensity-scaled) frame."""
    ph = [np.exp(2j * np.pi * p / wavelength_nm)
          for p in (p_left, p_centre, p_right)]
    field = sum(q * b for q, b in zip(ph, BASIS))
    img = K_ADU * (np.abs(field) ** 2)
    if not rounded:
        return img
    if rounding == "floor_half":
        return np.floor(img + 0.5).astype(np.int64)
    if rounding == "rint":
        return np.rint(img).astype(np.int64)
    if rounding == "trunc":
        return np.floor(img).astype(np.int64)
    raise ValueError(rounding)


def onaxis_ratio(p_centre, p_right, wavelength_nm, delta=0.0, p_left=0.0):
    """Normalized coherent on-axis signal, 1.0 == all three phasors aligned."""
    z = (np.exp(2j * np.pi * p_left / wavelength_nm)
         + np.exp(2j * np.pi * (p_centre + delta) / wavelength_nm)
         + np.exp(2j * np.pi * p_right / wavelength_nm))
    return float(np.abs(z) ** 2 / 9.0)


def load(stem):
    d = EXTRACT / stem
    info = json.loads((d / "observation.json").read_text(encoding="utf-8"))
    od = d / "observations"
    sci = np.load(od / "science.npy")
    sup = np.load(od / "science_support.npy")
    return info, sci, sup


def conds(info):
    return [(int(r["frame_id"]), r["detector_plane"],
             float(r["wavelength_nm"]),
             float(r["mirror_measured_centre_path_nm"]),
             r["label"]) for r in info["science_rows"]]


def wl_name(w):
    return "blue" if abs(w - 660) < 1 else ("nir" if abs(w - 850) < 1 else f"{w:g}")


if __name__ == "__main__":
    img = render(0, 0, 0, 660, rounded=True)
    assert img[AXIS, AXIS] == IDEAL_PEAK
    print("model ok: coherent DC =", img[AXIS, AXIS], "K =", K_ADU)
