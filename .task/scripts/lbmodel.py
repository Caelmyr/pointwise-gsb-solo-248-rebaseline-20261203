"""LensletBench island-pupil task: forward focal model and fitting helpers.

Reads only .npy/.json evidence; paths are passed as arguments.
Coordinate convention (work-card + README-use): top-left origin, arrays indexed
[y, x]; focal grid 128x128 centred Fourier plane via fft2 + fftshift; DC at
[64,64]. Three equal 8(x) x 16(y) islands at the declared half-open ranges.
"""
import sys
sys.path.insert(0, "/opt/pointwise-env/site-packages")

import json
from pathlib import Path

import numpy as np
from scipy.fft import fft2, fftshift

GRID = 128
AXIS = 64
IDEAL_PEAK = 46000.0
ISLANDS = [
    ("left",  [24, 32], [44, 60]),
    ("centre",[48, 56], [44, 60]),
    ("right", [72, 80], [44, 60]),
]
WAVES = {"blue": 660.0, "nir": 850.0}
STROKE = (-300.0, 300.0)
MIN_ONAX = 0.90
PROBE_NM = 137.0
ADJ_MIN, ADJ_MAX = 650.0, 1950.0  # each positive adjacent increment


def island_mask(grid=GRID):
    m = np.zeros((grid, grid), dtype=float)
    for _, xr, yr in ISLANDS:
        x0, x1 = xr
        y0, y1 = yr
        m[y0:y1, x0:x1] = 1.0
    return m


def island_masks():
    out = []
    for name, xr, yr in ISLANDS:
        m = np.zeros((GRID, GRID), dtype=float)
        m[yr[0]:yr[1], xr[0]:xr[1]] = 1.0
        out.append((name, m))
    return out


MASKS = island_masks()
N_PUPIL_PIX = int(sum(m.sum() for _, m in MASKS))  # 384
# Intensity scaling so a fully coherent on-axis field gives IDEAL_PEAK ADU.
K_ADU = IDEAL_PEAK / (N_PUPIL_PIX ** 2)


def island_dft_basis():
    """Precomputed centred DFT complex amplitude of each island (no piston)."""
    basis = []
    for _, m in MASKS:
        a = fftshift(fft2(m, s=(GRID, GRID)))
        basis.append(a)
    return basis


BASIS = island_dft_basis()


def render_adus(p_left=0.0, p_centre=0.0, p_right=0.0, wavelength_nm=660.0,
                rounded=True):
    """Render predicted focal ADU frame for the three island OPDs (nm)."""
    phases = [np.exp(2j * np.pi * p / wavelength_nm)
              for p in (p_left, p_centre, p_right)]
    field = sum(ph * b for ph, b in zip(phases, BASIS))
    intensity = np.abs(field) ** 2
    img = K_ADU * intensity
    if rounded:
        return np.rint(img).astype(np.int64)
    return img


def render_normalized_onaxis(p_centre, p_right, wavelength_nm, delta_centre=0.0,
                            p_left=0.0):
    """Normalized coherent on-axis signal |sum phasors|^2 / 9 (== ADU/46000)."""
    pc = p_centre + delta_centre
    z = (np.exp(2j * np.pi * p_left / wavelength_nm)
         + np.exp(2j * np.pi * pc / wavelength_nm)
         + np.exp(2j * np.pi * p_right / wavelength_nm))
    return float(np.abs(z) ** 2 / 9.0)


def load_observation(zdir: Path):
    zdir = Path(zdir)
    info = json.loads((zdir / "observation.json").read_text(encoding="utf-8"))
    od = zdir / "observations"
    sci = np.load(od / "science.npy")
    sup = np.load(od / "science_support.npy")
    return info, sci, sup


def frame_row(info, frame_index):
    return info["science_rows"][frame_index]


if __name__ == "__main__":
    # Quick self-check: coherent case must give exactly 46000 at DC.
    img = render_adus(0, 0, 0, 660)
    print("coherent DC ADU:", img[AXIS, AXIS], "max:", img.max(),
          "K=", K_ADU, "Npupil=", N_PUPIL_PIX)
    # Probe-only sanity using dummy paths later; print basis peak locations.
    for (name, m), b in zip(MASKS, BASIS):
        print(name, "mask sum", int(m.sum()), "DFT DC", b[AXIS, AXIS])
