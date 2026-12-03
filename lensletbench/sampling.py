"""Spatial sampling and boundary support in the actual lenslet map."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .native import InputError,float_value
from .sensors import gradients
from .wavefront import geometry,links


@dataclass(frozen=True)
class SamplingRead:
    axis_x: np.ndarray
    axis_y: np.ndarray
    tile_area: np.ndarray
    usable: np.ndarray
    statistics: dict


def native_sampling(capture,settings):
    readings = gradients(capture,settings)
    pupil = geometry(capture,settings)
    locations = pupil.coordinates
    derivative_targets = links(pupil,readings)
    n = len(locations)
    shortest = np.full((2,n),np.inf)
    for edge in derivative_targets:
        delta = np.abs(edge.direction)
        winner = int(np.argmax(delta))
        for key in (edge.first,edge.second):
            shortest[winner,key] = min(shortest[winner,key],float(np.linalg.norm(delta)))
    shortest[np.isinf(shortest)] = np.nan
    known = readings.joint
    local_cell = np.prod(shortest,axis=0)
    existing = np.all(np.isfinite(shortest),axis=0)
    query = locations[known]
    distances = cKDTree(query).query(locations)[0] if len(query) else np.full(n,np.nan)
    spacings = shortest[np.isfinite(shortest)]
    nominal = float(np.median(spacings)*1.12) if len(spacings) else .5
    cutoff = float_value(settings.get("sampling_requirement",nominal),"Maximum desired native separation",
                         1e-6,1e6)
    measured = np.all(shortest<=cutoff,axis=0) & known
    rows = []
    for key in range(n):
        dx,dy = shortest[:,key]
        rows.append({"lenslet":key,
                     "closest_x_spacing":float(dx) if np.isfinite(dx) else None,
                     "closest_y_spacing":float(dy) if np.isfinite(dy) else None,
                     "bounded_cell_area":float(local_cell[key]) if existing[key] else None,
                     "two_axis_original_support":bool(known[key]),"meets_requested_spacing":bool(measured[key]),
                     "distance_to_measured_vector":float(distances[key]) if np.isfinite(distances[key]) else None})
    context = {
        "coordinate_unit":pupil.unit,"sampling_requirement":cutoff,
        "declared_lenslets":n,"adjacent_links":len(derivative_targets),
        "two_axis_neighbor_support":int(np.count_nonzero(existing)),
        "lenslets_inside_requirement":int(np.count_nonzero(measured)),
        "lenslet_sampling":rows,
        "observation":readings.clock,
        "method":"Local native-neighbor spacings on the retained x and y axes. They do not certify a band beyond measured support.",
    }
    return SamplingRead(shortest[0],shortest[1],local_cell,measured,context)


def periodic_content(capture,settings):
    readings = gradients(capture,settings)
    if not readings.joint.any():
        raise InputError("Use a wavefront detector frame with measured slope data.")
    # Optional distribution report over a supported rectangular sub-region.
    # Centering is explicit and exact missing samples retain zero weight.
    pupil = capture.array("pupil")
    grid = np.zeros(pupil.shape,dtype=float)
    ids = pupil[pupil>=0]
    axis = settings.get("spectral_axis","x")
    if axis not in ("x","y"):
        raise InputError("Choose one observed slope direction.")
    position = 0 if axis=="x" else 1
    used = readings.available[position,ids]
    if not used.any():
        raise InputError("There are no measured directions of that type.")
    col,row = np.nonzero(pupil>=0)
    values = readings.axis_values[position,ids][used]
    grid[col[used],row[used]]=values-float(np.mean(values))
    taper = np.hanning(pupil.shape[0])[:,None]*np.hanning(pupil.shape[1])[None,:]
    derived = np.abs(np.fft.fftshift(np.fft.fft2(grid*taper)))**2/(max(np.sum(taper**2),1e-10))
    return derived,{"spectrum_axis":axis,"supported_contributing_lenslets":int(np.count_nonzero(used)),
                    "units":readings.units,"source":readings.clock,
                    "method":"Windowed sampled spectrum with explicit missing-pupil zero weight."}
