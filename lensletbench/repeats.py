"""Independent slope readings compared in explicitly declared pupil coordinates."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial import cKDTree

from .native import InputError,float_value,int_value
from .sensors import from_camera,from_recorded
from .wavefront import geometry


@dataclass(frozen=True)
class PupilMatch:
    original_sites: np.ndarray
    later_sites: np.ndarray
    positions: np.ndarray
    later_positions: np.ndarray
    distance: np.ndarray
    transform: np.ndarray
    reported_radius: float
    units: str

    @property
    def size(self):
        return len(self.original_sites)


def transform_for(settings,units):
    angle = float_value(settings.get("relative_rotation_deg",0.),"Relative detector orientation", -360,360)
    move_x = float_value(settings.get("relative_x",0.),f"Relative pupil X translation ({units})",-10000,10000)
    move_y = float_value(settings.get("relative_y",0.),f"Relative pupil Y translation ({units})",-10000,10000)
    r = math.radians(angle)
    transform = np.array([[math.cos(r),-math.sin(r)],[math.sin(r),math.cos(r)]])
    return transform,np.array([move_x,move_y]),angle


def local_pitch(positions):
    if len(positions)<2:
        return 0.
    distances,_ = cKDTree(positions).query(positions,k=2)
    valid = distances[:,1]>1e-10
    return float(np.median(distances[valid,1])) if valid.any() else 0.


def common_sites(first,later,settings):
    p,g = geometry(first,settings),geometry(later,settings)
    if p.unit!=g.unit:
        raise InputError("Choose pupil geometry expressed in the same physical units.")
    if p.unit=="lenslet pitch" and p.grid.shape!=g.grid.shape:
        raise InputError("Comparing different lenslet samplings needs known physical coordinates.")
    rotation,movement,angle = transform_for(settings,p.unit)
    second = g.coordinates @ rotation.T+movement
    first_coords = p.coordinates
    natural = max(min(local_pitch(first_coords),local_pitch(second)),.0001)*.43
    radius = float_value(settings.get("association_radius",natural),"Pupil association radius",1e-6,10000)
    error,following = cKDTree(second).query(first_coords,k=1,distance_upper_bound=radius)
    _,reverse = cKDTree(first_coords).query(second,k=1,distance_upper_bound=radius)
    candidates = np.flatnonzero(np.isfinite(error))
    adopted = candidates[reverse[following[candidates]]==candidates]
    matches = following[adopted]
    return PupilMatch(adopted,matches,first_coords[adopted],second[matches],error[adopted],rotation,radius,p.unit),movement,angle


def vector_pair(one,two,first_sites,later_sites,matrix):
    source = one.axis_values[:,first_sites].T
    follow = two.axis_values[:,later_sites].T
    first_full = one.joint[first_sites]
    second_full = two.joint[later_sites]
    supported = first_full&second_full
    rotated = follow@matrix.T
    delta = np.where(supported[:,None],rotated-source,np.nan)
    unc = np.hypot(one.error[:,first_sites].T,two.error[:,later_sites].T)
    return source,rotated,delta,unc,supported


def profile_rows(match,source,follow,delta,unc,usable):
    rows=[]
    for j,site in enumerate(match.original_sites):
        known = bool(usable[j])
        rows.append({
            "first_lenslet":int(site),"repeat_lenslet":int(match.later_sites[j]),
            "first_pupil_x":float(match.positions[j,0]),"first_pupil_y":float(match.positions[j,1]),
            "repeat_pupil_x":float(match.later_positions[j,0]),"repeat_pupil_y":float(match.later_positions[j,1]),
            "position_distance":float(match.distance[j]),"common_vector_support":known,
            "first_slope_x":float(source[j,0]) if known else None,
            "first_slope_y":float(source[j,1]) if known else None,
            "repeat_slope_x":float(follow[j,0]) if known else None,
            "repeat_slope_y":float(follow[j,1]) if known else None,
            "delta_x":float(delta[j,0]) if known else None,
            "delta_y":float(delta[j,1]) if known else None,
            "nominal_axis_errors":[float(i) for i in unc[j]] if known else None,
        })
    return rows


def slope_compare(capture,repeated,settings):
    later = repeated or capture
    same = later.input_hash==capture.input_hash
    flag = settings.get("gradient_source","camera")
    if flag=="camera":
        first_limit = len(capture.array("camera"))
        last_limit = len(later.array("camera"))
        measure = from_camera
        key = "frame"
    elif flag=="telemetry":
        first_limit = len(capture.array("recorded_slopes"))
        last_limit = len(later.array("recorded_slopes"))
        measure = from_recorded
        key = "slope_frame"
    else:
        raise InputError("Choose one compatible original slope representation on both observations.")
    frame = int_value(settings.get(key,0),"First visit's original frame index",0,first_limit-1)
    implied = 1 if same and frame==0 else 0
    retest = int_value(settings.get("repeat_frame",implied),"Repeat visit's original frame index",0,last_limit-1)
    if same and retest==frame:
        raise InputError("Choose independent image frames for the pair.")
    one = measure(capture,settings,frame)
    two = measure(later,settings,retest)
    if one.units!=two.units:
        raise InputError("The independent slope readings are not in a common numerical unit.")
    match,translation,angle = common_sites(capture,later,settings)
    if match.size==0:
        raise InputError("There are no mutually closest native sites in the selected pupil coordinates.")
    senior,follower,delta,uncertainty,supported = vector_pair(
        one,two,match.original_sites,match.later_sites,match.transform
    )
    activity = np.full((2,one.axis_values.shape[1]),np.nan)
    activity[:,match.original_sites]=delta.T
    support = np.full(one.axis_values.shape[1],0.)
    support[match.original_sites] = np.where(supported,1,.5)
    recognized = np.linalg.norm(delta[supported],axis=1)
    report = {
        "native_pupil_matches":match.size,"common_vectors":int(supported.sum()),
        "separate_source_count":2 if not same else 1,
        "first_original_frame":one.clock,"second_original_frame":two.clock,
        "first_basis":one.basis,"second_basis":two.basis,
        "repeat_angle_deg":angle,"pupil_shift":translation.tolist(),
        "pupil_coordinate_unit":match.units,"slope_unit":one.units,
        "association_radius":match.reported_radius,
        "distance_median":float(np.median(match.distance)),
        "delta_rms":float(np.sqrt(np.mean(recognized**2))) if len(recognized) else None,
        "delta_max":float(np.max(recognized)) if len(recognized) else None,
        "native_associations":profile_rows(match,senior,follower,delta,uncertainty,supported),
        "workflow":"Only mutually closest measured lenslet centres contribute. Rotate directions with the declared coordinates.",
    }
    return activity,support,report
