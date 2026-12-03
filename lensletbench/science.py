"""Independent focal-plane validation and physically scoped pupil propagation."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.fft import fft2,fftshift

from .native import InputError,float_value,int_value
from .sensors import original_clock
from .wavefront import integrate_capture,values_grid


@dataclass(frozen=True)
class FocalFrame:
    plane: np.ndarray
    valid: np.ndarray
    data: dict


def peak_subpixel(image,valid,y,x):
    if min(y,x) <= 0 or y>=image.shape[0]-1 or x>=image.shape[1]-1:
        return float(x),float(y)
    block = image[y-1:y+2,x-1:x+2]
    supplied = valid[y-1:y+2,x-1:x+2]
    if not supplied.all() or block.sum()<=0:
        return float(x),float(y)
    yy,xx = np.indices((3,3))
    return float(np.sum(block*(xx+x-1))/block.sum()),float(np.sum(block*(yy+y-1))/block.sum())


def encircled(image,distance,valid,levels):
    flux = image[valid]
    radii = distance[valid]
    order = np.argsort(radii,kind="stable")
    weighted = np.cumsum(flux[order])
    total = float(weighted[-1])
    limits = {}
    for val in levels:
        point = int(np.searchsorted(weighted,total*val,side="left"))
        limits[f"radius_{round(val*100)}_px"] = float(radii[order[min(point,len(order)-1)]])
    return limits


def _fwhm_line(line,valid,centre):
    height = float(line[centre])/2
    lo,hi = centre,centre
    while lo>0 and valid[lo-1] and line[lo-1]>=height:
        lo -= 1
    while hi<len(line)-1 and valid[hi+1] and line[hi+1]>=height:
        hi += 1
    if lo==0 or hi==len(line)-1 or not valid[lo-1] or not valid[hi+1]:
        return None
    left_delta = line[lo]-line[lo-1]
    right_delta = line[hi]-line[hi+1]
    if left_delta<=0 or right_delta<=0:
        return None
    start = lo-(line[lo]-height)/left_delta
    stop = hi+(line[hi]-height)/right_delta
    return float(stop-start)


def original_focal(capture,settings,key="science_frame"):
    image = capture.array("science")
    index = int_value(settings.get(key,0),"Independent science frame",0,len(image)-1)
    plane,valid = capture.frame(index,"science")
    conditions = capture.info["science_rows"][index]
    border = np.zeros(plane.shape,dtype=bool)
    border[[0,-1],:] = True
    border[:,[0,-1]] = True
    sample = plane[valid & border]
    floor = float(np.median(sample)) if len(sample) else 0.
    floor = float_value(settings.get("science_floor",floor),"Science frame baseline",-1e7,1e9)
    upper_limit = float_value(settings.get("science_ceiling_adu",65535),"Science detector code ceiling",1,1e10)
    saturations = valid & (plane>=upper_limit)
    if not valid.any():
        raise InputError("The independent science frame contains no original detector support.")
    values = np.maximum(plane.astype(float)-floor,0)
    values[~valid] = 0.
    if values.sum()<=0:
        raise InputError("The independent science frame has no positive signal above its recorded baseline.")
    yr,xr = np.unravel_index(int(np.argmax(values)),values.shape)
    x,y = peak_subpixel(values,valid,yr,xr)
    yy,xx = np.indices(values.shape)
    distance = np.hypot(xx-x,yy-y)
    spec_radius = min(values.shape)*.16
    chosen_radius = float_value(settings.get("science_radius_px",spec_radius),"Sci. image aperture radius",1,768)
    fitting = distance<=chosen_radius
    use = fitting & valid
    flux = float(values[use].sum())
    measured = int(use.sum())
    location = None
    if flux>0:
        location = {"x":float(np.sum(values[use]*xx[use])/flux),
                    "y":float(np.sum(values[use]*yy[use])/flux)}
    iy = int(np.clip(np.rint(conditions.get("axis_y",(plane.shape[0]-1)/2)),0,plane.shape[0]-1))
    ix = int(np.clip(np.rint(conditions.get("axis_x",(plane.shape[1]-1)/2)),0,plane.shape[1]-1))
    ideal = conditions.get("ideal_peak_adu")
    normalized = None
    if ideal is not None and valid[iy,ix] and not saturations[iy,ix]:
        scale = float_value(ideal,"Calibrated on-axis ideal science level",1e-5,1e10)
        normalized = float(values[iy,ix]/scale)
    result = {
        "frame":original_clock(capture,"science",index),
        "independent_optical_condition":conditions["label"],
        "wavelength_nm":conditions["wavelength_nm"],
        "source_kind":capture.source_label,
        "peak_adu":float(values[yr,xr]),"recorded_background_adu":floor,
        "valid_focal_pixels":int(valid.sum()),
        "clipped_in_photometry":int(np.count_nonzero(saturations&fitting)),
        "radiometric_centre":location,
        "half_max_x_px":_fwhm_line(values[yr,:],valid[yr,:],xr),
        "half_max_y_px":_fwhm_line(values[:,xr],valid[:,xr],yr),
        "on_axis_at":[ix,iy],
        "on_axis_ideal_ratio":normalized,
        "aperture_flux_adu":flux,
        "aperture_support":measured/int(fitting.sum()),
        "aperture_radius_px":chosen_radius,
        "supported_dynamic_read":"Independent focal detector values above the recorded background.",
    }
    strongest = encircled(values,distance,use,(.25,.5,.75,.85)) if flux>0 else {}
    return FocalFrame(values,valid,result | strongest)


def compare_focal(older,settings,repeated=None):
    first = original_focal(older,settings)
    alternate = repeated or older
    configured = dict(settings)
    if "comparison_science_frame" not in configured:
        start = int(configured.get("science_frame",0))
        configured["comparison_science_frame"] = 0 if repeated is not None else (1 if start==0 else 0)
    latter = original_focal(alternate,configured,"comparison_science_frame")
    first_id = first.data["frame"]["index"]
    last_id = latter.data["frame"]["index"]
    if older.input_hash==alternate.input_hash and first_id==last_id:
        raise InputError("Choose a different original exposure for independent focal validation.")
    context = {
        "first":first.data,"second":latter.data,
        "same_focal_grid":first.plane.shape==latter.plane.shape,
        "same_wavelength":first.data["wavelength_nm"]==latter.data["wavelength_nm"],
        "first_source":older.title,"second_source":alternate.title,
        "acquisition_mode":"Separate focal-plane frames. Their source values and support are retained.",
    }
    for feature in ("radius_50_px","radius_85_px","half_max_x_px","half_max_y_px","on_axis_ideal_ratio"):
        one = first.data.get(feature)
        two = latter.data.get(feature)
        if one is not None and two is not None:
            if context["same_focal_grid"] or feature=="on_axis_ideal_ratio":
                context[f"change_{feature}"] = float(two-one)
    return first,latter,context


def phase_map(capture,decision,settings):
    if decision.quantity!="nm OPD":
        raise InputError("Set a measured physical pupil spacing and geometric slope scale before modelling focal intensity.")
    wave = settings.get("wavelength_nm",capture.wave)
    if wave is None:
        raise InputError("Enter the optical wavelength for the explicitly modelled focal plane.")
    wave = float_value(wave,"Propagation wavelength in nm",100,5000)
    shape = int_value(settings.get("focal_grid_size",128),"Focal sampling width",64,384)
    if shape<max(capture.grid):
        raise InputError("Use a focal array at least as wide as the observed pupil.")
    view = values_grid(capture,decision.values)
    regions = values_grid(capture,decision.groups,invalid=-1).astype(int)
    xx = np.unique(regions[regions>=0])
    if not len(xx):
        raise InputError("A focal propagation needs a connected supported measured pupil.")
    policy = settings.get("component_coherence","incoherent")
    supplied = settings.get("component_offsets_nm")
    coating = np.ones(view.shape,dtype=float)
    if policy=="coherent" and len(xx)>1:
        if not isinstance(supplied,list) or len(supplied)!=len(xx):
            raise InputError("Enter one independent physical optical-path offset for each observed pupil island.")
        for label,value in zip(xx,supplied):
            view[regions==label] += float_value(value,"Independent phase island OPD", -1e8,1e8)
    if policy=="incoherent":
        intensity = np.zeros((shape,shape),dtype=float)
        for label in xx:
            segment = regions==label
            wave_field = np.zeros(view.shape,dtype=complex)
            wave_field[segment] = coating[segment]*np.exp(2j*np.pi*view[segment]/wave)
            amplitude = fftshift(fft2(wave_field,s=(shape,shape)))
            intensity += np.square(np.abs(amplitude))
        reference_peak = float(sum(np.count_nonzero(regions==label)**2 for label in xx))
    elif policy=="coherent":
        included = regions>=0
        built = np.zeros(view.shape,dtype=complex)
        built[included] = coating[included]*np.exp(2j*np.pi*view[included]/wave)
        amplitude = fftshift(fft2(built,s=(shape,shape)))
        intensity = np.square(np.abs(amplitude))
        reference_peak = float(np.count_nonzero(included)**2)
    else:
        raise InputError("Choose a physically specified pupil coherence mode.")
    return intensity/reference_peak,{"lenslet_wavelength_nm":wave,"method":policy,
                                     "observed_components":len(xx),
                                     "on_axis_ratio":float(intensity[shape//2,shape//2]/reference_peak),
                                     "comparison":"Optional numerical propagation of the admitted pupil. Focus observations are separate."}


def from_reconstructed_wavefront(capture,settings):
    reconstructed = integrate_capture(capture,settings)
    if capture.optional("pupil_coordinates") is not None:
        exact = reconstructed.grid.coordinates
        if np.ptp(exact[:,0])<=0 or np.ptp(exact[:,1])<=0:
            raise InputError("The measured pupil geometry cannot supply a two-dimensional aperture.")
    return phase_map(capture,reconstructed,settings)
