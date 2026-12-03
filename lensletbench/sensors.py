"""Detector observations tied to the physical lenslet rectangles and their references."""

from dataclasses import dataclass
import math

import numpy as np

from .layers import Reason
from .native import InputError, float_value, int_value


@dataclass(frozen=True)
class Lenslet:
    identity: int
    row: int
    column: int
    top: int
    left: int
    height: int
    width: int

    @property
    def window(self):
        return slice(self.top,self.top+self.height),slice(self.left,self.left+self.width)

    @property
    def nominal(self):
        return self.left+(self.width-1)/2,self.top+(self.height-1)/2


def ordered_lenslets(capture):
    height, width = capture.cell
    aperture = capture.array("pupil")
    records = [
        Lenslet(int(aperture[row,column]),row,column,row*height,column*width,height,width)
        for row,column in np.argwhere(aperture>=0)
    ]
    return sorted(records,key=lambda item:item.identity)


def original_clock(capture, family, index):
    clocks = capture.optional(f"{family}_clock")
    if clocks is None:
        return {"index":index,"original_frame":None,"time_s":None}
    row = clocks[index]
    return {"index":index,"original_frame":int(row[0]),
            "time_s":float(row[1]) if np.isfinite(row[1]) else None}


def frame_number(capture,settings,family="camera"):
    frames = capture.array(family)
    parameter = "frame" if family == "camera" else f"{family}_frame"
    return int_value(settings.get(parameter,0),f"{family} observation index",0,len(frames)-1)


def support_bounds(capture, plane, valid):
    low = float(np.min(plane[valid])) if valid.any() else 0.0
    high = float(np.quantile(plane[valid],.998)) if valid.any() else low+1
    if high <= low:
        high=low+1
    return low,high


@dataclass(frozen=True)
class Spot:
    lenslet: Lenslet
    position: tuple[float, float] | None
    flux: float
    peak: float
    background: float
    noise: float
    support: int
    clipped: int
    width_px: tuple[float, float] | None
    center_error_px: tuple[float, float] | None
    flag: int

    @property
    def available(self):
        return self.flag==0 and self.position is not None

    def row(self):
        site = self.lenslet
        return {
            "lenslet":site.identity,"grid_row":site.row,"grid_column":site.column,
            "native_x":self.position[0] if self.position else None,
            "native_y":self.position[1] if self.position else None,
            "flux_adu":self.flux,"peak_adu":self.peak,"background_adu":self.background,
            "noise_adu":self.noise,"covered_pixels":self.support,"clipped_pixels":self.clipped,
            "width_x_px":self.width_px[0] if self.width_px else None,
            "width_y_px":self.width_px[1] if self.width_px else None,
            "error_x_px":self.center_error_px[0] if self.center_error_px else None,
            "error_y_px":self.center_error_px[1] if self.center_error_px else None,
            "flags":self.flag,
        }


@dataclass(frozen=True)
class SpotOptions:
    method: str
    minimum_flux: float
    minimum_support: float
    minimum_pixels: int
    background: str
    reject_clipped: bool
    code_ceiling: float
    maximum_edge_fraction: float
    detection_sigma: float

    @classmethod
    def parse(cls,capture,settings):
        method = settings.get("method","centroid")
        background = settings.get("background","perimeter")
        if method not in ("centroid","core-centroid","quadratic-peak"):
            raise InputError("Choose a supported original spot measurement method.")
        if background not in ("perimeter","none"):
            raise InputError("Choose whether to estimate the local detector baseline from the spot perimeter.")
        clipped = settings.get("reject_clipped",True)
        if type(clipped) is not bool:
            raise InputError("The clipped-code option must be true or false.")
        return cls(
            method,float_value(settings.get("minimum_flux",4),"Minimum supported flux",0,1e10),
            float_value(settings.get("minimum_support",.68),"Minimum detector support",.15,1),
            int_value(settings.get("minimum_pixels",3),"Minimum contributing pixels",1,250000),
            background,clipped,
            float_value(capture.sensor.get("ceiling_adu",65535),"Native detector ceiling",1,1e9),
            float_value(settings.get("maximum_edge_fraction",.65),"Largest allowed edge flux fraction",0,1),
            float_value(settings.get("detection_sigma",.5),"Local noise cutoff",0,10),
        )


def perimeter_of(shape):
    border = np.zeros(shape,dtype=bool)
    border[[0,-1],:] = True
    border[:,[0,-1]] = True
    return border


def CCD_values(capture, plane, valid, *, reference=False):
    values = plane.astype(np.float64,copy=True)
    support = valid.astype(bool,copy=True)
    dark = capture.optional("dark")
    if capture.sensor.get("encoding","as-exported") == "subtract-reference-dark":
        values -= dark
    weights = capture.optional("weights")
    if weights is None:
        weights = np.ones(plane.shape,dtype=float)
    else:
        support &= weights>0
    if reference and capture.optional("reference_support") is not None:
        support &= capture.array("reference_support").astype(bool)
    return values,support,weights


def weighted_center(signal, valid, mode):
    rows, columns = np.indices(signal.shape)
    sum_all = float(np.sum(signal))
    if sum_all<=0:
        raise InputError("No positive support is available in this aperture.")
    weights = signal.copy()
    if mode == "core-centroid":
        max_weight = float(weights.max())
        weights[weights<.35*max_weight] = 0
    weights[~valid] = 0
    total = float(weights.sum())
    x = float(np.sum(weights*columns)/total)
    y = float(np.sum(weights*rows)/total)
    if mode == "quadratic-peak":
        candidate = peak_fit(signal,valid)
        if candidate is not None:
            x,y = candidate
    vx = float(np.sum(weights*np.square(columns-x))/total)
    vy = float(np.sum(weights*np.square(rows-y))/total)
    return x,y,vx,vy


def peak_fit(signal, valid):
    ys,xs = np.unravel_index(np.argmax(signal),signal.shape)
    if not (0<ys<signal.shape[0]-1 and 0<xs<signal.shape[1]-1):
        return None
    observed = signal[ys-1:ys+2,xs-1:xs+2]
    allowed = valid[ys-1:ys+2,xs-1:xs+2] & (observed>0)
    if np.count_nonzero(allowed)<6:
        return None
    yy,xx = np.meshgrid([-1.,0,1],[-1.,0,1],indexing="ij")
    flat_x = xx[allowed]
    flat_y = yy[allowed]
    matrix = np.column_stack((flat_x**2,flat_y**2,flat_x*flat_y,flat_x,flat_y,np.ones(len(flat_x))))
    result, _, rank, _ = np.linalg.lstsq(matrix,np.log(observed[allowed]),rcond=1e-10)
    if rank!=6:
        return None
    a,b,c,gx,gy,_ = result
    hessian = np.array([[2*a,c],[c,2*b]])
    if np.max(np.linalg.eigvalsh(hessian)) >= -.005:
        return None
    shift = np.linalg.solve(hessian,-np.array([gx,gy]))
    if np.max(np.abs(shift))>1.0:
        return None
    return float(xs+shift[0]),float(ys+shift[1])


def inspect_tile(lenslet, raw, corrected, present, weights, controls):
    edge = perimeter_of(raw.shape)
    samples = corrected[present & edge]
    floor = float(np.median(samples)) if samples.size and controls.background=="perimeter" else 0.0
    noise = float(1.4826*np.median(abs(samples-np.median(samples)))) if samples.size else 0.
    signal = np.maximum(corrected-floor,0.)*weights
    signal[~present] = 0
    significant = (corrected-floor)>=controls.detection_sigma*noise
    clipped = int(np.count_nonzero(present & (raw>=controls.code_ceiling)))
    n = int(present.sum())
    flux = float(signal[significant].sum())
    peak = float(signal.max())
    flag = 0
    if n < math.ceil(raw.size*controls.minimum_support):
        flag |= int(Reason.MISSING_FRAME)
    if flux < controls.minimum_flux or np.count_nonzero(significant & (signal>0)) < controls.minimum_pixels:
        flag |= int(Reason.LOW_OPEN_SIGNAL)
    if clipped and controls.reject_clipped:
        flag |= int(Reason.CODE_AT_CEILING)
    signal[~significant] = 0
    if flux>0 and float(signal[edge].sum())/flux > controls.maximum_edge_fraction:
        flag |= int(Reason.UNRESOLVED_GEOMETRY)
    if flag or flux <= 0:
        return Spot(lenslet,None,flux,peak,floor,noise,n,clipped,None,None,flag or int(Reason.LOW_OPEN_SIGNAL))
    x,y,vx,vy = weighted_center(signal,present,controls.method)
    width = tuple(math.sqrt(max(0,a)) for a in (vx,vy))
    noise_scale = math.sqrt(max(flux,1)+n*noise*noise)/max(flux,1)
    uncertainty = tuple(max(.015,w*noise_scale) for w in width)
    return Spot(lenslet,(x+lenslet.left,y+lenslet.top),flux,peak,floor,noise,n,clipped,width,uncertainty,0)


def inspect_spots(capture,options,index=0, *, ref=False):
    controls = SpotOptions.parse(capture,options)
    if ref:
        plane = capture.array("reference")
        valid = np.ones(plane.shape,dtype=bool)
    else:
        plane,valid = capture.frame(index)
    data,support,weights = CCD_values(capture,plane,valid,reference=ref)
    spots = tuple(
        inspect_tile(site,plane[site.window],data[site.window],support[site.window],
                     weights[site.window],controls)
        for site in ordered_lenslets(capture)
    )
    return plane,support,spots


@dataclass(frozen=True)
class Gradient:
    axis_values: np.ndarray
    available: np.ndarray
    error: np.ndarray
    units: str
    basis: str
    clock: dict
    spot_rows: tuple[dict,...]

    @property
    def joint(self):
        return np.all(self.available,axis=0)

    def as_table(self):
        for identity in range(self.axis_values.shape[1]):
            yield {
                "lenslet":identity,
                "slope_x":float(self.axis_values[0,identity]) if self.available[0,identity] else None,
                "slope_y":float(self.axis_values[1,identity]) if self.available[1,identity] else None,
                "joint_support":bool(self.joint[identity]),
                "error_x":float(self.error[0,identity]) if self.available[0,identity] else None,
                "error_y":float(self.error[1,identity]) if self.available[1,identity] else None,
            }


def detector_slope_scale(capture,settings):
    px = capture.sensor.get("detector_pitch_um")
    fl = capture.sensor.get("focal_length_mm")
    scale = capture.sensor.get("scale_arcsec_per_px")
    if "angle_arcsec_per_px" in settings:
        scale = float_value(settings["angle_arcsec_per_px"],"Calibrated angle per pixel",1e-6,1e4)
        px = None
    if px is not None and fl is not None:
        return float(px)/(1000.0*float(fl)),"rad"
    if scale is not None:
        return math.radians(float(scale)/3600),"rad"
    return 1.,"px"


def from_camera(capture,settings,index=None):
    if index is None:
        index = frame_number(capture,settings)
    _,_,spots = inspect_spots(capture,settings,index)
    choice = settings.get("reference_kind","auto")
    if choice not in ("auto","measured","nominal"):
        raise InputError("Choose measured reference spots or nominal lenslet axis centres.")
    has_reference = capture.optional("reference") is not None
    use_ref = choice=="measured" or (choice=="auto" and has_reference)
    reference = inspect_spots(capture,settings,ref=True)[2] if use_ref else None
    result = np.full((2,len(spots)),np.nan)
    uncertainty = np.full_like(result,np.nan)
    scale,units = detector_slope_scale(capture,settings)
    for item in spots:
        key = item.lenslet.identity
        anchor = reference[key] if reference is not None else None
        if not item.available or (anchor is not None and not anchor.available):
            continue
        origin = anchor.position if anchor is not None else item.lenslet.nominal
        delta = (np.asarray(item.position)-origin)*scale
        if units == "rad":
            delta = np.arctan(delta)
        result[:,key] = delta
        ref_sigma = anchor.center_error_px if anchor is not None else np.zeros(2)
        uncertainty[:,key] = np.hypot(item.center_error_px,ref_sigma)*scale
    return Gradient(result,np.isfinite(result),uncertainty,units,
                    "Measured detector reference" if reference is not None else "Nominal lenslet centres",
                    original_clock(capture,"camera",index),tuple(item.row() for item in spots))


def from_recorded(capture,settings,index=None):
    vectors = capture.array("recorded_slopes")
    if index is None:
        index = int_value(settings.get("slope_frame",0),"Recorded slope index",0,len(vectors)-1)
    row = vectors[index].astype(float)
    valid = np.isfinite(row)
    if capture.optional("slope_support") is not None:
        valid &= capture.array("slope_support")[index]>0
    sigma = np.where(valid,0.,np.nan)
    return Gradient(row,valid,sigma,capture.sensor.get("slope_unit","original slope unit"),
                    "Original controller slope observation",original_clock(capture,"slope",index),())


def gradients(capture,settings):
    mode = settings.get("gradient_source","camera")
    if mode == "camera":
        return from_camera(capture,settings)
    if mode == "telemetry":
        return from_recorded(capture,settings)
    raise InputError("Choose camera centroids or an original recorded slope vector.")
