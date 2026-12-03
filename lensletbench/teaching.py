"""Physically sampled, clearly procedural detector observations for the optical bench."""

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path

import numpy as np
from scipy.fft import fft2,fftshift

from .native import InputError,build_capture

FIXTURES = Path(__file__).resolve().parent/"fixtures"


@dataclass(frozen=True)
class Scene:
    identity: str
    title: str
    rows: int
    columns: int
    lenslet_mm: float
    angle_deg: float
    split: bool = False
    finite_beacon: bool = False


SCENES = {
    scene.identity:scene for scene in [
        Scene("split-pupil","Split pupil · reference and mirror series",11,13,.53,0,True),
        Scene("turned-pupil","Rotated pupil · second mirror calibration",11,13,.53,23,True),
        Scene("coarse-array","Coarse lenslet array · same bench",5,5,1.378,0),
        Scene("fine-array","Fine lenslet array · same bench",12,12,.574,0),
        Scene("finite-beacon","Finite beacon · separate focal arm",11,13,.53,0,False,True),
    ]
}
COLOR_PATHS = {
    "eris-ngs":("ERIS natural guide star · instrument subset","eris-ngs.zip"),
    "eris-lgs":("ERIS laser guide star · instrument subset","eris-lgs.zip"),
    "eris-truth":("ERIS natural truth arm · instrument subset","eris-truth.zip"),
    "papyrus":("PAPYRUS mirrored observation · instrument subset","papyrus.zip"),
}


def public_scenes():
    values = [{"id":key,"title":row.title,"kind":"Procedural teaching observation"}
              for key,row in SCENES.items()]
    for key,(label,path) in COLOR_PATHS.items():
        if (FIXTURES/path).is_file():
            values.append({"id":key,"title":label,"kind":"Instrument observation subset"})
    return values


def _rotation(angle):
    phi = math.radians(angle)
    return np.array([[math.cos(phi),-math.sin(phi)],[math.sin(phi),math.cos(phi)]])


def grid(scene):
    y,x = np.indices((scene.rows,scene.columns),dtype=float)
    x -= (scene.columns-1)/2
    y -= (scene.rows-1)/2
    p = (x/(scene.columns*.5))**2+(y/(scene.rows*.5))**2 <= .93
    if scene.split:
        p[:,scene.columns//2] = False
    pupil = np.full(x.shape,-1,dtype=np.int16)
    pupil[p] = np.arange(np.count_nonzero(p))
    return pupil,np.column_stack((x[p],y[p]))*scene.lenslet_mm


def coordinates_for_actuators():
    where = np.array([(x,y) for y in (-1.7,0,1.7) for x in (-2.2,-.73,.73,2.2)])
    return where


def deformation(pupil_positions,mirror_positions,angle):
    rotated = pupil_positions@_rotation(angle).T
    delta = rotated[None,:,:]-mirror_positions[:,None,:]
    scale = 1.06
    radial = np.exp(-np.sum(np.square(delta),axis=-1)/(2*scale**2))
    physical = -radial[:,:,None]*delta/scale**2*1e-6
    gradients = physical@_rotation(angle)
    return gradients.transpose((0,2,1))


def wavefront_slopes(scene,pupil_xy,interval):
    dx,dy = pupil_xy.T
    time = interval*.022
    span = 95
    k1 = .66
    k2 = 1.72
    spread = span*k1*np.sin(k1*(dx-.27*time))
    astig = 15*k2*np.cos(k2*(dx-.09*time))*np.cos(.8*dy)
    axis_x = (spread+astig+8*dy+17)*1e-6
    axis_y = (27*np.sin(.79*(dy+.11*time))-.8*15*np.sin(k2*dx)*np.sin(.8*dy)+8*dx-9)*1e-6
    measured = np.asarray((axis_x,axis_y))
    if scene.finite_beacon:
        measured += (pupil_xy/4200).T
    return measured


def simulate_camera(pupil,lenslet_slopes,noise,mask=None,dark=None, *, seed):
    block = 12
    shape = pupil.shape[0]*block,pupil.shape[1]*block
    y,x = np.indices(shape)
    static = 114+3*np.sin(x/21)+1.4*np.cos(y/19)
    offset = static if dark is None else dark.astype(float)
    renderer = np.random.default_rng(seed)
    frame = offset+renderer.normal(0,noise,size=shape)
    sub_y,sub_x = np.indices((block,block))
    mm = .0078/17.2
    for r,c in np.argwhere(pupil>=0):
        lenslet = pupil[r,c]
        beam_x,beam_y = 5.5+np.tan(lenslet_slopes[:,lenslet])/mm
        centroid_bias = .08*np.sin(c*.23)+.06*np.cos(r*.43)
        beam_x += centroid_bias
        beam_y -= centroid_bias
        amplitude = 5400*float(.83+.17*np.cos((r-c)*.17))
        spread = 1.18 + .12*np.sin(r/2)
        spot = amplitude*np.exp(-((sub_x-beam_x)**2+(sub_y-beam_y)**2)/(2*spread**2))
        roi = np.s_[r*block:(r+1)*block,c*block:(c+1)*block]
        frame[roi] += spot
    if mask is not None:
        frame[~mask] = 0.
    return np.clip(np.rint(frame),0,65535).astype(np.uint16)


def _focal_samples(scene):
    count = 112
    y,x = np.indices((count,count),dtype=float)
    y -= (count-1)/2
    x -= (count-1)/2
    pupil = (x*x+y*y) <= (count*.38)**2
    if scene.split:
        pupil &= abs(x)>6
    plane = (118*np.cos(x/31)+67*np.sin(y/40)+.14*x*y)
    flat = (pupil.sum()**2)
    levels = [
        ("Independent focal exposure before correction",660,.66,0.),
        ("Independent focal exposure after reference correction",660,.21,0.),
        ("First independent infrared focal reference",850,.64,.012),
        ("Second independent infrared focal reference",850,.26,-.008),
    ]
    images=[]
    specs=[]
    masks=[]
    for index,(title,band,amount,tip) in enumerate(levels):
        phase = plane*amount+tip*band*x
        if scene.split:
            phase = phase + np.where(x>0,[630,660,770,850][index],0)
        optical = pupil*np.exp(2j*np.pi*phase/band)
        psf = np.abs(fftshift(fft2(optical,s=(128,128))))**2/flat
        rng = np.random.default_rng(2800+index)
        sample = np.rint(np.clip(rng.normal(2.6,.5,psf.shape) + psf*30000,0,65535)).astype(np.uint16)
        images.append(sample)
        valid = np.ones(sample.shape,dtype=np.uint8)
        if index==3:
            valid[2:9,10:14] = 0
        masks.append(valid)
        specs.append({"label":title,"wavelength_nm":band,"ideal_peak_adu":30000,
                      "axis_x":64,"axis_y":64,"frame_id":2020+index})
    return np.asarray(images),np.asarray(masks),specs


def _recorded_commands(capture_length,actuators):
    theta = np.arange(capture_length)*.21
    coordinates = np.arange(actuators)
    return 22*np.sin(theta[:,None]+coordinates[None,:]*.58)


def _clocks(start,length,seconds_per_frame,offset=0.0):
    original = start+np.arange(length)
    times = 6.25+original*seconds_per_frame+offset
    return np.column_stack((original,times))


def _probe_sequence(actuators,response,scene):
    identity = np.eye(actuators)
    positions = np.vstack((np.zeros((1,actuators)),identity*27,-identity*27,13*np.cos(np.arange(actuators)/3)))
    original = np.einsum("ka,aij->kij",positions,response)
    fluctuation = np.random.default_rng(300+int(scene.angle_deg)).normal(0,.00000018,original.shape)
    original += fluctuation
    zero_drift = np.linspace(-3.1e-6,1.2e-6,response.shape[-1])
    original += np.broadcast_to(zero_drift,(len(positions),2,len(zero_drift)))
    return positions,original


def _case_fields(scene):
    pupil, locations = grid(scene)
    actuator_positions = coordinates_for_actuators()
    influences = deformation(locations,actuator_positions,scene.angle_deg)
    num = len(actuator_positions)
    lengths = 22
    requested = _recorded_commands(lengths,num)
    cameras = []
    masked = []
    measurements = []
    expected = []
    width = scene.columns*12
    height = scene.rows*12
    row,col = np.indices((height,width))
    dark = np.rint(114+3*np.sin(col/21)+1.4*np.cos(row/19)).astype(np.uint16)
    separate_reference = np.zeros((2,len(locations)))
    reference = simulate_camera(pupil,separate_reference,.62,None,dark,seed=55)
    for i in range(lengths):
        came = wavefront_slopes(scene,locations,i)
        result = came+np.einsum("k,kai->ai",requested[i],influences)
        expected.append(result)
        exists = np.ones((height,width),dtype=bool)
        if i in (2,13):
            exists[height//2-2:height//2+3,12:17] = False
        if scene.angle_deg and i in (4,8):
            exists[20:24,28:39] = False
        cameras.append(simulate_camera(pupil,result,1.5,exists,dark,seed=190+4*i))
        masked.append(exists)
    commands,probe = _probe_sequence(num,influences,scene)
    model = influences.reshape((num,-1)).T
    saved_operator = np.linalg.pinv(model,rcond=1e-7).reshape((num,2,len(locations))).transpose(1,2,0)
    science,science_mask,science_rows = _focal_samples(scene)
    signals = np.asarray(expected[1:])
    signals += np.random.default_rng(311).normal(0,1e-7,signals.shape)
    fields = {
        "camera":np.asarray(cameras),"ccd_support":np.asarray(masked,dtype=np.uint8),
        "pupil":pupil,"reference":reference,"reference_support":np.ones(dark.shape,dtype=np.uint8),
        "dark":dark,"pupil_coordinates":locations,
        "camera_clock":_clocks(1000,lengths,.02),"recorded_slopes":signals,
        "slope_clock":_clocks(1001,len(signals),.02,.00042),
        "response_matrix":saved_operator,"interaction_matrix":influences,
        "actuator_positions":actuator_positions,
        "actuator_limits":np.column_stack((np.full(num,-145.),np.full(num,145.))),
        "commands":requested[2:],"command_clock":_clocks(1002,len(requested)-2,.02,.0017),
        "science":science,"science_support":science_mask,"science_clock":_clocks(2020,len(science),.08,.03),
        "probe_commands":commands,"probe_response":probe,"probe_clock":_clocks(3000,len(probe),.16,.03),
    }
    return fields,science_rows


def scene_capture(scene):
    fields,science_rows = _case_fields(scene)
    source_note = "Procedural bench with separate spot, reference, actuator probe and focal-plane observations. Detector gains, pupil obstruction and camera times are simulated and carry their original condition labels."
    if scene.finite_beacon:
        source_note += " The finite-distance wavefront has a separate synthetic focal-plane arm."
    card = {
        "title":scene.title,"provenance":"Procedural teaching observation",
        "instrument":"Procedural lenslet and mirror bench",
        "source_note":source_note,"derived_subset":False,
        "sensor":{"detector_pitch_um":7.8,"focal_length_mm":17.2,"lenslet_pitch_mm":scene.lenslet_mm,
                  "wavelength_nm":660,"ceiling_adu":65535,"bench_angle_deg":scene.angle_deg,
                  "slope_unit":"rad","actuator_unit":"nm of optical path","coordinate_unit":"mm",
                  "encoding":"subtract-reference-dark"},
        "science_rows":science_rows,
    }
    return build_capture(card,fields)


@lru_cache(maxsize=5)
def capture_bytes(key):
    if key in SCENES:
        return scene_capture(SCENES[key])
    if key in COLOR_PATHS:
        _,filename = COLOR_PATHS[key]
        path = FIXTURES/filename
        if path.exists():
            return path.read_bytes()
    raise InputError("Choose an available independently labelled observation.")
