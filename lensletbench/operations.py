"""The ordinary workbench operations, their result planes and provenance."""

from dataclasses import dataclass
from types import MappingProxyType
import math

import numpy as np

from . import diagnostics,loop,science,sensors,wavefront
from . import repeats,sampling
from .layers import Analysis,Layer,Reason
from .native import InputError,compact_json,int_value,key_value,object_value,read_json

VERSION = "lensletbench-optics/1.0"


def abundance(v):
    array = np.asarray(v)
    return int(np.count_nonzero(array))


def finite_display(key,title,unit,values, *, palette="diverging",flags=None,bound=None):
    values = np.asarray(values,dtype=float)
    if flags is None:
        flags = np.where(np.isfinite(values),0,int(Reason.MISSING_FRAME)).astype(np.uint16)
    good = (flags==0) & np.isfinite(values)
    visible = values[good]
    if bound is None:
        if palette=="diverging":
            q = max(float(np.quantile(np.abs(visible),.98)) if len(visible) else 0,1e-12)
            bound = (-q,q)
        else:
            if len(visible):
                lo,hi = map(float,np.quantile(visible,[.01,.99]))
                bound = lo,max(hi,lo+max(1e-10,abs(lo)*1e-6))
            else:
                bound = (0.,1.)
    return Layer.build(key,title,unit,palette,values,flags,bound)


def pupil_layer(capture,key,title,unit,vector, *, palette="diverging",bound=None):
    return finite_display(key,title,unit,wavefront.values_grid(capture,vector),palette=palette,bound=bound)


def _source_layer(capture,frame,family="camera",key="detector"):
    raw,valid = capture.frame(frame,family)
    flags = np.where(valid,0,int(Reason.MISSING_FRAME))
    return finite_display(key,"Observed detector counts","ADU",raw,palette="sequential",flags=flags)


def _metric(label,value,unit=None):
    return {"label":label,"value":float(value) if isinstance(value,np.generic) else value,"unit":unit}


def input_overview(capture,settings,alternate):
    frame = sensors.frame_number(capture,settings)
    raw,valid = capture.frame(frame)
    clock = sensors.original_clock(capture,"camera",frame)
    found = []
    for row in sensors.ordered_lenslets(capture):
        box = row.window
        observed = int(valid[box].sum())
        found.append({"lenslet":row.identity,"row":row.row,"column":row.column,
                      "pixel_left":row.left,"pixel_top":row.top,
                      "pixel_width":row.width,"pixel_height":row.height,"valid_pixels":observed,
                      "recorded":observed>0})
    support = np.where(capture.array("pupil")>=0,1,np.nan)
    report = {"detector":capture.public(),"native_clock":clock,"lenslet_rectangles":found,
              "pixel_convention":"Detector columns and rows increase right and down. Pixel centres have integer coordinates.",
              "primary_metric":_metric("Admitted lenslet rectangles",len(found),"lenslets"),
              "masked_at_detector":int((~valid).sum())}
    return (_source_layer(capture,frame),finite_display("pupil","Physical pupil support","area",support,
                                                              palette="zones",bound=(0,1))),report


def read_spots(capture,settings,alternate):
    frame = sensors.frame_number(capture,settings)
    raw,valid,spots = sensors.inspect_spots(capture,settings,frame)
    rows = [one.row() for one in spots]
    signals = np.array([one.flux if one.available else np.nan for one in spots])
    width = np.array([float(np.hypot(*z.width_px)) if z.available else np.nan for z in spots])
    mask = np.array([int(z.available) for z in spots])
    predicted = np.array([z.flag for z in spots])
    support = pupil_layer(capture,"spot-support","Qualified spot windows","observed",mask,
                          palette="zones",bound=(0,1))
    context = {"spot_rows":rows,"original_frame":sensors.original_clock(capture,"camera",frame),
               "admitted_spots":abundance(mask),"rejected_spots":abundance(predicted),
               "computed_over_original_cells":len(spots),
               "primary_metric":_metric("Measured spot identities",abundance(mask),"lenslets"),
               "convention":"Centres and widths come from each independently supported native lenslet rectangle."}
    layers = (_source_layer(capture,frame),support,
              pupil_layer(capture,"spot-flux","Local spot flux","ADU",signals,palette="magnitude"),
              pupil_layer(capture,"spot-width","Spot width magnitude","px",width,palette="magnitude"))
    return layers,context


def gradient_planes(capture,g, prefix="slope"):
    return tuple(pupil_layer(capture,f"{prefix}-{axis}",f"{axis.upper()} {prefix.replace('-',' ')}",g.units,
                             np.where(g.available[j],g.axis_values[j],np.nan))
                 for j,axis in enumerate(("x","y")))


def read_slopes(capture,settings,alternate):
    frame = sensors.gradients(capture,settings)
    vector = frame.axis_values[frame.available]
    report = {"lenslet_slopes":list(frame.as_table()),"original_frame":frame.clock,
              "basis":frame.basis,"source_unit":frame.units,
              "available_components":abundance(frame.available),
              "fully_read_lenslets":abundance(frame.joint),
              "primary_metric":_metric("Admitted vector sites",abundance(frame.joint),"lenslets"),
              "slopes_rms":float(np.sqrt(np.mean(vector**2))) if len(vector) else None}
    return gradient_planes(capture,frame),report


def solve_wavefront(capture,settings,alternate):
    g = sensors.gradients(capture,settings)
    recovered = wavefront.integrate(capture,g,settings)
    groups = np.where(recovered.support,recovered.groups+1,np.nan)
    circ = wavefront.circulation(capture,recovered)
    rows = [link.row(float(delta)) for link,delta in zip(recovered.links,recovered.residuals)]
    rms = (recovered.limits() or {}).get("rms")
    report = {"integration_gauge":recovered.gauge,"slope_basis":g.basis,
              "coordinate_unit":recovered.grid.unit,"output_unit":recovered.quantity,
              "component_table":recovered.component_rows(),"edge_constraints":rows,
              "supported_stations":abundance(recovered.support),
              "residual_rms":float(np.sqrt(np.mean(recovered.residuals**2))),
              "primary_metric":_metric("Relative wavefront RMS",rms,recovered.quantity),
              "condition_estimate":recovered.condition,
              "measured_original":g.clock}
    return (
        pupil_layer(capture,"wavefront","Relative wavefront",recovered.quantity,recovered.values),
        pupil_layer(capture,"pupil-islands","Independently supported pupil islands","component",groups,
                    palette="zones",bound=(0,8)),
        finite_display("circulation","Observed loop closure residual",recovered.quantity,circ),
    ),report


def interpret_modes(capture,settings,alternate):
    native = sensors.gradients(capture,settings)
    fitted = wavefront.modal_fit(capture,native,settings)
    table = fitted.pop("estimate")
    residual = fitted.pop("residual")
    fitted["primary_metric"] = _metric("Measured basis rank",fitted["rank"],"modes")
    fitted["original_frame"] = native.clock
    layers = (
        pupil_layer(capture,"modal-wavefront","Modal pupil estimate",fitted["unit"],table),
        pupil_layer(capture,"residual-x","X slope residual",native.units,residual[0]),
        pupil_layer(capture,"residual-y","Y slope residual",native.units,residual[1]),
    )
    return layers,fitted


def timing(capture,settings,alternate):
    match, context = loop.inspect_timing(capture,settings)
    n = len(match.first_frames)
    cut = min(n,512)
    series = match.offset_s[:cut][None,:]*1000 if cut else np.full((1,1),np.nan)
    common = np.ones((1,cut)) if cut else np.full((1,1),np.nan)
    layers = (
        finite_display("clock-difference","Time difference at shared native frame IDs","ms",series),
        finite_display("clock-support","Exact frame counter linkage","matched",common,palette="zones",bound=(0,1)),
    )
    return layers,context | {"primary_metric":_metric("Matched native frames",n,"frames")}


def _series_image(key,title,values,unit):
    stride = max(1,math.ceil(len(values)/512))
    return finite_display(key,title,unit,values[::stride][None,:]),stride


def trace(capture,settings,alternate):
    values,g,context = loop.observed_replay(capture,settings)
    name = context["measured_units"]
    selected = int(context["original_actuator"])
    chart,step = _series_image("applied-path","Applied command trace",values[:,selected],name)
    layer = [chart]
    if g is not None:
        difference, _ = _series_image("observed-slope-rms","Observed slope magnitude at associated frames",g,
                                     capture.sensor.get("slope_unit","slope unit"))
        layer.append(difference)
    context["image_includes_each_nth_frame"] = step
    context["primary_metric"] = _metric("Original actuator positions",len(values),"frames")
    return tuple(layer),context


def command_image(capture,values):
    positions = capture.optional("actuator_positions")
    if positions is not None:
        xx,p = np.unique(positions[:,0],return_inverse=True)
        yy,q = np.unique(positions[:,1],return_inverse=True)
        if len(xx)*len(yy)<=65536 and len(xx)<=512 and len(yy)<=512:
            pairs = np.column_stack([q,p])
            if len(np.unique(pairs,axis=0))==len(values):
                out = np.full((len(yy),len(xx)),np.nan)
                out[q,p]=values
                return out
    n = max(1,math.ceil(math.sqrt(len(values))))
    out = np.full(n*n,np.nan)
    out[:len(values)]=values
    return out.reshape(n,n)


def calibrated_pokes(capture,settings,alternate):
    relation,predicted,actual,residual,context = loop.calibrate_probes(capture,settings)
    idx = int_value(settings.get("actuator",0),"Calibration actuator index",0,len(relation)-1)
    unit = context["units"]
    context["primary_metric"] = _metric("Held-out slope RMS",context["holdout_rms"],unit)
    context["selected_actuator"] = idx
    layers = (
        pupil_layer(capture,"probe-response-x","Fitted X response per unit command",f"{unit}/command",relation[idx,0]),
        pupil_layer(capture,"probe-response-y","Fitted Y response per unit command",f"{unit}/command",relation[idx,1]),
        pupil_layer(capture,"holdout-original-x","Actual independent X probe",unit,actual[0]),
        pupil_layer(capture,"holdout-predicted-x","Predicted independent X probe",unit,predicted[0]),
        pupil_layer(capture,"probe-residual","Independent X probe residual",unit,residual[0]),
    )
    return layers,context


def correction(capture,settings,alternate):
    if capture.optional("interaction_matrix") is None and "gradient_source" not in settings:
        settings = settings | {"gradient_source":"telemetry"}
    native = sensors.gradients(capture,settings)
    values,predicted,left,context = loop.correction(capture,native,settings)
    unit = context["units"]
    context["primary_metric"] = _metric("Offline command RMS",context["commands_rms"],unit)
    layers = [finite_display("mirror-command","Estimated mirror optical command",unit,command_image(capture,values))]
    if predicted is not None:
        layers.append(pupil_layer(capture,"predicted-slope-x","Expected X mirror response",native.units,predicted[0]))
        layers.append(pupil_layer(capture,"after-correction-x","Residual X with this offline setting",native.units,left[0]))
        layers.append(pupil_layer(capture,"after-correction-y","Residual Y with this offline setting",native.units,left[1]))
    return tuple(layers),context


def authority(capture,settings,alternate):
    if "gradient_source" not in settings and capture.sensor.get("slope_unit")!="rad":
        settings = settings | {"gradient_source":"telemetry"}
    measured = sensors.gradients(capture,settings)
    effect,shape,summary = loop.available_modes(capture,measured,settings)
    summary["primary_metric"] = _metric("Modes above the physical floor",summary["usable_at_floor"],"modes")
    return (
        pupil_layer(capture,"mode-direction-x","Observed X response of mirror mode",measured.units,effect[0]),
        pupil_layer(capture,"mode-direction-y","Observed Y response of mirror mode",measured.units,effect[1]),
        finite_display("mode-actuators","Normalized mirror mode","normalized drive",command_image(capture,shape)),
    ),summary


def focal(capture,settings,alternate):
    first,second,context = science.compare_focal(capture,settings,alternate)
    ratio = second.data.get("on_axis_ideal_ratio")
    metric = _metric("Second frame axial ratio",ratio,"relative") if ratio is not None else _metric(
        "Second focal aperture flux",second.data["aperture_flux_adu"],"ADU")
    context["primary_metric"] = metric
    layers = [
        finite_display("first-focal","First original focal observation","ADU",first.plane,
                       flags=np.where(first.valid,0,int(Reason.MISSING_FRAME)),palette="magnitude"),
        finite_display("second-focal","Second original focal observation","ADU",second.plane,
                       flags=np.where(second.valid,0,int(Reason.MISSING_FRAME)),palette="magnitude"),
    ]
    if context["same_focal_grid"] and context["same_wavelength"]:
        good = first.valid&second.valid
        layers.append(finite_display("focal-difference","Change on common same-band detector pixels","ADU",
                                     np.where(good,second.plane-first.plane,np.nan)))
    return tuple(layers),context


def model_focal(capture,settings,alternate):
    image,context = science.from_reconstructed_wavefront(capture,settings)
    context["primary_metric"] = _metric("Model axial ratio",context["on_axis_ratio"],"relative")
    return (finite_display("model-focal","Focal intensity from the measured pupil","relative",
                           image,palette="magnitude"),),context


def inspect_detector(capture,settings,alternate):
    layers,summary = diagnostics.inspect(capture,settings,alternate)
    summary["primary_metric"] = _metric("Valid detector pixels",summary["original_support_pixels"],"pixels")
    return layers,summary


def compare_slopes(capture,settings,alternate):
    delta,common,report = repeats.slope_compare(capture,alternate,settings)
    units = report["slope_unit"]
    report["primary_metric"] = _metric("Common observed slope vectors",report["common_vectors"],"lenslets")
    return (
        pupil_layer(capture,"repeat-x","Repeat slope difference along X",units,delta[0]),
        pupil_layer(capture,"repeat-y","Repeat slope difference along Y",units,delta[1]),
        pupil_layer(capture,"repeat-support","Co-observed pupil support","pair support",common,
                    palette="zones",bound=(0,1)),
    ),report


def pupil_sampling(capture,settings,alternate):
    sample = sampling.native_sampling(capture,settings)
    unit = sample.statistics["coordinate_unit"]
    sample.statistics["primary_metric"] = _metric(
        "Lenslets meeting local sampling requirement",sample.statistics["lenslets_inside_requirement"],"lenslets"
    )
    layers = [
        pupil_layer(capture,"sampling-x","Closest native X-axis spacing",unit,sample.axis_x,palette="magnitude"),
        pupil_layer(capture,"sampling-y","Closest native Y-axis spacing",unit,sample.axis_y,palette="magnitude"),
        pupil_layer(capture,"sampling-support","Both spacing directions qualified","coverage",sample.usable,
                    palette="zones",bound=(0,1)),
    ]
    if settings.get("show_periodic_content",True):
        texture,context = sampling.periodic_content(capture,settings)
        layers.append(finite_display("pupil-periodic","Observed pupil periodic energy",
                                     f"{context['units']}²",texture,palette="magnitude"))
        sample.statistics["spectral_diagnostic"] = context
    return tuple(layers),sample.statistics


@dataclass(frozen=True)
class Operation:
    name: str
    short: str
    category: str
    handle: object
    second: bool = False
    needs: tuple = ()


OPERATIONS = MappingProxyType({
    "native":Operation("Inspect native lenslet windows","Original", "Detector",input_overview),
    "spots":Operation("Measure supported spot centres","Spots","Detector",read_spots),
    "slopes":Operation("Read calibrated local slopes","Slopes","Pupil",read_slopes),
    "wavefront":Operation("Integrate the observed wavefront","Wavefront","Pupil",solve_wavefront),
    "repeat-slopes":Operation("Compare independent supported slope fields","Slope repeat","Pupil",compare_slopes,True),
    "pupil-sampling":Operation("Inspect the physical pupil sampling support","Sampling","Pupil",pupil_sampling),
    "modes":Operation("Fit pupil modes from the slopes","Modes","Pupil",interpret_modes),
    "timing":Operation("Link original detector and control clocks","Clocks","Loop",timing,needs=("camera_clock","slope_clock")),
    "probe":Operation("Fit and check the mirror probe calibration","Probe calibration","Loop",calibrated_pokes,
                      needs=("probe_commands","probe_response")),
    "correction":Operation("Evaluate an offline mirror correction","Correction","Loop",correction,needs=("response_matrix",)),
    "authority":Operation("Inspect observable mirror modes","Authority","Loop",authority,needs=("interaction_matrix",)),
    "replay":Operation("Replay original applied mirror commands","Replay","Loop",trace,needs=("commands",)),
    "focal":Operation("Compare independent focal observations","Focal repeat","Science",focal,True,needs=("science",)),
    "model-focal":Operation("Propagate a measured pupil model","Focal model","Science",model_focal),
    "detector-diagnostics":Operation("Inspect detector/reference quality","Quality","Detector",inspect_detector,True),
})


def public_operations():
    return [{"id":key,"name":row.name,"short":row.short,"category":row.category,"second":row.second,
             "needs":list(row.needs)} for key,row in OPERATIONS.items()]


def measure(operation,capture,options,second=None):
    key = key_value(operation,"Wavefront operation")
    configuration = object_value(options,"Operation parameters")
    if key not in OPERATIONS:
        raise InputError("Choose a normal detector or optical operation.")
    rule = OPERATIONS[key]
    if second is not None and not rule.second:
        raise InputError("Choose one native observation for this operation.")
    layers,report = rule.handle(capture,configuration,second)
    inputs = (capture,) if second is None else (capture,second)
    metadata = {"title":rule.name,"category":rule.category,
                "acquisition_provenance":[item.source_label for item in inputs],
                "image_coordinates":"Original sample centres or explicitly identified derived raster.",
                "observation_titles":[item.title for item in inputs]}
    summary = read_json(compact_json(metadata | report))
    return Analysis(key,VERSION,tuple(item.input_hash for item in inputs),configuration,summary,tuple(layers))
