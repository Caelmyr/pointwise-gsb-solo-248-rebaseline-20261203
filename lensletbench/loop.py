"""Read-only adaptive optics calibration and recorded command replay."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.linalg import svd
from scipy.optimize import lsq_linear

from .native import InputError,float_value,int_value
from .sensors import gradients,original_clock


STREAMS = {
    "camera":("camera","camera_clock"),
    "slopes":("recorded_slopes","slope_clock"),
    "commands":("commands","command_clock"),
    "science":("science","science_clock"),
    "probes":("probe_commands","probe_clock"),
}


def clock_for(capture, stream):
    if stream not in STREAMS:
        raise InputError("Select a recorded observation stream.")
    data, timestamps = STREAMS[stream]
    observation = capture.optional(data)
    if observation is None:
        return None
    return capture.optional(timestamps)


def median_interval(clock):
    known=clock[:,1]
    differences = np.diff(known)
    frame_step = np.diff(clock[:,0])
    mask = np.isfinite(differences)&(frame_step>0)
    return float(np.median(differences[mask]/frame_step[mask])) if mask.any() else None


def clock_rows(capture):
    contexts = {}
    for stream, (values, clock) in STREAMS.items():
        data = capture.optional(values)
        if data is None:
            continue
        clocks = capture.optional(clock)
        stats = {
            "frames":len(data),
            "original_frame_first":int(clocks[0,0]) if clocks is not None else None,
            "original_frame_last":int(clocks[-1,0]) if clocks is not None else None,
            "timestamped":int(np.isfinite(clocks[:,1]).sum()) if clocks is not None else 0,
            "time_each_frame_s":median_interval(clocks) if clocks is not None else None,
        }
        contexts[stream] = stats
    return contexts


@dataclass(frozen=True)
class FrameMatch:
    first_indices: np.ndarray
    second_indices: np.ndarray
    first_frames: np.ndarray
    second_frames: np.ndarray
    offset_s: np.ndarray
    adjusted_frames: int

    def rows(self, limit=None):
        hi = len(self.first_frames) if limit is None else limit
        return [{"first_index":int(a),"second_index":int(b),
                 "first_frame":int(fa),"second_frame":int(fb),
                 "time_difference_ms":float(delta*1000) if np.isfinite(delta) else None}
                for a,b,fa,fb,delta in zip(
                    self.first_indices[:hi],self.second_indices[:hi],self.first_frames[:hi],
                    self.second_frames[:hi],self.offset_s[:hi])]


def frame_match(capture,first,second,shift=0):
    original = clock_for(capture,first)
    later = clock_for(capture,second)
    if original is None or later is None:
        raise InputError("Both observation streams need their original frame counters.")
    ref = original[:,0].astype(np.int64)
    target = later[:,0].astype(np.int64)
    shared,fa,fb = np.intersect1d(ref+shift,target,assume_unique=True,return_indices=True)
    # The frame match does not exchange missing timestamp values for the nominal cadence.
    offset = later[fb,1]-original[fa,1]
    return FrameMatch(fa,fb,ref[fa],target[fb],offset,shift)


def inspect_timing(capture,settings):
    first = settings.get("timing_first","camera")
    second = settings.get("timing_second","slopes")
    if first == second:
        raise InputError("Choose two different recorded streams for a clock comparison.")
    shift = int_value(settings.get("frame_shift",0),"Declared hardware frame offset",-500,500)
    found = frame_match(capture,first,second,shift)
    known = found.offset_s[np.isfinite(found.offset_s)]*1000
    both = clock_rows(capture)
    context = {
        "first":first,"second":second,"frame_shift":shift,
        "matched_native_frames":len(found.first_frames),
        "first_unmatched":both[first]["frames"]-len(found.first_frames),
        "second_unmatched":both[second]["frames"]-len(found.second_frames),
        "median_time_difference_ms":float(np.median(known)) if len(known) else None,
        "max_abs_time_difference_ms":float(np.max(np.abs(known))) if len(known) else None,
        "actual_timestamps_on_both":len(known),
        "comparison":"Exact original counters plus the explicitly declared offset.",
        "streams":both,
    }
    context["clock_pairs"] = found.rows(1000)
    return found,context


def _actuator_table(capture, number):
    physical = capture.optional("actuator_positions")
    if physical is None:
        side = max(1,math.ceil(math.sqrt(number)))
        y,x = np.divmod(np.arange(number),side)
        return np.column_stack([x,y]),"indexed table"
    return physical,"original actuator coordinates"


def control_range(capture,n):
    travel = capture.optional("actuator_limits")
    if travel is None:
        return np.full(n,-np.inf),np.full(n,np.inf),False
    return travel[:,0].astype(float),travel[:,1].astype(float),True


def model_response(capture):
    matrix = capture.array("interaction_matrix").astype(float)
    if np.prod(matrix.shape)>12_000_000:
        raise InputError("The physical response matrix exceeds the stable dense processing budget.")
    return matrix


def affected_rows(capture,values):
    x, layout = _actuator_table(capture,len(values))
    lo,hi,limits = control_range(capture,len(values))
    rows = []
    for i, (coordinate, value) in enumerate(zip(x,values)):
        rows.append({
            "actuator":i,"site_x":float(coordinate[0]),"site_y":float(coordinate[1]),
            "command":float(value),
            "lower_bound":float(lo[i]) if limits else None,
            "upper_bound":float(hi[i]) if limits else None,
            "outside_limits":bool(value<lo[i] or value>hi[i]),
        })
    return rows,layout


def predict(capture,commands):
    model = model_response(capture)
    return np.einsum("k,kai->ai",commands,model)


def correction(capture,g,settings):
    sign = settings.get("command_sign","cancel")
    if sign not in ("cancel","follow"):
        raise InputError("Choose a sign convention for the offline command estimate.")
    gain = float_value(settings.get("gain",1),"Relative command gain",0,2)
    target_sign = -1. if sign=="cancel" else 1.
    mode = settings.get("control_path","auto")
    measured = g.available
    if not measured.any():
        raise InputError("There is no usable slope in the chosen input.")
    source = capture.optional("interaction_matrix")
    use_interaction = source is not None if mode=="auto" else mode=="influence"
    if mode not in ("auto","influence","recorded"):
        raise InputError("Choose a known physical interaction matrix or the original controller.")
    if use_interaction:
        model = model_response(capture)
        dtype = capture.sensor.get("slope_unit",g.units)
        if dtype!=g.units:
            raise InputError("This interaction matrix expects the slope units recorded in its source.")
        A = model[:,measured].T
        limits = control_range(capture,A.shape[1])
        rows = A.shape[0]
        if rows*A.shape[1]>4_000_000:
            raise InputError("Restrict this offline bounded solve to an interactively supported response matrix.")
        ridge = float_value(settings.get("damping",.001),"Physical command damping",0,100)
        b = target_sign*gain*g.axis_values[measured]
        if ridge>0:
            diagonal = np.linalg.norm(A,axis=0)
            normalizer = max(np.median(diagonal),1e-16)
            A = np.vstack((A,np.eye(A.shape[1])*ridge*normalizer))
            b = np.concatenate((b,np.zeros(A.shape[1])))
        fit = lsq_linear(A,b,bounds=limits[:2],lsmr_tol=1e-8,max_iter=100)
        if not fit.success:
            raise InputError("The offline bounded command solve did not converge.")
        command = fit.x
        predicted = predict(capture,command)
        residual = g.axis_values+predicted if sign=="cancel" else g.axis_values-predicted
        engine = "Damped least squares using the retained physical interaction matrix"
    else:
        stored = capture.array("response_matrix")
        unit = capture.sensor.get("slope_unit","original slope unit")
        if g.units!=unit:
            raise InputError("The recorded controller expects its own native slope stream.")
        masked = np.where(measured,g.axis_values,0.)
        command = target_sign*gain*np.einsum("ai,aik->k",masked,stored)
        basis = capture.optional("response_basis")
        if basis is not None:
            if basis.shape!=(len(command),len(command)):
                raise InputError("The exported modal conversion has an incompatible command basis.")
            command = basis@command
        predicted,residual = None,None
        engine = "Recorded modal reconstructor applied to the supplied original slope vector"
    rows,coordinates = affected_rows(capture,command)
    result = {
        "report_only":True,"command_basis":engine,"sign_convention":sign,
        "actuators":len(command),"units":capture.sensor.get("actuator_unit","command unit"),
        "valid_slope_components":int(measured.sum()),"missing_slope_components":int((~measured).sum()),
        "known_actuator_limits":capture.optional("actuator_limits") is not None,
        "actuator_layout":coordinates,
        "actuator_rows":rows,
        "commands_rms":float(np.sqrt(np.mean(command**2))),
        "outside_limits":sum(int(x["outside_limits"]) for x in rows),
    }
    if residual is not None:
        result["observed_rms_before"] = float(np.sqrt(np.mean(g.axis_values[measured]**2)))
        result["expected_rms_after"] = float(np.sqrt(np.mean(residual[measured]**2)))
    return command,predicted,residual,result


def _scale_columns(A):
    spreads = np.sqrt(np.sum(A*A,axis=0))
    return np.maximum(spreads,np.median(spreads)*.001+1e-12)


def _fit_retained_design(X,Y,lam):
    dtype = np.isfinite(Y).all(axis=1)
    Y = Y[dtype]
    X = X[dtype]
    if len(Y)<2:
        raise InputError("The retained calibration needs at least two complete independent probe visits.")
    control = _scale_columns(X)
    reg = X/control
    fit = np.linalg.lstsq(
        np.vstack((reg,np.eye(X.shape[1])*lam)),
        np.vstack((Y,np.zeros((X.shape[1],Y.shape[1])))),rcond=1e-10
    )[0]/control[:,None]
    return fit


def calibrate_probes(capture,settings):
    steps = capture.array("probe_commands")
    outputs = capture.array("probe_response")
    if len(steps)<4 or len(steps)*steps.shape[1]>2_500_000:
        raise InputError("Choose a supported dedicated multi-visit actuator response capture.")
    selected = int_value(settings.get("reserved_probe",len(steps)-1),"Independent held-out probe",0,len(steps)-1)
    ridge = float_value(settings.get("probe_damping",.0002),"Calibration regularization",0,10)
    idx = np.arange(len(steps))
    train = idx!=selected
    xy = outputs.shape[1:]
    Y = outputs.reshape(len(steps),-1).astype(float)
    X = np.column_stack([np.ones(len(steps)),steps]).astype(float)
    allowed = np.isfinite(Y[train]).any(axis=0)
    if not allowed.any():
        raise InputError("No original lenslet supplied a physical calibration response.")
    usable_in_training = np.isfinite(Y[train][:,allowed]).all(axis=0)
    allowed[allowed] &= usable_in_training
    available = int(allowed.sum())
    if not available:
        raise InputError("This calibration needs at least one fully observed slope component during the fit.")
    fit = _fit_retained_design(X[train],Y[train][:,allowed],ridge)
    solved = np.full(Y.shape[1],np.nan)
    solved[allowed] = X[selected]@fit
    actual = Y[selected]
    common = np.isfinite(actual)&np.isfinite(solved)
    if not common.any():
        raise InputError("The held-out detector response has no common supported slope component.")
    err = np.where(common,actual-solved,np.nan)
    nvalid = int(common.sum())
    estimate = np.full((steps.shape[1],Y.shape[1]),np.nan)
    estimate[:,allowed] = fit[1:,:]
    singular = np.linalg.svd(X[train],compute_uv=False)
    native = original_clock(capture,"probe",selected)
    info = {"training_visits":int(train.sum()),"probe_holdout":native,
            "holdout_common_components":nvalid,"training_supported_components":available,
            "training_design_rank":int(np.linalg.matrix_rank(X[train])),
            "design_columns":X.shape[1],"minimum_design_singular_value":float(singular[-1]),
            "holdout_rms":float(np.sqrt(np.mean(err[common]**2))),
            "holdout_max":float(np.max(np.abs(err[common]))),
            "units":capture.sensor.get("slope_unit","original slope unit"),
            "holdout_summary":"The separately retained probe response is compared after fitting the other visits."}
    return estimate.reshape((steps.shape[1],*xy)),solved.reshape(xy),actual.reshape(xy),err.reshape(xy),info


def available_modes(capture,g,settings):
    response = model_response(capture)
    if response.shape[0]>320 or response.shape[1]*response.shape[2]>5000:
        raise InputError("A full singular-value analysis is limited to a supported compact response basis.")
    admitted = g.available
    if not admitted.any():
        raise InputError("Choose a pupil with actual supported slope components.")
    matrix = response[:,admitted].T
    lhs, powers, rhs = svd(matrix,full_matrices=False,check_finite=True)
    limit = float_value(settings.get("relative_singular_floor",.015),"Observable modal response floor",0,1)
    cutoff = limit*float(powers[0])
    which = int_value(settings.get("mode_index",0),"Control mode index",0,len(powers)-1)
    derived = np.full(g.available.shape,np.nan)
    derived[admitted] = lhs[:,which]*powers[which]
    return derived,rhs[which],{
        "internal_rank":int(np.linalg.matrix_rank(matrix)),
        "usable_at_floor":int(np.sum(powers>cutoff)),
        "unilluminated_components":int((~admitted).sum()),
        "selected_mode":which,"mode_singular_value":float(powers[which]),
        "rows":[{"mode":j,"relative_response":float(v/powers[0]) if powers[0]>0 else 0,
                 "retained":bool(v>cutoff)} for j,v in enumerate(powers)],
    }


def observed_replay(capture,settings):
    all_cmd = capture.array("commands")
    from_index = int_value(settings.get("command_start",0),"First original command index",0,len(all_cmd)-1)
    count = int_value(settings.get("command_count",12),"Number of original positions",1,30000)
    stop = min(len(all_cmd),from_index+count)
    channel = int_value(settings.get("actuator",0),"Actuator in the replay",0,all_cmd.shape[1]-1)
    commanded = all_cmd[from_index:stop].astype(float)
    low_read,high_read,known = control_range(capture,all_cmd.shape[1])
    observed = commanded[:,channel]
    changed = np.r_[0,np.diff(observed)]
    frame_rows = []
    for j,value in enumerate(observed):
        native = original_clock(capture,"command",j+from_index)
        frame_rows.append(native | {"command":float(value),"change_from_prior_selected":float(changed[j]),
                                    "outside_limits":bool(value<low_read[channel] or value>high_read[channel])})
    phase, compare = None,None
    if clock_for(capture,"slopes") is not None and clock_for(capture,"commands") is not None:
        shift = int_value(settings.get("frame_shift",0),"Declared native applied-command offset",-500,500)
        matched = frame_match(capture,"slopes","commands",shift)
        keep = (matched.second_indices>=from_index)&(matched.second_indices<stop)
        slopes = capture.array("recorded_slopes")[matched.first_indices[keep]]
        if len(slopes):
            finite = np.isfinite(slopes)
            its_mean = np.divide(np.where(finite,slopes**2,0).sum(axis=(1,2)),finite.sum(axis=(1,2)),
                                 out=np.full(len(slopes),np.nan),where=finite.sum(axis=(1,2))>0)
            phase = np.sqrt(its_mean)
            compare = [{"slope_index":int(a),"command_index":int(b),
                        "slope_rms":float(r) if np.isfinite(r) else None}
                       for a,b,r in zip(matched.first_indices[keep],matched.second_indices[keep],phase)]
    center = np.median(commanded,axis=0)
    actuator_table, coordinates = affected_rows(capture,center)
    result = {
        "report_only":True,"first_index":from_index,"retained_commands":len(commanded),
        "original_actuator":channel,"command_rows":frame_rows[:1800],"recorded_range":[float(observed.min()),float(observed.max())],
        "worst_step":float(np.max(np.abs(changed))),"actuator_layout":coordinates,
        "reported_limits":known,"reference_frame_links":compare[:1800] if compare is not None else None,
        "measured_units":capture.sensor.get("actuator_unit","command unit"),
        "median_actuator_positions":actuator_table,
    }
    return commanded,phase,result
