"""Immutable, bounded native observation packages for wavefront measurement."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import math
import re
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

import numpy as np
from numpy.lib import format as npformat

VERSION = "lensletbench-observation/1"
MAX_ZIP = 290 * 1024**2
MAX_EXPANDED = 325 * 1024**2
MAX_CELLS = 145_000_000
KEY = re.compile(r"^[a-z][a-z0-9_-]{0,39}$")


class InputError(ValueError):
    """The caller can correct the input and try again."""


def object_value(value, label):
    if not isinstance(value, dict):
        raise InputError(f"{label} must be an object.")
    return value


def string_value(value, label, length=100):
    if not isinstance(value, str) or not value.strip():
        raise InputError(f"{label} is required.")
    cleaned = value.strip()
    if len(cleaned) > length or any(ord(ch) < 32 for ch in cleaned):
        raise InputError(f"{label} contains unsupported characters or is too long.")
    return cleaned


def key_value(value, label):
    text = string_value(value, label, 40)
    if not KEY.fullmatch(text):
        raise InputError(f"{label} must use lowercase letters, numbers, hyphens or underscores.")
    return text


def float_value(value, label, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise InputError(f"{label} needs a numeric value.")
    if not minimum <= value <= maximum or not math.isfinite(value):
        raise InputError(f"{label} must be between {minimum} and {maximum}.")
    return float(value)


def int_value(value, label, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, int):
        raise InputError(f"{label} needs a whole number.")
    if not minimum <= value <= maximum:
        raise InputError(f"{label} must be between {minimum} and {maximum}.")
    return value


def points(value, shape, label="Point"):
    if not isinstance(value, list) or len(value) != 2:
        raise InputError(f"{label} needs column and row coordinates.")
    height, width = shape
    return (int_value(value[0], f"{label} column", 0, width - 1),
            int_value(value[1], f"{label} row", 0, height - 1))


def boolean_value(value, label):
    if type(value) is not bool:
        raise InputError(f"{label} must be true or false.")
    return value


def digest(data):
    return sha256(data).hexdigest()


def _json_scalar(element):
    if isinstance(element,np.generic):
        return element.item()
    raise TypeError(f"Unsupported JSON summary value {type(element).__name__}.")


def compact_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False,default=_json_scalar).encode("utf-8")


def _reject_constant(name):
    raise InputError(f"A metadata number may not use {name}.")


def _unique_keys(items):
    record = {}
    for name, value in items:
        if name in record:
            raise InputError(f"Metadata repeats the key {name}.")
        record[name] = value
    return record


def read_json(data):
    try:
        return json.loads(data, parse_constant=_reject_constant, object_pairs_hook=_unique_keys)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise InputError("Metadata must contain valid UTF-8 JSON.") from exc


def zip_bytes(files):
    output = BytesIO()
    with ZipFile(output, mode="w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path, payload in sorted(files.items()):
            member = ZipInfo(path, date_time=(2020, 1, 1, 0, 0, 0))
            member.compress_type = ZIP_DEFLATED
            member.external_attr = 0o100644 << 16
            archive.writestr(member, payload, compresslevel=6)
    return output.getvalue()


NUMERICAL_FIELDS = frozenset({
    "camera", "ccd_support", "pupil", "reference", "reference_support", "dark", "weights",
    "camera_clock", "pupil_coordinates", "wavefront", "recorded_slopes", "slope_support",
    "slope_clock", "response_matrix", "response_basis", "interaction_matrix", "actuator_positions",
    "actuator_limits", "commands", "command_clock", "science", "science_support", "science_clock",
    "probe_commands", "probe_response", "probe_clock", "mode_vertices",
})


@dataclass(frozen=True)
class Capture:
    info: dict
    fields: dict
    input_hash: str

    @property
    def title(self):
        return self.info["title"]

    @property
    def source_label(self):
        return self.info["provenance"]

    @property
    def sensor(self):
        return self.info["sensor"]

    @property
    def shape(self):
        return self.fields["camera"].shape[-2:]

    @property
    def grid(self):
        return self.fields["pupil"].shape

    @property
    def wave(self):
        return self.sensor.get("wavelength_nm")

    @property
    def cell(self):
        return self.shape[0] // self.grid[0], self.shape[1] // self.grid[1]

    def array(self, field):
        if field not in self.fields:
            raise InputError(f"This observation has no {field.replace('_', ' ')} original.")
        return self.fields[field]

    def optional(self, field, default=None):
        return self.fields.get(field, default)

    def frame(self, index=0, family="camera"):
        stack = self.array(family)
        code = int_value(index, "Frame index", 0, len(stack)-1)
        plane = stack[code]
        mask = self.optional("ccd_support" if family == "camera" else f"{family}_support")
        if mask is None:
            mask = np.ones(plane.shape, dtype=bool)
        elif mask.ndim == 3:
            mask = mask[code]
        return plane, mask.astype(bool, copy=False)

    def public(self):
        return {
            "title": self.title,
            "provenance": self.source_label,
            "instrument": self.info["instrument"],
            "source_note": self.info.get("source_note"),
            "source_url": self.info.get("source_url"),
            "source_sha256": self.info.get("source_sha256"),
            "capture_sha256": self.input_hash,
            "width": self.shape[1],
            "height": self.shape[0],
            "lenslet_rows": self.grid[0],
            "lenslet_cols": self.grid[1],
            "camera_frames": len(self.fields["camera"]),
            "science_frames": len(self.fields.get("science", ())),
            "science_rows": self.info.get("science_rows", []),
            "available": sorted(self.fields),
            "sensor": dict(self.sensor),
            "derived_subset": self.info.get("derived_subset", False),
        }


def shape_guard(array, expected, title):
    if len(array.shape) != len(expected) or any(target is not None and target != value
                                                for value, target in zip(array.shape, expected)):
        raise InputError(f"{title} has an incompatible array shape.")


def separate_flag(fields, identifier, target):
    if identifier not in fields:
        return
    values = fields[identifier]
    expected = fields[target].shape
    if values.shape not in (expected, expected[-2:]) or not np.all((values == 0) | (values == 1)):
        raise InputError(f"The independent {identifier.replace('_', ' ')} must be binary and match its detector.")


def monotone_clock(fields, identifier, count):
    if identifier not in fields:
        return
    times = fields[identifier]
    shape_guard(times, (count,2), identifier)
    if not np.all(np.isfinite(times[:,0])):
        raise InputError(f"{identifier} needs an original numeric frame identifier in every row.")
    if not np.all(times[:,0] == np.floor(times[:,0])):
        raise InputError(f"{identifier} frame identifiers must be whole numbers.")
    if np.any(np.diff(times[:,0]) <= 0) or np.isinf(times[:,1]).any():
        raise InputError(f"{identifier} must retain strictly ordered frame identifiers and finite or unknown times.")
    known = times[:,1][np.isfinite(times[:,1])]
    if np.any(np.diff(known) <= 0):
        raise InputError(f"{identifier} timestamps are not in original acquisition order.")


def _validate_images(header, fields):
    camera = fields.get("camera")
    pupil = fields.get("pupil")
    if camera is None or pupil is None:
        raise InputError("A detector frame stack and an independently declared pupil grid are required.")
    if camera.ndim != 3 or camera.dtype.kind not in "uif" or not np.isfinite(camera).all():
        raise InputError("Detector values must be finite on a numeric frame stack.")
    frames, height, width = camera.shape
    if not (1 <= frames <= 2000 and 8 <= height <= 768 and 8 <= width <= 768):
        raise InputError("Detector stack dimensions exceed the supported reading limits.")
    if pupil.ndim != 2 or pupil.dtype.kind not in "iu" or np.any(pupil < -1):
        raise InputError("The pupil grid uses zero-based original lenslet identifiers and -1 for excluded cells.")
    rows, columns = pupil.shape
    if (
        not (2 <= rows <= 96 and 2 <= columns <= 96) or height % rows or width % columns
        or height // rows < 3 or width // columns < 3
    ):
        raise InputError("The pupil grid must divide the detector into original lenslet rectangles.")
    active = np.sort(pupil[pupil >= 0].astype(np.int64))
    if len(active) < 3 or not np.array_equal(active, np.arange(len(active))):
        raise InputError("Existing lenslet identifiers must each occur once and start at zero.")
    for key in ("dark","weights","reference","reference_support"):
        if key in fields:
            shape_guard(fields[key], (height,width), key)
            if not np.isfinite(fields[key]).all():
                raise InputError(f"The detector calibration field {key} must have finite values.")
    weights = fields.get("weights")
    if weights is not None and np.any(weights < 0):
        raise InputError("Detector weights may not be negative.")
    if "reference_support" in fields:
        if "reference" not in fields:
            raise InputError("A reference mask needs its reference detector observation.")
        separate_flag(fields, "reference_support", "reference")
    separate_flag(fields, "ccd_support", "camera")
    if "science_support" in fields and "science" not in fields:
        raise InputError("Science support requires an independent focal image stack.")
    if "science" in fields:
        science = fields["science"]
        if (science.ndim != 3 or not 1 <= len(science) <= 96 or min(science.shape[1:]) < 9
            or max(science.shape[1:]) > 768 or not np.isfinite(science).all() or np.any(science < 0)):
            raise InputError("Independent focal observations require finite unsigned image samples.")
        separate_flag(fields, "science_support", "science")
        rows = header.get("science_rows", [])
        if not isinstance(rows, list) or len(rows) != len(science):
            raise InputError("Independent focal images need per-frame optical conditions.")
        for idx, row in enumerate(rows):
            row = object_value(row, f"Science condition {idx+1}")
            string_value(row.get("label"), "Science frame label", 96)
            float_value(row.get("wavelength_nm"), "Science wavelength", 100, 5000)
            if row.get("frame_id") is not None:
                int_value(row["frame_id"], "Science frame ID", 0, 2**53-1)
    monotone_clock(fields, "camera_clock", frames)
    if "science_clock" in fields:
        monotone_clock(fields, "science_clock", len(fields["science"]))
    return active.size


def _validate_controls(fields, n):
    if "recorded_slopes" in fields:
        slopes = fields["recorded_slopes"]
        shape_guard(slopes, (None, 2, n), "Recorded slope vectors")
        if not 1 <= len(slopes) <= 30000 or np.isinf(slopes).any():
            raise InputError("Recorded gradients may use NaN for an absent lenslet, within the supported sequence range.")
        if "slope_support" in fields:
            shape_guard(fields["slope_support"], (len(slopes),2,n), "Recorded slope support")
            if not np.all(np.isin(fields["slope_support"], (0,1))):
                raise InputError("Recorded slope support must be binary.")
        monotone_clock(fields, "slope_clock", len(slopes))
    elif "slope_clock" in fields or "slope_support" in fields:
        raise InputError("A recorded slope clock or mask needs its original slope observations.")
    if "pupil_coordinates" in fields:
        shape_guard(fields["pupil_coordinates"], (n,2), "Pupil station coordinates")
    if "wavefront" in fields:
        shape_guard(fields["wavefront"], (n,), "Reference wavefront")
    if "response_matrix" in fields:
        shape_guard(fields["response_matrix"], (2,n,None), "Slope-to-command matrix")
    if "response_basis" in fields:
        m = fields["response_basis"]
        if m.ndim != 2 or not 1 <= m.shape[0] <= 4096 or not 1 <= m.shape[1] <= 4096:
            raise InputError("The modal command basis is not a supported matrix.")
    if "interaction_matrix" in fields:
        shape_guard(fields["interaction_matrix"], (None,2,n), "Physical command interaction matrix")
    actuator_sizes = []
    directions = {"interaction_matrix": 0, "response_matrix": 2, "commands": 1,
                  "actuator_positions": 0, "actuator_limits": 0, "probe_commands": 1}
    for name, axis in directions.items():
        if name in fields:
            array = fields[name]
            if array.ndim <= axis or not 1 <= array.shape[axis] <= 4096:
                raise InputError(f"{name} has an unsupported actuator count.")
            actuator_sizes.append(array.shape[axis])
    if len(set(actuator_sizes)) > 1:
        raise InputError("The command and calibration tables disagree on actuator identity.")
    num_actuators = actuator_sizes[0] if actuator_sizes else 0
    if "actuator_positions" in fields:
        shape_guard(fields["actuator_positions"], (num_actuators,2), "Actuator coordinates")
    if "actuator_limits" in fields:
        lim = fields["actuator_limits"]
        shape_guard(lim, (num_actuators,2), "Actuator bounds")
        if np.any(lim[:,0] >= lim[:,1]):
            raise InputError("Actuator travel bounds must be increasing.")
    if "commands" in fields:
        shape_guard(fields["commands"], (None, num_actuators), "Recorded applied commands")
        if not 1 <= len(fields["commands"]) <= 30000:
            raise InputError("The applied-command series is outside the supported size.")
        monotone_clock(fields, "command_clock", len(fields["commands"]))
    elif "command_clock" in fields:
        raise InputError("The actuator clock references missing command observations.")
    if "probe_response" in fields or "probe_commands" in fields:
        if "probe_response" not in fields or "probe_commands" not in fields:
            raise InputError("A calibration probe requires both command and detector response originals.")
        shape_guard(fields["probe_commands"], (None,num_actuators), "Probe commands")
        shape_guard(fields["probe_response"], (len(fields["probe_commands"]),2,n), "Probe responses")
        monotone_clock(fields, "probe_clock", len(fields["probe_commands"]))
    elif "probe_clock" in fields:
        raise InputError("The probe clock references missing actuator calibration data.")
    for name in NUMERICAL_FIELDS:
        if name in fields and name not in {"camera_clock","slope_clock","command_clock","probe_clock",
                                           "science_clock","recorded_slopes","probe_response"}:
            if not np.isfinite(fields[name]).all():
                raise InputError(f"{name} contains a non-finite value outside an explicitly supported nullable array.")


def validate_capture(header, fields, source):
    title = string_value(header.get("title"), "Observation title", 110)
    kind = header.get("provenance")
    if kind not in {"Procedural teaching observation","Instrument observation","Instrument observation subset"}:
        raise InputError("Declare whether the observation is measured or a procedural teaching sample.")
    string_value(header.get("instrument"), "Instrument source", 125)
    for name, cap in (("source_note", 1100),("source_url", 300),("source_sha256",64)):
        if header.get(name) is not None:
            string_value(header[name], name.replace("_", " ").capitalize(), cap)
    sensor = object_value(header.get("sensor"), "Detector-to-pupil settings")
    coding = sensor.get("encoding", "as-exported")
    if coding not in {"as-exported", "subtract-reference-dark"}:
        raise InputError("The detector bias convention must be declared.")
    if coding == "subtract-reference-dark" and "dark" not in fields:
        raise InputError("The declared detector convention needs a paired dark original.")
    for key, bound in {
        "detector_pitch_um":(.05,1000), "focal_length_mm":(.02,1000),
        "lenslet_pitch_mm":(.0001,500), "wavelength_nm":(100,5000),
        "scale_arcsec_per_px":(1e-6,1e4), "ceiling_adu":(1,1e9),
        "bench_angle_deg":(-360,360)
    }.items():
        if sensor.get(key) is not None:
            float_value(sensor[key],key.replace("_"," "),*bound)
    if (sensor.get("detector_pitch_um") is None) != (sensor.get("focal_length_mm") is None):
        raise InputError("The geometric slope scale needs both detector pitch and lenslet focal length.")
    n = _validate_images(header, fields)
    _validate_controls(fields,n)
    for a in fields.values():
        a.flags.writeable = False
    return Capture(header | {"title":title},fields,digest(source))


def npy_bytes(array):
    target = BytesIO()
    np.save(target,np.ascontiguousarray(array),allow_pickle=False)
    return target.getvalue()


def read_numerical(payload, label, cd_cap=MAX_CELLS):
    stream = BytesIO(payload)
    try:
        if npformat.read_magic(stream) != (1,0):
            raise InputError(f"{label} needs the simple NPY v1 format.")
        shape, fortran, data_type = npformat.read_array_header_1_0(stream,max_header_size=4096)
    except InputError:
        raise
    except (ValueError, EOFError) as exc:
        raise InputError(f"{label} is not a valid numerical layer.") from exc
    if len(shape) < 1 or len(shape) > 3 or any(size < 1 for size in shape):
        raise InputError(f"{label} uses an invalid numerical shape.")
    count = math.prod(shape)
    if data_type.kind not in "biuf" or data_type.itemsize not in (1,2,4,8) or fortran or count > cd_cap:
        raise InputError(f"{label} uses an unsupported numerical representation.")
    if count*data_type.itemsize != len(payload)-stream.tell():
        raise InputError(f"The byte count in {label} differs from its declared numerical extent.")
    return np.frombuffer(payload,dtype=data_type,offset=stream.tell()).reshape(shape)


def build_capture(header, fields):
    items = {}
    inventory = {}
    for name,array in fields.items():
        if name not in NUMERICAL_FIELDS:
            raise ValueError(f"Unknown measurement field {name}")
        body = npy_bytes(array)
        items[f"observations/{name}.npy"] = body
        inventory[name] = {"sha256":digest(body),"size":len(body)}
    items["observation.json"] = compact_json(header | {"format":VERSION,"fields":inventory})
    return zip_bytes(items)


def _parse_observation_zip(payload):
    with ZipFile(BytesIO(payload)) as archive:
        entries = archive.infolist()
        if len(entries) > len(NUMERICAL_FIELDS)+1 or sum(z.file_size for z in entries) > MAX_EXPANDED:
            raise InputError("The observation package exceeds its bounded expanded size or member inventory.")
        names = set(archive.namelist())
        if len(names) != len(entries) or any(z.flag_bits & 1 or z.is_dir() for z in entries):
            raise InputError("The observation package has duplicate, encrypted or directory members.")
        if "observation.json" not in names or archive.getinfo("observation.json").file_size > 120_000:
            raise InputError("An observation package needs a bounded observation.json index.")
        header = object_value(read_json(archive.read("observation.json")), "Observation index")
        if header.get("format") != VERSION:
            raise InputError("The observation format is not recognized.")
        inventory = object_value(header.get("fields"), "Numerical field inventory")
        if not inventory.keys() <= NUMERICAL_FIELDS:
            raise InputError("The observation declares an unknown numerical field.")
        if names != {"observation.json"} | {f"observations/{name}.npy" for name in inventory}:
            raise InputError("The original package members disagree with the observation index.")
        fields = {}
        for name, entry in inventory.items():
            entry = object_value(entry,"Field inventory row")
            content = archive.read(f"observations/{name}.npy")
            if entry.get("size") != len(content) or entry.get("sha256") != digest(content):
                raise InputError(f"The {name} original does not match its declared size and digest.")
            fields[name] = read_numerical(content,name)
        return validate_capture(header,fields,payload)


def parse_capture(data):
    if not data or len(data) > MAX_ZIP:
        raise InputError("Choose a native observation package or supported AOT FITS up to 290 MiB.")
    if data.startswith(b"SIMPLE  ="):
        from .aot import parse_aot
        return parse_aot(data)
    try:
        return _parse_observation_zip(data)
    except InputError:
        raise
    except (BadZipFile, KeyError, OverflowError, ValueError, TypeError, RecursionError, RuntimeError) as exc:
        raise InputError("The native observation package could not be validated.") from exc
