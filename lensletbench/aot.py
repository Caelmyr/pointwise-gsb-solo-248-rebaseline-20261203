"""Reader for the basic AOT FITS telemetry extensions used by the supported instruments."""

from dataclasses import dataclass
import math
import re
import struct

import numpy as np

from .native import InputError, MAX_CELLS, digest, validate_capture

BLOCK_BYTES = 2880
CARD_BYTES = 80
PIXEL_TYPES = {
    8: np.dtype("u1"), 16: np.dtype(">i2"), 32: np.dtype(">i4"), 64: np.dtype(">i8"),
    -32: np.dtype(">f4"), -64: np.dtype(">f8"),
}
AOT_CATALOGUE = "https://doi.org/10.5281/zenodo.8192742"


def block(size):
    return (size + BLOCK_BYTES-1)//BLOCK_BYTES*BLOCK_BYTES


def card_value(raw):
    line = raw.lstrip()
    if line.startswith("'"):
        literal = re.match(r"'((?:''|[^'])*)'",line)
        if literal:
            return literal.group(1).replace("''","'").strip()
        raise InputError("A quoted AOT header card is incomplete.")
    return line.partition("/")[0].strip()


@dataclass(frozen=True)
class Extension:
    cards: dict
    offset: int
    size: int
    axes: tuple[int, ...]

    @property
    def name(self):
        return self.cards.get("EXTNAME","PRIMARY")

    def table_columns(self):
        count = int(self.cards.get("TFIELDS",0))
        if not 1 <= count <= 100:
            raise InputError("An AOT table has an unsupported number of columns.")
        return [(self.cards[f"TTYPE{index}"],self.cards[f"TFORM{index}"])
                for index in range(1,count+1)]


def read_extensions(data):
    headers = {}
    position = 0
    view = memoryview(data)
    while position < len(data):
        if len(headers) >= 140:
            raise InputError("The AOT file contains too many extensions.")
        start = position
        cards = {}
        found_end = False
        while position-start < 96*BLOCK_BYTES:
            if position+BLOCK_BYTES > len(data):
                raise InputError("An AOT header ends before its required FITS boundary.")
            page = view[position:position+BLOCK_BYTES]
            for idx in range(0,BLOCK_BYTES,CARD_BYTES):
                text = bytes(page[idx:idx+CARD_BYTES]).decode("ascii")
                keyword = text[:8].strip()
                if keyword == "END":
                    found_end = True
                    break
                if keyword and text[8:10] == "= ":
                    cards[keyword] = card_value(text[10:])
            position += BLOCK_BYTES
            if found_end:
                break
        if not found_end:
            raise InputError("An AOT extension has no bounded END header card.")
        rank = int(cards.get("NAXIS",0))
        if not 0 <= rank <= 4:
            raise InputError("An AOT extension has an unsupported rank.")
        dims = tuple(int(cards[f"NAXIS{x+1}"]) for x in range(rank))
        count = math.prod(dims) if dims else 0
        if any(not 0 <= axis <= MAX_CELLS for axis in dims) or not 0 <= count <= MAX_CELLS:
            raise InputError("An AOT extension exceeds the supported numerical extent.")
        dtype = PIXEL_TYPES[int(cards.get("BITPIX",8))]
        additional = int(cards.get("PCOUNT",0))
        instances = int(cards.get("GCOUNT",1))
        if additional < 0 or instances != 1:
            raise InputError("FITS random groups are outside the basic AOT format.")
        length = (count+additional)*dtype.itemsize
        stop = position+block(length)
        if stop > len(data):
            raise InputError("An AOT extension is shorter than its declared numerical length.")
        entry = Extension(cards,position,length,dims)
        if entry.name in headers:
            raise InputError("Repeated extension names cannot be assigned unambiguously.")
        headers[entry.name] = entry
        position = stop
    if "AOT_TIME" not in headers or "AOT_WAVEFRONT_SENSORS" not in headers:
        raise InputError("The FITS file needs its AOT wavefront sensor and clock tables.")
    return headers


def extract_image(data, ext):
    if ext.cards.get("XTENSION") not in {"IMAGE","IMAGE   "} or not ext.axes or min(ext.axes) == 0:
        raise InputError(f"{ext.name} does not contain a regular numerical image.")
    dtype = PIXEL_TYPES[int(ext.cards["BITPIX"])]
    count = math.prod(ext.axes)
    value = np.frombuffer(data,dtype=dtype,count=count,offset=ext.offset)
    result = value.reshape(tuple(reversed(ext.axes)))
    scale = fits_float(ext.cards.get("BSCALE",1))
    zero = fits_float(ext.cards.get("BZERO",0))
    if dtype.kind == "i" and dtype.itemsize == 2 and zero == 32768 and scale == 1:
        return (result.astype(np.int32)+32768).astype(np.uint16)
    if scale != 1 or zero != 0:
        return result.astype(np.float64)*scale+zero
    return result.astype(result.dtype.newbyteorder("="),copy=False)


def fits_float(value):
    return float(str(value).replace("D","E"))


def pointer_value(payload, position, repeat, element, end, heap):
    if element == "P":
        size = 8
        code = ">ii"
    else:
        size = 16
        code = ">qq"
    if repeat != 1 or position+size > end:
        raise InputError("AOT variable clock columns must contain a single pointer.")
    count, start = struct.unpack_from(code,payload,position)
    if count < 0 or count > 30000 or start < 0 or heap+start+count*8 > end:
        raise InputError("An AOT clock points beyond its heap or has too many original entries.")
    a = np.frombuffer(payload,dtype=">f8",count=count,offset=heap+start) if count else np.empty(0)
    return a.astype(np.float64,copy=True),size


def time_table(data, ext):
    if ext.cards.get("XTENSION") != "BINTABLE" or len(ext.axes)!=2:
        raise InputError("AOT_TIME must be an ordinary FITS binary table.")
    columns = ext.table_columns()
    step, rows = ext.axes
    table_size = step*rows
    heap = ext.offset+int(ext.cards.get("THEAP",table_size))
    end = ext.offset+ext.size
    if not ext.offset+table_size <= heap <= end or not 1 <= rows <= 100:
        raise InputError("The AOT time table has an invalid heap or row count.")
    locations = {}
    for num in range(rows):
        row_start = ext.offset+step*num
        index = row_start
        fields = {}
        for key, form in columns:
            descriptor = re.fullmatch(r"(\d*)([APQ])([D]?)(?:\(\d*\))?",form)
            if not descriptor:
                raise InputError("The AOT time table uses an unsupported FITS field descriptor.")
            repeat = int(descriptor[1] or "1")
            if descriptor[2] == "A":
                word = data[index:index+repeat]
                fields[key] = word.decode("ascii").strip(" \x00")
                index += repeat
            else:
                fields[key],width = pointer_value(data,index,repeat,descriptor[2],end,heap)
                index += width
        if index!=row_start+step:
            raise InputError("The AOT clock column sizes conflict with its row width.")
        uid = fields["UID"]
        if not uid or uid in locations:
            raise InputError("The AOT time table needs distinct original row identities.")
        locations[uid] = fields
    return locations


def _clock_for(extensions, filenames, count, clocks):
    source = extensions[filenames].cards.get("TIME_UID", "")
    found = re.fullmatch(r"ROWREF<(.+)>", source)
    if not found or found[1] not in clocks:
        return None
    clock = clocks[found[1]]
    frames, times = clock["FRAME_NUMBERS"], clock["TIMESTAMPS"]
    if len(frames)!=count:
        return None
    known = times if len(times)==count else np.full(count,np.nan)
    return np.column_stack([frames,known])


PROFILES = {
    "ERIS": {
        "camera": "HO PIXELS", "pupil": "LO WFS SUBAPERTURE MASK", "dark": "HOACQ.DET1.DARK",
        "weights": "HOACQ.DET1.WEIGHT", "slopes": "GRADIENTS",
        "controls": "CLMATRIXOPTIMISER.S2M", "basis": "CLMATRIXOPTIMISER.M2V",
        "commands": "DSM_POSITIONS", "actuator_reference": "HOCTR.ACT_POS_REF_MAP_WITH_OFFSETS",
    },
    "ERIS laser guide": {
        "camera": "LGS PIXELS", "pupil": "LGS WFS SUBAPERTURE MASK", "dark": "LGSACQ.DET1.DARK",
        "weights": "LGSACQ.DET1.WEIGHT", "slopes": "LGS GRADIENTS",
        "controls": "CLMATRIXOPTIMISER.S2M", "basis": "CLMATRIXOPTIMISER.M2V",
        "commands": "DSM_POSITIONS", "actuator_reference": "LGSCTR.ACT_POS_REF_MAP_WITH_OFFSETS",
    },
    "ERIS natural truth sensor": {
        "camera": "LO PIXELS", "pupil": "LO WFS SUBAPERTURE MASK",
    },
    "PAPYRUS": {
        "camera": "CBLUE FRAMES", "pupil": "SH SUBAPERTURE MASK", "dark": "OCAM2K DARK",
        "slopes": "PAPYRUS SH SLOPES", "controls": "PAPYRUS CONTROL MATRIX",
        "influence": "PAPYRUS INTERACTION MATRIX", "commands": "PAPYRUS DM COMMANDS",
        "actuator_reference": "DM FLAT(I.E CLOSED ON STATIC ABERATIONS)",
    },
}


def identify(extensions,preferred=None):
    if preferred and preferred not in PROFILES:
        raise InputError("Select one supported AOT detector profile.")
    inventory = [(preferred,PROFILES[preferred])] if preferred else PROFILES.items()
    for name, settings in inventory:
        if settings["camera"] in extensions and settings["pupil"] in extensions:
            return name,settings
    raise InputError("This FITS layout is not one of the documented ERIS or PAPYRUS Shack–Hartmann formats.")


def accessible(extensions, spec, key):
    name = spec.get(key)
    if not name or name not in extensions or not extensions[name].axes or min(extensions[name].axes)==0:
        return None
    return name


def add_clock(fields, extensions, clocks, field, name, count):
    candidate = _clock_for(extensions,name,count,clocks)
    if candidate is not None:
        fields[field] = candidate


def _import_frames(payload, extensions, spec, clocks):
    fields = {}
    for field in ("camera","pupil","dark","weights"):
        name = accessible(extensions,spec,field)
        if name:
            fields[field] = extract_image(payload,extensions[name])
    before = fields["camera"]
    if before.ndim!=3:
        raise InputError("The source wavefront detector does not hold a frame stack.")
    usable = fields["pupil"]
    if usable.ndim!=2:
        raise InputError("The detector's source subaperture map is not a grid.")
    # A scalar CCD weight zero is its calibration support. Unavailable per-frame
    # hardware masks are left unspecified in the original inventory.
    if "weights" in fields:
        fields["ccd_support"] = (fields["weights"] > 0).astype(np.uint8)
    add_clock(fields,extensions,clocks,"camera_clock",spec["camera"],len(before))
    return fields


def _import_telemetry(payload, extensions, spec, clocks, fields):
    for logical, profile, time_field in (
        ("recorded_slopes","slopes","slope_clock"),("commands","commands","command_clock")
    ):
        name = accessible(extensions,spec,profile)
        if name:
            values = extract_image(payload,extensions[name])
            fields[logical] = values
            add_clock(fields,extensions,clocks,time_field,name,len(values))
    path = accessible(extensions,spec,"controls")
    if path:
        controls = extract_image(payload,extensions[path])
        fields["response_matrix"] = np.transpose(controls,(1,2,0))
    path = accessible(extensions,spec,"basis")
    if path:
        fields["response_basis"] = extract_image(payload,extensions[path])
    path = accessible(extensions,spec,"influence")
    if path:
        influence = extract_image(payload,extensions[path])
        fields["interaction_matrix"] = np.transpose(influence,(2,1,0))


def aot_subset(payload, name, max_frames=None, source_url=None, source_sha256=None, preferred=None):
    extensions = read_extensions(payload)
    clocks = time_table(payload,extensions["AOT_TIME"])
    label, spec = identify(extensions,preferred)
    fields = _import_frames(payload,extensions,spec,clocks)
    _import_telemetry(payload,extensions,spec,clocks,fields)
    limited = max_frames is not None and max_frames < len(fields["camera"])
    if limited:
        fields["camera"] = fields["camera"][:max_frames]
        if "camera_clock" in fields:
            fields["camera_clock"] = fields["camera_clock"][:max_frames]
    configuration = {
        "encoding":"as-exported",
        "ceiling_adu":65535,
        "actuator_unit":"instrument command unit",
        "slope_unit":"instrument slope unit",
    }
    if label == "ERIS":
        configuration["scale_arcsec_per_px"] = .41
    header = {
        "title":name,
        "provenance":"Instrument observation subset" if limited else "Instrument observation",
        "instrument":f"{label} Shack–Hartmann sensor",
        "source_note":"AOT original telemetry extension values. The detector export and attached dark are separate records. Frame counters bind original observations. Camera calibration and controller units remain explicitly distinct.",
        "source_url":source_url or AOT_CATALOGUE,
        "source_sha256":source_sha256 or digest(payload),
        "derived_subset":limited,
        "sensor":configuration,
    }
    return header,fields


def parse_aot(payload):
    try:
        header,fields = aot_subset(payload,"Imported AOT observation")
        return validate_capture(header,fields,payload)
    except InputError:
        raise
    except (ValueError, TypeError, UnicodeError, OverflowError, KeyError, struct.error) as exc:
        raise InputError("The AOT FITS cannot be read with its declared geometry and clocks.") from exc
