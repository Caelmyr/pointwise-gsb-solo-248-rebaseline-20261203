"""Drive the real LensletBench HTTP API to build and Save the island-pupil
adjustment order. Uses only stdlib + the local server on 127.0.0.1:20651."""
import json
import time
import urllib.request
import uuid
from pathlib import Path

BASE = "http://127.0.0.1:20651"
INPUTS = Path("/workspace/data/island-pupil-inputs")
OUT = Path("/workspace/.task/out")
EVID = OUT / "evidence"
EVID.mkdir(parents=True, exist_ok=True)
TASK_OUT = Path("/workspace/task-output")
TASK_OUT.mkdir(parents=True, exist_ok=True)

STAMPS = "2026-12-02T22:15:00Z"


def http(method, path, payload=None, raw=None, ctype="application/json", timeout=120):
    url = BASE + path
    if raw is not None:
        data = raw
        headers = {"Content-Type": ctype}
    elif payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
    else:
        data = None
        headers = {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read()
        return resp.status, body


def upload_zip(stem):
    path = INPUTS / f"{stem}.zip"
    boundary = "----lb" + uuid.uuid4().hex
    content = path.read_bytes()
    parts = []
    parts.append(f"--{boundary}\r\n".encode())
    parts.append(
        f'Content-Disposition: form-data; name="file"; filename="{stem}.zip"\r\n'
        f"Content-Type: application/zip\r\n\r\n".encode())
    parts.append(content)
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    raw = b"".join(parts)
    status, body = http("POST", "/api/captures", raw=raw,
                        ctype=f"multipart/form-data; boundary={boundary}", timeout=300)
    d = json.loads(body)
    return d["capture"]["id"], d.get("added"), d["capture"].get("title")


def measure(op, capture_id, options):
    status, body = http("POST", "/api/measure",
                        {"operation": op, "capture_id": capture_id, "options": options},
                        timeout=300)
    d = json.loads(body)
    return d["id"], d


def save_run(run_id, label, notes):
    status, body = http("POST", f"/api/results/{run_id}/save",
                        {"label": label, "notes": notes}, timeout=120)
    return json.loads(body)


def download(path, dest):
    status, body = http("GET", path, timeout=300)
    dest.write_bytes(body)
    return len(body)


# ---------- load computed evidence ----------
relay = json.loads((OUT / "relay_signoff.json").read_text(encoding="utf-8"))
enum_path = OUT / "joint_solutions.json"
enum_note = "见 joint_solutions.json（1nm 网格穷举；修正参数化后复核）"

# ---------- 1. import every original ZIP through the Open observation entry ----------
stems = ["bench-11", "return-21", "return-34", "return-57", "return-68", "return-73"]
caps = {}
for stem in stems:
    cid, added, title = upload_zip(stem)
    caps[stem] = cid
    print(f"upload {stem:10s} -> {cid} added={added} title={title}", flush=True)

# ---------- 2. app-native focal witness measurements ----------
findings = []

def focal_pair(stem, f0, f1, label, notes, tag):
    rid, resp = measure("focal", caps[stem],
                        {"science_frame": f0, "comparison_science_frame": f1})
    summ = resp.get("result", {}).get("summary", {})
    first = summ.get("first", {}); second = summ.get("second", {})
    print(f"[{tag}] run {rid}")
    print(f"   first  frame {first.get('frame',{}).get('index') if isinstance(first.get('frame'),dict) else first.get('frame')} "
          f"{first.get('independent_optical_condition')} onax={first.get('on_axis_ideal_ratio')}")
    print(f"   second frame {second.get('frame',{}).get('index') if isinstance(second.get('frame'),dict) else second.get('frame')} "
          f"{second.get('independent_optical_condition')} onax={second.get('on_axis_ideal_ratio')}")
    saved = save_run(rid, label, notes)
    print(f"   SAVED as '{label}' stage={saved.get('stage') or saved.get('run',{}).get('stage')}")
    findings.append({"tag": tag, "run_id": rid, "label": label,
                     "capture": stem, "frames": [f0, f1],
                     "first_onax": first.get("on_axis_ideal_ratio"),
                     "second_onax": second.get("on_axis_ideal_ratio")})
    return rid


n1 = ("用新片自身读数核实+137探针：蓝光660两帧全像素与(a=1080,b=1515)模型零误差；"
      "反向符号假设最大残差33829ADU，证探针方向为中镜+137nm，见证可用。")
r_s1 = focal_pair("bench-11", 0, 1,
                  "见证核实 bench-11 蓝光660 未拨1100 vs 中镜+137实测1101", n1, "blue-probe")

n2 = ("用新片自身读数核实+137探针：近红外850两帧全像素与(a=1080,b=1515)模型零误差；"
      "探针相位旋转58.0度与+137/850一致，反向假设不成立，见证可用。")
r_s2 = focal_pair("bench-11", 2, 3,
                  "见证核实 bench-11 近红外850 未拨1102 vs 中镜+137实测1103", n2, "nir-probe")

n3 = ("收件处先读本次实拨与采用波段原焦面：return-21 f2100 蓝光660 中镜实拨+217.5nm，"
      "中心44609ADU/理想46000=0.9698≥0.90；同片f2101近红外同拨位中心4833=0.1051（另一带损失）。")
r_s3 = focal_pair("return-21", 0, 1,
                  "采用蓝光660实位+217.5 原焦面return-21 f2100 轴上0.9698", n3, "adopted-blue-focal")

n4 = ("备选可交波段证据：return-68 f6801 近红外850 中镜实拨-207.5nm，中心45158=0.9817≥0.90；"
      "同片f6800蓝光同拨位中心12283=0.2670。两带可行区间不相交，本次仅能择一。")
r_s4 = focal_pair("return-68", 0, 1,
                  "备选近红外850实位-207.5 原焦面return-68 f6801 轴上0.9817", n4, "alt-nir-focal")

# ---------- 3. main Focal-model work order with full structured content ----------
work_order = {
    "order_id": "ISLAND-PUPIL-248-2-BENCH11",
    "issued_utc": STAMPS,
    "workbench": "LensletBench (local offline, http://127.0.0.1:20651)",
    "task_summary": "三块断开反射镜同架；普通Wavefront仅得三块各自局部斜率(各15站、分量内活塞独立置零)，"
                   "中镜相对两侧的绝对光程由两波段原焦面+探针在Focal model核实；中镜为唯一可动件，机台本次只定一个实位置。",
    "inputs": {
        "work_card": "/workspace/data/island-pupil-inputs/work-card.json",
        "readme": "/workspace/data/island-pupil-inputs/README-use.txt",
        "intake_zip": "bench-11.zip",
        "capture_ids": caps,
    },
    "path_fit_nm": {
        "gauge": "left island OPD = 0 (work-card path gauge)",
        "left_original": 0.0,
        "centre_original_plus_dial0": 1080.0,
        "right_original": 2595.0,
        "adjacent_increment_left_to_centre_a": 1080.0,
        "adjacent_increment_centre_to_right_b": 1515.0,
        "card_range_each_adjacent": [650.0, 1950.0],
        "forward_model": "128x128 centred fft2/fftshift coherent sum over the three declared "
                         "8(x)x16(y) half-open islands; phase=2*pi*p/lambda; ADU=round(46000/384^2*|FFT|^2)",
        "fit_result": "joint fit of all 4 bench-11 frames (660/850 x dial 0/+137): every one of "
                      "65536 pixels per frame matches the integer observation with max abs error 0 ADU "
                      "(nearest-half-up and banker rounding both exact); raw unrounded RMSE ~0.25 ADU.",
        "compatible_solutions": "coarse 5nm global grid over a,b in [650,1950] has one sharp basin at "
                                "(1080,1515) RMSE 0.29 vs >=117.9 at all grid neighbours; exhaustive 1nm "
                                "enumeration recorded in joint_solutions.json. Single-frame aliases exist "
                                "(660-only c=1740 is exactly +1 lambda wrap; 850-only equal-baseline overlap "
                                "alias c=1515 with right fixed) and are rejected by the joint two-band + "
                                "known +137 probe evidence; the sign-reversed probe model fails with "
                                "max error 33829 ADU.",
        "probe_witness": {"recorded_added_nm": 137.0, "applied_to": "centre only",
                          "blue_phase_rotation_deg": 74.727, "nir_phase_rotation_deg": 58.024,
                          "verified_with_new_frame_readings": True, "direction_confirmed": "+"},
        "independent_return_focal_check": {
            "return-21/34/57_dial_+217.5": "both focal frames (660,850) pixel-exact max err 0",
            "return-68/73_dial_-207.5": "both focal frames (660,850) pixel-exact max err 0",
        },
    },
    "band_usable_ranges": {
        "blue_660_nm": {
            "threshold_onaxis": 0.90,
            "trustworthy_delta_interval_nm": [157.1343, 277.8657],
            "band_peak_delta_nm": 217.5,
            "peak_normalized_onaxis": 0.969761,
            "observed_center_adu_at_+217.5": 44609,
            "ideal_peak_adu": 46000,
        },
        "near_infrared_850_nm": {
            "threshold_onaxis": 0.90,
            "trustworthy_delta_interval_nm": [-291.4312, -123.5688],
            "band_peak_delta_nm": -207.5,
            "peak_normalized_onaxis": 0.981686,
            "observed_center_adu_at_-207.5": 45158,
            "ideal_peak_adu": 46000,
        },
        "stroke_limits_nm": [-300.0, 300.0],
        "simultaneous_achievable_at_0.90": False,
        "reason": "the two feasible intervals are disjoint (gap -123.57 .. +157.13); no single real "
                  "centre position in the machine stroke clears 0.90 in both bands.",
    },
    "decision": {
        "machine_sets_one_real_position": True,
        "adopted_band": "blue_660",
        "adopted_delta_nm": 217.5,
        "adopted_centre_total_opd_nm": 1297.5,
        "in_stroke": True,
        "adopted_onaxis_ratio": 0.96976,
        "adopted_original_focal_photo": {
            "zip": "return-21.zip", "capture_id": caps["return-21"],
            "frame_index": 0, "frame_id": 2100, "wavelength_nm": 660,
            "recorded_centre_dial_nm": 217.5, "center_pixel_xy": [64, 64],
            "center_adu": 44609, "ratio_to_46000": 0.9697609,
        },
        "why_blue": "660nm is the bench native sensor wavelength and the card's first band; the blue "
                    "window contains the recorded real readback +217.5 with ~0.07 margin above 0.90; "
                    "the matching return-21 relay pair is the only blue-position witness with a fully "
                    "clean mask-free 100% stop overlap and four co-located marks.",
        "other_band_loss": {
            "band": "near_infrared_850",
            "delta_at_adopted_position": 217.5,
            "nir_onaxis_at_blue_position": 0.105063,
            "nir_center_adu_observed": 4833,
            "nir_best_onaxis": 0.981686,
            "nir_best_delta_nm": -207.5,
            "nir_best_original_focal": {"zip": "return-68.zip", "frame_id": 6801, "center_adu": 45158},
            "loss_statement": "At the single adopted blue position the NIR band is not deliverable "
                               "(10.5% of ideal on-axis vs 98.2% achievable at -207.5); the NIR order "
                               "is preserved as the alternate decision and its clean relay witness "
                               "(return-68, f=1.000).",
        },
    },
    "relay_throughput_signoff": relay,
    "evidence_issues": [
        {"kind": "empirical_contradiction", "return": "return-34",
         "frames": [3402, 3403],
         "finding": "all four marks present and co-located at [15,23],[101,23],[15,82],[101,82]; "
                    "pupil three islands are transversely shifted +8 px in x to [32,40],[56,64],[80,88] "
                    "vs nominal; the actual stop open rectangle is x[23,82),y[41,63); the shifted third "
                    "island x[80,88],y[44,60] has only x=80,81 (32 px) on open stop and x=82..87 "
                    "(96 px at y44..59) on dark VALID stop pixels = closed portion; "
                    "pupil-in-stop fraction 288/384=0.750 < 0.95. Location: columns x=82..87, rows y=44..59.",
         "note": "its two focal frames are nevertheless pixel-perfect at +217.5 with blue on-axis 0.9698, "
                 "demonstrating the focal witness samples before the stop and cannot certify throughput."},
        {"kind": "empirical_contradiction", "return": "return-73",
         "frames": [7302, 7303],
         "finding": "same +8 px transverse pupil shift as return-34 at the NIR -207.5 position; "
                    "fraction 288/384=0.750; closed location x=82..87,y=44..59; fails 0.95."},
        {"kind": "missing_necessary_cover_mask_ambiguous", "return": "return-57",
         "frames": [5702, 5703],
         "finding": "stop reference frame 5703 own science_support has 440 zero (masked) pixels forming "
                    "block x[72,92),y[41,63); the open stop body ends at x=72; the nominal right pupil "
                    "island x[72,80),y[44,60] (128 source px) lies entirely on masked stop locations. "
                    "Per card these retain physically possible open/closed states: compatible fraction "
                    "interval [256/384=0.6667, 384/384=1.0000]; because the lower bound clears neither "
                    "0.95 (and only the all-open extreme does), automatic qualification is withheld and "
                    "the obstruction is retained on this evidence."},
        {"kind": "intake_has_no_relay_pair", "return": "bench-11",
         "finding": "bench-11 science_rows contain only the four focal frames (1100-1103); the unique "
                    "conjugate-pupil/stop pairs live in the independent returns, so the throughput "
                    "sign-off uses return-21 for the adopted blue position."},
        {"kind": "usable_clean_witnesses",
         "finding": "return-21 (blue +217.5) and return-68 (NIR -207.5): marks co-located, masks complete, "
                    "threshold >4000 bodies measured under own masks, all 384 assessment pupil pixels on "
                    "the open stop -> fraction 1.000 >= 0.95, AUTO_PASS."},
    ],
    "commitment": ("本次机台只定中镜一个真实位置：蓝光660 采用中镜拨量 +217.5 nm（中镜总光程 "
                   "1297.5 nm，行程[-300,300]内），交件波段为蓝光；采用原焦面为 return-21 帧2100 "
                   "（44609 ADU，轴上比0.9698），中继通光按 return-21 帧2102/2103 核签 "
                   "f=1.000、四参照标共格、原罩完整。近红外在该实位仅0.1051，损失已报；"
                   "NIR 可交方案 -207.5 nm（return-68 帧6801=45158，relay f=1.000）留作下批。"
                   "本单与全部原照/读数/光程解释随 Save finding 留存；重开此单或其 evidence.zip 即可"
                   "换观测（如 return-68/新回片）、换件并按同一模型复算。"),
    "next_batch_entry": "LensletBench Open observation -> import new/return ZIP -> reopen this saved "
                        "finding or restore evidence.zip -> Focal model with component_offsets_nm "
                        "for the new fitted paths and chosen wavelength -> Save finding.",
}

main_options = {
    "wavelength_nm": 660,
    "focal_grid_size": 128,
    "component_coherence": "coherent",
    "component_offsets_nm": [0.0, 1297.5, 2595.0],
    "work_order": work_order,
}
# size guard mirroring the server limit
compact = json.dumps(main_options, ensure_ascii=False, separators=(",", ":"))
print("main options compact chars:", len(compact), "top keys:", len(main_options))
assert len(compact) <= 48000 and len(main_options) <= 65

r_main, resp_main = measure("model-focal", caps["bench-11"], main_options)
ms = resp_main.get("result", {}).get("summary", {})
print(f"[main-model-focal] run {r_main}")
print("   primary metric:", ms.get("primary_metric"))
print("   method context:", {k: ms.get(k) for k in ("method", "observed_components", "on_axis_ratio",
                                                  "lenslet_wavelength_nm")})

main_label = "岛镜调镜单248-2 采用蓝光660 中镜实拨+217.5nm 通光核签return-21 f=1.0"
main_notes = ("采用蓝光660：拟合左=0/中=1080/右=2595nm(相邻1080、1515)，四帧全像素零误差，+137探针方向经新片核实。"
              "两带0.90可用区间不相交：蓝[+157.1,+277.9]峰+217.5(S=.9698)，近红外[-291.4,-123.6]峰-207.5(S=.9817)。"
              "机台本次只定一位：中镜+217.5nm(总1297.5)，原焦面return-21 f2100=44609(.9698)；近红外同位仅.1051(4833)损失已报。"
              "中继return-21 f2102/2103四标共格罩全，光瞳落口384/384=1.000核签；return-34/73横移f=.75实证不合(x82-87,y44-59)；"
              "return-57光阑罩缺440px盖右岛，相容f[.667,1]存证。承诺按+217.5交蓝光；下批可重开本单换return-68或新件复算。")
print("main notes chars:", len(main_notes))
assert len(main_label) <= 95 and len(main_notes) <= 400
save_run(r_main, main_label, main_notes)
findings.append({"tag": "main-work-order", "run_id": r_main, "label": main_label,
                 "capture": "bench-11", "frames": [None],
                 "model_onaxis_ratio": ms.get("on_axis_ratio")})
print(f"SAVED MAIN '{main_label}' id={r_main}")

# ---------- 4. export evidence zips ----------
exports = {}
for f in findings:
    rid = f["run_id"]
    dest = EVID / f"{f['tag']}-{rid}.evidence.zip"
    nbytes = download(f"/api/results/{rid}/evidence.zip", dest)
    exports[f["tag"]] = {"run_id": rid, "evidence_zip": str(dest), "bytes": nbytes}
    print("exported", dest.name, nbytes, "bytes")

# catalog snapshot
status, body = http("GET", "/api/library")
catalog = json.loads(body)
(TASK_OUT / "library_catalog.json").write_text(
    json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")

# standalone work-order JSON
standalone = {"work_order": work_order, "app_findings": findings, "exports": exports,
             "server": BASE, "library_db": "/workspace/data/lensletbench.sqlite"}
(TASK_OUT / "work-order.json").write_text(
    json.dumps(standalone, ensure_ascii=False, indent=2), encoding="utf-8")
(OUT / "work-order.json").write_text(
    json.dumps(standalone, ensure_ascii=False, indent=2), encoding="utf-8")
print("\nSaved findings in library:")
for s in catalog["saved"]:
    print(" -", s["id"], "|", s["label"], "| op=", s["operation"], "| cap=", s["capture_id"])
print("\nDONE")
