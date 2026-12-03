"use strict";

const $ = (name) => document.getElementById(name);
const stage = {
  category: "Detector",
  capture: null,
  result: null,
  view: "original",
  mask: false,
  data: { captures: [], saved: [], samples: [], operations: [], diagnostics: [] },
  archive: null
};

const controls = {
  spots: [
    ["method", "Spot centre", "select", [["centroid", "Weighted centroid"], ["core-centroid", "Core centroid"], ["quadratic-peak", "Local peak"]]],
    ["minimum_flux", "Minimum signal (ADU)", "number", 4, 0, 1e9, 1]
  ],
  slopes: [["reference_kind", "Reference origin", "select", [["auto", "Measured if available"], ["measured", "Measured reference"], ["nominal", "Nominal lenslet centre"]]]],
  wavefront: [["integration_weights", "Slope weighting", "select", [["uniform", "Uniform"], ["inverse-uncertainty", "Measured uncertainty"], ["robust", "Robust residuals"]]]],
  modes: [["radial_order", "Radial order", "number", 3, 1, 8, 1]],
  "repeat-slopes": [
    ["repeat_frame", "Repeat frame", "number", 1, 0, 29999, 1],
    ["relative_rotation_deg", "Relative orientation (°)", "number", 0, -360, 360, .1]
  ],
  "pupil-sampling": [["sampling_requirement", "Spacing requirement", "number", .6, .001, 1000, .01]],
  timing: [
    ["timing_first", "First stream", "select", [["camera", "Detector"], ["slopes", "Slopes"], ["commands", "Commands"]]],
    ["timing_second", "Second stream", "select", [["slopes", "Slopes"], ["commands", "Commands"], ["camera", "Detector"]]],
    ["frame_shift", "Declared frame offset", "number", 0, -500, 500, 1]
  ],
  probe: [["actuator", "Mirror actuator ID", "number", 0, 0, 4095, 1]],
  correction: [
    ["gain", "Correction gain", "number", 1, 0, 2, .05],
    ["damping", "Model damping", "number", .001, 0, 100, .001]
  ],
  authority: [["mode_index", "Mirror mode index", "number", 0, 0, 320, 1]],
  replay: [
    ["actuator", "Mirror actuator ID", "number", 0, 0, 4095, 1],
    ["command_start", "First command index", "number", 0, 0, 29999, 1],
    ["command_count", "Number of frames", "number", 12, 1, 30000, 1]
  ],
  focal: [
    ["science_frame", "First focal frame", "number", 0, 0, 95, 1],
    ["comparison_science_frame", "Second focal frame", "number", 1, 0, 95, 1]
  ],
  "model-focal": [["component_coherence", "Pupil coherence", "select", [["incoherent", "Independent islands"], ["coherent", "Specified coherent path"]]]]
};

const gradientOps = new Set(["slopes", "wavefront", "modes", "repeat-slopes", "pupil-sampling", "correction", "authority", "model-focal"]);
let requestSequence = 0;

function format(value) {
  if (value === null || value === undefined) return "Unavailable";
  if (value === true) return "Yes";
  if (value === false) return "No";
  if (typeof value === "number") {
    if (value !== 0 && (Math.abs(value) < 0.001 || Math.abs(value) >= 1e7)) return value.toExponential(3);
    return new Intl.NumberFormat("en", {maximumFractionDigits: 4}).format(value);
  }
  if (Array.isArray(value)) return value.map(format).join(", ");
  return String(value);
}

function humanize(key) {
  const display = key.replaceAll("_", " ").replaceAll("-", " ");
  return display.charAt(0).toUpperCase() + display.slice(1);
}

function status(message, error = false) {
  $("status").textContent = message;
  $("status").classList.toggle("error", error);
}

function actionStatus(message, error = false) {
  $("finding-state").textContent = message;
  $("finding-state").classList.toggle("error", error);
}

async function api(url, settings) {
  const response = await fetch(url, settings);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || "The local request could not be completed.");
  return data;
}

function post(url, data) {
  return api(url, {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(data)
  });
}

function fileRequest(url, file) {
  const packet = new FormData();
  packet.append("file", file);
  return api(url, {method: "POST", body: packet});
}

function chooseOption(label, value) {
  const option = document.createElement("option");
  option.value = value;
  option.textContent = label;
  return option;
}

function listRows(container, items, kind) {
  const list = $(container);
  list.textContent = "";
  if (!items.length) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = kind === "capture" ? "Open a sample or import original data." : "Saved measurements appear here.";
    list.append(empty);
    return;
  }
  for (const row of items) {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset[kind + "Id"] = row.id;
    button.textContent = kind === "capture" ? row.title : row.label;
    const detail = document.createElement("span");
    const current = kind === "capture" ? stage.capture : stage.result;
    button.setAttribute("aria-current", String(current?.id === row.id));
    if (kind === "capture") {
      detail.textContent = row.provenance === "Procedural teaching observation" ? "Procedural" : "Instrument data";
      detail.textContent += " · " + row.camera_frames + " frames";
      button.addEventListener("click", () => openCapture(row));
    } else {
      const tool = stage.data.operations.find((item) => item.id === row.operation);
      detail.textContent = tool?.short || humanize(row.operation);
      button.addEventListener("click", () => openFinding(row.id));
    }
    button.append(detail);
    list.append(button);
  }
}

function showLibrary() {
  listRows("capture-list", stage.data.captures, "capture");
  listRows("saved-list", stage.data.saved, "finding");
}

async function reloadLibrary() {
  const sample = $("sample");
  const selection = sample.value || "split-pupil";
  stage.data = await api("/api/library");
  sample.replaceChildren();
  for (const row of stage.data.samples) {
    const source = row.kind.startsWith("Instrument") ? "Instrument · " : "Teaching · ";
    sample.append(chooseOption(source + row.title, row.id));
  }
  if ([...sample.options].some((entry) => entry.value === selection)) sample.value = selection;
  showLibrary();
  showOperations($("operation").value);
}

function operation() {
  return stage.data.operations.find((row) => row.id === $("operation").value);
}

function showOperations(preferred) {
  const menu = $("operation");
  const previous = preferred || menu.value;
  menu.replaceChildren();
  for (const row of stage.data.operations.filter((item) => item.category === stage.category)) {
    menu.append(chooseOption(row.name, row.id));
  }
  if ([...menu.options].some((entry) => entry.value === previous)) menu.value = previous;
  showControls();
}

function category(name, chosen) {
  stage.category = name;
  for (const button of $("categories").querySelectorAll("button")) {
    button.setAttribute("aria-selected", String(button.dataset.category === name));
  }
  showOperations(chosen);
}

function fieldFromSpec(spec) {
  const [id, text, type, value, min, max, step] = spec;
  const label = document.createElement("label");
  label.textContent = text;
  let field;
  if (type === "select") {
    field = document.createElement("select");
    for (const [key, title] of value) field.append(chooseOption(title, key));
  } else {
    field = document.createElement("input");
    field.type = "number";
    field.min = min;
    field.max = max;
    field.step = step;
    field.value = value;
  }
  field.name = id;
  field.dataset.parameter = id;
  field.setAttribute("aria-label", text);
  label.append(field);
  return label;
}

function showControls() {
  const tool = operation();
  const box = $("operation-controls");
  box.replaceChildren();
  if (!tool) return;
  const specs = [...(controls[tool.id] || [])];
  if (tool.id === "detector-diagnostics") {
    specs.push(["diagnostic", "Quality process", "select", stage.data.diagnostics.map((row) => [row.id, row.title])]);
  }
  for (const field of specs) box.append(fieldFromSpec(field));
  const source = $("gradient-source");
  $("source-control").hidden = !gradientOps.has(tool.id);
  const available = stage.capture?.available || [];
  source.querySelector('[value="telemetry"]').disabled = !available.includes("recorded_slopes");
  source.value = stage.capture?.provenance.startsWith("Instrument") &&
    (tool.id === "correction" || tool.id === "authority") && available.includes("recorded_slopes") ? "telemetry" : "camera";
  $("alternate-control").hidden = !tool.second;
  const menu = $("alternate");
  const existing = menu.value;
  menu.replaceChildren(chooseOption("Another frame in this observation", ""));
  for (const row of stage.data.captures.filter((item) => item.id !== stage.capture?.id)) {
    menu.append(chooseOption(row.title, row.id));
  }
  if ([...menu.options].some((row) => row.value === existing)) menu.value = existing;
  $("measure").disabled = !stage.capture || tool.needs.some((need) => !available.includes(need));
  if (stage.capture && $("measure").disabled) {
    status("This operation needs another original observation with " + tool.needs.map(humanize).join(" and ") + ".");
  }
}

function openCapture(capture, keepFinding = false) {
  requestSequence += 1;
  stage.capture = capture;
  stage.mask = false;
  stage.view = "original";
  $("toggle-mask").disabled = false;
  $("view-original").disabled = false;
  $("frame-index").max = capture.camera_frames - 1;
  $("frame-index").value = 0;
  $("options").value = "{}";
  $("source-note").hidden = !capture.source_note;
  $("source-note").textContent = capture.source_note || "";
  $("source-export").hidden = false;
  $("source-export").href = "/api/captures/" + capture.id + "/original";
  if (!keepFinding) {
    stage.result = null;
    clearFinding();
  }
  showLibrary();
  showControls();
  renderView();
  status("Observation opened.");
}

function clearFinding() {
  $("finding-content").hidden = true;
  $("finding-empty").hidden = false;
  $("view-result").disabled = true;
  $("finding-name").value = "";
  actionStatus("");
}

function actualLayer() {
  return stage.result?.result.layers.find((row) => row.id === $("layer").value);
}

function nativeFrame() {
  const input = $("frame-index");
  const reading = Number(input.value || 0);
  const number = Math.max(0, Math.min(Number(input.max || 0), Math.round(reading)));
  return number;
}

function renderView() {
  const data = stage.capture;
  const image = $("optical-image");
  const result = stage.view === "result" && stage.result ? actualLayer() : null;
  $("view-original").setAttribute("aria-pressed", String(!result));
  $("view-result").setAttribute("aria-pressed", String(!!result));
  $("toggle-mask").setAttribute("aria-pressed", String(stage.mask && !result));
  $("layer-control").hidden = !result;
  $("toggle-mask").disabled = !data || !!result;
  $("aperture-export").hidden = true;
  if (!data) {
    image.src = "/preview.png";
    return;
  }
  $("source-kind").textContent = data.provenance;
  $("capture-name").textContent = data.title;
  if (result) {
    image.src = "/api/results/" + stage.result.id + "/image/" + result.id;
    image.alt = result.title;
    $("legend-low").textContent = format(result.display_min);
    $("legend-high").textContent = format(result.display_max) + " " + result.unit;
    $("readout").textContent = result.title + " · " + result.pixels_supported + " supported cells";
    $("spectrum").style.opacity = "1";
  } else {
    const suffix = "?frame=" + nativeFrame() + (stage.mask ? "&mask=1" : "");
    image.src = "/api/captures/" + data.id + "/preview.png" + suffix;
    image.alt = stage.mask ? "Original detector coverage" : "Original detector observation";
    $("legend-low").textContent = "";
    $("legend-high").textContent = "";
    $("readout").textContent = "Detector frame " + nativeFrame() + " · " + data.width + " × " + data.height + " px";
    $("spectrum").style.opacity = ".4";
  }
}

function fitImage() {
  const image = $("optical-image");
  const host = $("figure");
  const canvas = $("annotation");
  if (!(image.naturalWidth && image.naturalHeight)) return;
  const ratio = Math.min((host.clientWidth - 26) / image.naturalWidth, (host.clientHeight - 26) / image.naturalHeight);
  image.style.width = Math.floor(image.naturalWidth * ratio) + "px";
  image.style.height = Math.floor(image.naturalHeight * ratio) + "px";
  image.style.setProperty("--ratio", String(image.naturalWidth / image.naturalHeight));
  canvas.width = image.clientWidth;
  canvas.height = image.clientHeight;
  canvas.style.left = image.offsetLeft + image.clientLeft + "px";
  canvas.style.top = image.offsetTop + image.clientTop + "px";
  const active = actualLayer();
  if (stage.view !== "result" || active?.id !== "detector") return;
  const rows = stage.result?.result.summary.spot_rows || [];
  const draw = canvas.getContext("2d");
  draw.strokeStyle = "#86ffdc";
  draw.lineWidth = .75;
  for (const row of rows) {
    if (row.native_x === null || row.native_y === null) continue;
    const x = (row.native_x + .5) * canvas.width / active.width;
    const y = (row.native_y + .5) * canvas.height / active.height;
    draw.beginPath();
    draw.moveTo(x - 3, y);
    draw.lineTo(x + 3, y);
    draw.moveTo(x, y - 3);
    draw.lineTo(x, y + 3);
    draw.stroke();
  }
}

function summaryDetails(summary) {
  const criteria = new Set(["title", "category", "acquisition_provenance", "image_coordinates", "observation_titles",
    "primary_metric", "component_table", "spot_rows", "target", "streams"]);
  const pairs = Object.entries(summary).filter(([key, value]) =>
    !criteria.has(key) && (value === null || ["string", "number", "boolean"].includes(typeof value))
  );
  $("finding-details").replaceChildren();
  for (const [key, value] of pairs.slice(0, 7)) {
    const row = document.createElement("div");
    const title = document.createElement("dt");
    title.textContent = humanize(key);
    const reading = document.createElement("dd");
    reading.textContent = format(value);
    row.append(title, reading);
    $("finding-details").append(row);
  }
  const table = Object.entries(summary).find(([, rows]) => Array.isArray(rows) && rows.length > 0 &&
    rows.every((row) => row && typeof row === "object" && !Array.isArray(row)));
  $("table-panel").hidden = !table;
  $("finding-table").replaceChildren();
  if (!table) return;
  const [name, rows] = table;
  $("table-name").textContent = humanize(name) + " · " + rows.length + " rows";
  const keys = Object.keys(rows[0]).slice(0, 8);
  const bar = document.createElement("thead");
  const th = document.createElement("tr");
  for (const key of keys) {
    const header = document.createElement("th");
    header.scope = "col";
    header.textContent = humanize(key);
    th.append(header);
  }
  bar.append(th);
  $("finding-table").append(bar);
  const data = document.createElement("tbody");
  for (const row of rows.slice(0, 15)) {
    const line = document.createElement("tr");
    for (const key of keys) {
      const el = document.createElement("td");
      el.textContent = format(row[key]);
      line.append(el);
    }
    data.append(line);
  }
  $("finding-table").append(data);
}

function showFinding(stored) {
  stage.result = stored;
  const result = stored.result;
  const source = stage.data.captures.find((row) => row.id === stored.capture_id);
  if (source && source.id !== stage.capture?.id) openCapture(source, true);
  stage.view = "result";
  stage.mask = false;
  const menu = $("layer");
  menu.replaceChildren();
  for (const layer of result.layers) menu.append(chooseOption(layer.title, layer.id));
  const marker = result.summary.primary_metric || {};
  $("primary-value").textContent = format(marker.value);
  $("primary-label").textContent = marker.label || result.summary.title;
  $("primary-unit").textContent = marker.unit || "";
  $("finding-empty").hidden = true;
  $("finding-content").hidden = false;
  $("view-result").disabled = false;
  $("finding-name").value = stored.label || result.summary.title;
  $("save-finding").disabled = stored.status === "saved";
  $("finding-name").readOnly = stored.status === "saved";
  const base = "/api/results/" + stored.id;
  $("report-export").href = base + "/report.csv";
  $("numeric-export").href = base + "/values.zip";
  $("evidence-export").href = base + "/evidence.zip";
  $("evidence-export").hidden = stored.status !== "saved";
  summaryDetails(result.summary);
  actionStatus(stored.status === "saved" ? "Saved with the original sources." : "Measurement ready to save.");
  showLibrary();
  renderView();
}

async function openFinding(id) {
  const pending = api("/api/results/" + id);
  stage.pendingFinding = pending;
  $("reproduce").disabled = true;
  status("Opening saved finding…");
  try {
    const found = await pending;
    if (stage.pendingFinding !== pending) return;
    const tool = stage.data.operations.find((row) => row.id === found.operation);
    if (tool) category(tool.category, tool.id);
    showFinding(found);
    status("Saved finding opened.");
  } catch (error) {
    if (stage.pendingFinding === pending) status(error.message, true);
  } finally {
    if (stage.pendingFinding === pending) {
      stage.pendingFinding = null;
      $("reproduce").disabled = false;
    }
  }
}

function pendingOptions() {
  const settings = {};
  const tag = operation();
  if (tag.id !== "focal") settings.frame = nativeFrame();
  if (gradientOps.has(tag.id)) {
    settings.gradient_source = $("gradient-source").value;
    if (settings.gradient_source === "telemetry") settings.slope_frame = nativeFrame();
  }
  for (const field of $("operation-controls").querySelectorAll("[data-parameter]")) {
    settings[field.dataset.parameter] = field.type === "number" ? Number(field.value) : field.value;
  }
  const advanced = JSON.parse($("options").value || "{}");
  if (!advanced || Array.isArray(advanced) || typeof advanced !== "object") throw new Error("Paste a JSON object in Advanced parameters.");
  return Object.assign(settings, advanced);
}

async function runMeasurement() {
  if (!stage.capture || !operation()) return;
  const token = ++requestSequence;
  const button = $("measure");
  button.disabled = true;
  try {
    const tool = operation();
    status("Measuring the retained detector values…");
    const payload = {capture_id: stage.capture.id, operation: tool.id, options: pendingOptions()};
    if (tool.second && $("alternate").value) payload.repeat_capture_id = $("alternate").value;
    const report = await post("/api/measure", payload);
    if (token !== requestSequence) return;
    showFinding(report);
    status(report.result.summary.title + " complete.");
  } catch (error) {
    if (token === requestSequence) status(error.message, true);
  } finally {
    if (token === requestSequence) {
      const available = stage.capture?.available || [];
      button.disabled = !stage.capture || operation()?.needs.some((need) => !available.includes(need));
    }
  }
}

async function pixelReading(event) {
  if (!stage.capture) return;
  const image = $("optical-image");
  const rect = image.getBoundingClientRect();
  const layer = stage.view === "result" ? actualLayer() : null;
  const width = layer ? layer.width : stage.capture.width;
  const height = layer ? layer.height : stage.capture.height;
  const column = Math.min(width - 1, Math.max(0, Math.floor((event.clientX - rect.left) / rect.width * width)));
  const row = Math.min(height - 1, Math.max(0, Math.floor((event.clientY - rect.top) / rect.height * height)));
  const query = "?column=" + column + "&row=" + row;
  try {
    if (layer) {
      const point = await api("/api/results/" + stage.result.id + "/point/" + layer.id + query);
      const reading = point.value === null ? point.reasons.join(", ") : format(point.value) + " " + point.unit;
      $("readout").textContent = "(" + column + ", " + row + ") · " + reading;
      $("aperture-export").hidden = true;
      return;
    }
    const root = "/api/captures/" + stage.capture.id;
    const frame = nativeFrame();
    const point = await api(root + "/point" + query + "&frame=" + frame);
    const observed = point.camera_support ? format(point.adu) + " ADU" : "Outside native support";
    const site = point.lenslet === null ? "" : " · Lenslet " + point.lenslet;
    $("readout").textContent = "(" + column + ", " + row + ") · " + observed + site;
    $("aperture-export").hidden = point.lenslet === null;
    if (point.lenslet !== null) $("aperture-export").href = root + "/lenslet/" + point.lenslet + "?frame=" + frame;
  } catch (error) {
    status(error.message, true);
  }
}

$("categories").addEventListener("click", (event) => {
  const target = event.target.closest("button[data-category]");
  if (target) category(target.dataset.category);
});
$("operation").addEventListener("change", () => {
  $("options").value = "{}";
  showControls();
});
$("view-original").addEventListener("click", () => {
  stage.view = "original";
  renderView();
});
$("view-result").addEventListener("click", () => {
  stage.view = "result";
  renderView();
});
$("layer").addEventListener("change", renderView);
$("toggle-mask").addEventListener("click", () => {
  stage.mask = !stage.mask;
  stage.view = "original";
  renderView();
});
$("frame-index").addEventListener("change", () => {
  $("frame-index").value = nativeFrame();
  stage.view = "original";
  renderView();
});
$("optical-image").addEventListener("load", fitImage);
new ResizeObserver(fitImage).observe($("figure"));
$("optical-image").addEventListener("click", pixelReading);
$("measure").addEventListener("click", runMeasurement);
$("load-sample").addEventListener("click", async () => {
  const button = $("load-sample");
  button.disabled = true;
  try {
    status("Opening the original observation…");
    const packet = await post("/api/samples", {id: $("sample").value});
    await reloadLibrary();
    openCapture(packet.capture);
  } catch (error) {
    status(error.message, true);
  } finally {
    button.disabled = false;
  }
});
$("upload-file").addEventListener("change", () => {
  $("import-capture").disabled = !$("upload-file").files.length;
});
$("upload-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = $("upload-file").files[0];
  if (!file) return;
  $("import-capture").disabled = true;
  try {
    const added = await fileRequest("/api/captures", file);
    await reloadLibrary();
    openCapture(added.capture);
    $("upload-file").value = "";
  } catch (error) {
    status(error.message, true);
  } finally {
    $("import-capture").disabled = !$("upload-file").files.length;
  }
});
$("save-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!stage.result) return;
  $("save-finding").disabled = true;
  try {
    const prior = stage.result;
    const label = $("finding-name").value;
    const saved = await post("/api/results/" + prior.id + "/save", {label});
    if (saved.library) {
      stage.data.saved = saved.library.saved;
      stage.data.captures = saved.library.captures;
    }
    showFinding(saved);
  } catch (error) {
    actionStatus(error.message, true);
    $("save-finding").disabled = false;
  }
});
$("reproduce").addEventListener("click", async () => {
  if (!stage.result || stage.pendingFinding) return;
  const prior = stage.result;
  try {
    actionStatus("Recomputing from original captures…");
    const result = await post("/api/results/" + prior.id + "/reproduce", {});
    if (stage.result === prior) {
      actionStatus(result.ok ? "Reproduced values and support from the originals." : "Reproduction differs from the stored finding.", !result.ok);
    }
  } catch (error) {
    if (stage.result === prior) actionStatus(error.message, true);
  }
});
$("open-exchange").addEventListener("click", () => $("exchange-dialog").showModal());
$("exchange-file").addEventListener("change", () => {
  stage.archive = null;
  $("exchange-result").textContent = "";
  $("restore-archive").disabled = true;
});
$("inspect-archive").addEventListener("click", async () => {
  const file = $("exchange-file").files[0];
  if (!file) {
    $("exchange-result").textContent = "Choose an evidence ZIP.";
    return;
  }
  try {
    const result = await fileRequest("/api/exchange/inspect", file);
    stage.archive = file;
    $("exchange-result").textContent = result.label + " · Verified original bytes and numerical replay.";
    $("restore-archive").disabled = !result.replay.ok;
  } catch (error) {
    $("exchange-result").textContent = error.message;
  }
});
$("restore-archive").addEventListener("click", async () => {
  if (!stage.archive) return;
  try {
    const retest = await fileRequest("/api/exchange/restore", stage.archive);
    await reloadLibrary();
    await openFinding(retest.result.id);
    $("exchange-result").textContent = retest.already_present ?
      "The verified evidence is already in this library." : "Restored verified finding and its originals.";
  } catch (error) {
    $("exchange-result").textContent = error.message;
  }
});

reloadLibrary().then(() => status("Open a sample acquisition to begin.")).catch((error) => status(error.message, true));
