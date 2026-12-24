// Vision: the Pi Camera (CSI) feeding the Alta's NPU, the USB stereo camera (its depth map, or a
// still of each eye, and the camera service's state), and the two detectors. The Hailo reads the
// stereo camera's left eye; its boxes are drawn on an empty frame of the size it analysed. The
// stereo picture is the depth map by default: a relative disparity map of the unrectified eyes,
// never metres.

import { actionButton, api } from "./api.js";
import { empty, h, int, liveAge, meter, notice, num, panel, readout, readouts, setIfChanged, status, svg, table } from "./dom.js";
import { npuLabel, npuModel } from "./labels.js";
import { ageTag, sectionNotice, viewShell } from "./view.js";

const FRAME_EVERY_MS = 2000;
const DARK_BELOW = 12; // mean luma of 255 under which a frame is called dark
const CLIPPED_AT = 250; // luma at or above this counts as clipped white
const CLIPPED_FRACTION = 0.98; // this share of sampled pixels: the picture has no detail left
const CLIPPED_TEXT = "Image is clipped white — lower exposure or reset picture controls";
const EYES = ["left", "right"];
const STEREO_FRESH_S = 2; // the backend serves no frame older than this
const STEREO_MISSING = "Stereo route not available on this backend.";

function percent(confidence) {
  if (typeof confidence !== "number") return "–";
  return `${Math.round(confidence <= 1 ? confidence * 100 : confidence)} %`;
}

function boxLayer(width, height, boxes) {
  const font = Math.max(12, Math.round(width / 48));
  const layer = svg("svg", { class: "boxes", viewBox: `0 0 ${width} ${height}`, "aria-hidden": "true" });
  for (const b of boxes) {
    layer.append(svg("rect", { x: b.x, y: b.y, width: b.w, height: b.h }));
    layer.append(svg("text", { x: b.x + 4, y: Math.max(font, b.y - 4), "font-size": font, text: `${b.label} ${b.confidence}` }));
  }
  return layer;
}

function hailoBoxes(entry) {
  return (entry.detections || [])
    .filter((d) => Array.isArray(d.bbox) && d.bbox.length === 4)
    .map((d) => ({ x: d.bbox[0], y: d.bbox[1], w: d.bbox[2] - d.bbox[0], h: d.bbox[3] - d.bbox[1], label: d.class || "object", confidence: percent(d.confidence) }));
}

function npuBoxes(entry, width, height) {
  return (entry.detections || [])
    .filter((d) => Array.isArray(d.box) && d.box.length === 4)
    .map((d) => ({ x: d.box[1] * width, y: d.box[0] * height, w: (d.box[3] - d.box[1]) * width, h: (d.box[2] - d.box[0]) * height, label: npuLabel(d), confidence: `${d.score} %` }));
}

function detectorCard(entry, title, where) {
  const level = entry.online ? "ok" : "fault";
  const items = [
    readout("State", status(level, entry.online ? "Online" : "Offline"), null, null, true),
    entry.id === "hailo"
      ? readout("Model", entry.model || "–", null, entry.hardware_available ? "Hailo-8 present" : "Hailo-8 not available")
      : readout("Runs on", entry.delegate ? (entry.delegate === "npu" ? "NPU" : "CPU") : "–", null, entry.infer_ms !== null && entry.infer_ms !== undefined ? `${entry.infer_ms} ms per frame` : null),
    entry.id === "hailo"
      ? readout("Frame", entry.frame ? `${entry.frame.width} × ${entry.frame.height}` : "–", null, entry.frame ? (entry.frame.source === "hardware" ? "from the Hailo" : entry.frame.source ? `source: ${entry.frame.source}` : null) : null)
      : readout("Newest set", entry.age_ms === null || entry.age_ms === undefined ? "none yet" : `${int(entry.age_ms)}`, entry.age_ms === null || entry.age_ms === undefined ? null : "ms old"),
    readout("Objects", String((entry.detections || []).length)),
  ];
  if (entry.id === "alta_npu") items.push(readout("Model", npuModel(entry)));
  if (entry.id === "alta_npu") items.push(readout("Datagrams", `${int(entry.accepted)} accepted`, null, entry.rejected ? `${int(entry.rejected)} rejected${entry.last_rejection ? `: ${entry.last_rejection}` : ""}` : null));
  const message = entry.error || entry.detections_error || entry.detail;
  const rows = entry.id === "hailo" ? entry.detections || [] : (entry.detections || []).map((d) => ({ class: npuLabel(d), confidence: d.score / 100, bbox: null }));
  return panel(
    title,
    where,
    null,
    readouts(...items),
    message ? notice(entry.online ? "info" : "warn", message) : null,
    entry.frame && entry.frame.age_s !== null && entry.frame.age_s !== undefined ? h("p", { class: "muted small" }, "Newest analysed frame is ", liveAge(entry.frame.age_s, " old"), ".") : null,
    rows.length ? table([{ label: "Object", cell: (r) => r.class || "object" }, { label: "Confidence", num: true, cell: (r) => percent(r.confidence) }], rows) : entry.online ? empty("Nothing detected", "The detector is running and sees no objects in its newest frame.") : null,
  );
}

// What the camera service says about the stereo camera, as readouts and notices.
function stereoStatus(section) {
  if (section.available === false && section.status === 404) {
    return [notice("info", h("strong", { text: STEREO_MISSING }), " The backend predates GET /api/v2/camera/stereo/status; the tab shows the Pi Camera only.")];
  }
  const problem = sectionNotice(section, "Stereo camera status");
  if (problem) return [problem];
  const c = section.data || {};
  const out = [];
  let state;
  if (c.state === "active") state = status("ok", "Streaming");
  else if (c.state === "failed") state = status("fault", "Failed");
  else if (c.state === "disabled") state = status("unknown", "Disabled");
  else if (c.state === "unavailable") state = status("warn", "Unknown");
  else state = status("warn", `State “${c.state}”`);
  if (c.state === "failed") out.push(notice("fault", h("strong", { text: "Camera not delivering: " }), c.error || "the camera service gives no reason."));
  else if (c.state === "disabled") out.push(notice("info", "The camera service has the stereo camera switched off in its configuration.", c.error ? ` ${c.error}` : ""));
  else if (c.state === "unavailable") out.push(notice("warn", "The backend cannot read the camera service, so the stereo camera's state is not known.", c.error ? ` ${c.error}` : ""));
  else if (c.state !== "active") out.push(notice("warn", `The camera service reports a state this panel does not know (“${c.state}”).`));
  else if (c.error) out.push(notice("warn", c.error));
  if (c.state === "active" && typeof c.last_frame_age_s === "number" && c.last_frame_age_s > STEREO_FRESH_S) {
    out.push(notice("warn", `The camera service's newest frame is ${num(c.last_frame_age_s, 1)} s old: the backend serves none older than ${STEREO_FRESH_S} s, so the pictures below are missing.`));
  }
  const size = c.width && c.height ? `${c.width} × ${c.height}` : null;
  out.unshift(
    readouts(
      readout("State", state, null, null, true),
      readout("Frames", c.frame_count === null || c.frame_count === undefined ? "–" : int(c.frame_count), null, "since the service started"),
      readout("Newest frame", typeof c.last_frame_age_s === "number" ? num(c.last_frame_age_s, 2) : "–", typeof c.last_frame_age_s === "number" ? "s old" : null),
      readout("Size", size || "–", null, c.eye_width ? `${c.eye_width} px per eye` : null),
    ),
  );
  return [h("div", { class: "actions" }, ageTag(section)), ...out];
}

export function visionView() {
  const shell = viewShell({ title: "Vision", lede: "The Pi Camera (CSI) feeds the Alta's NPU; the USB stereo camera feeds this Pi's Hailo-8 (left eye).", every: 1500 });
  let paused = false;
  let frameUrl = null;
  let frameTimer = null;
  let frameAbort = null;
  let latest = null;
  let frameState = { error: null, meta: null, at: null, unchanged: 0 };

  let stereoBusy = false;
  let stereoPaused = false;
  let stereoTimer = null;
  const eyeUrl = { left: null, right: null };
  const eyes = {};
  let stereoView = "depth"; // what the panel shows and asks for: "depth" or "eyes"
  let depthUrl = null;

  const camera = h("div");
  const frameBox = h("div", { class: "frame blank" });
  const frameCaption = h("p", { class: "frame-caption" });
  const detectors = h("div");
  const hailoFrame = h("div");

  const pause = actionButton("Pause", {
    iconName: "refresh",
    onclick: () => {
      paused = !paused;
      pause.lastChild.textContent = paused ? "Resume" : "Pause";
      if (!paused) loadFrame();
    },
  });
  const now = actionButton("Refresh now", { iconName: "refresh", onclick: () => loadFrame() });

  const stereoStatusBox = h("div");
  const stereoNote = h("p", { class: "frame-caption" });
  const stereoPause = actionButton("Pause", {
    iconName: "refresh",
    onclick: () => {
      stereoPaused = !stereoPaused;
      stereoPause.lastChild.textContent = stereoPaused ? "Resume" : "Pause";
      if (!stereoPaused) loadStereo();
    },
  });
  const stereoNow = actionButton("Refresh now", { iconName: "refresh", onclick: () => loadStereo() });
  const stereoPair = h("div", { class: "stereo-pair" });
  for (const eye of EYES) {
    const frame = h("div", { class: "frame blank" });
    const caption = h("p", { class: "frame-caption" });
    const reading = h("div");
    eyes[eye] = { frame, caption, reading };
    stereoPair.append(h("figure", { class: "stereo-eye", "data-eye": eye }, h("h4", { text: eye === "left" ? "Left eye" : "Right eye" }), frame, reading, caption));
  }
  stereoPair.hidden = true; // the depth map is the default picture

  const depthFrame = h("div", { class: "frame blank" });
  const depthReading = h("div");
  const depthCaption = h("p", { class: "frame-caption" });
  const depthKey = h(
    "div",
    { class: "depth-key", "aria-hidden": "true" },
    h("span", { text: "far" }),
    h("span", { class: "depth-ramp" }),
    h("span", { text: "near" }),
    h("span", { class: "depth-nomatch", text: "no match" }),
  );
  const depthFigure = h("figure", { class: "stereo-eye stereo-depth", "data-view": "depth" }, h("h4", { text: "Depth" }), depthFrame, depthKey, depthReading, depthCaption);
  const stereoToggle = actionButton("Show the two eyes", { iconName: "refresh", onclick: () => setStereoView(stereoView === "depth" ? "eyes" : "depth") });

  // ---- the picture controls: PiCam2 tone/exposure, and the USB pair's own brightness.
  // Edits stay local until Apply; the poll never overwrites a slider the operator moved.

  const picture = {
    available: false,
    busy: false,
    error: null,
    message: null,
    group: "csi",
    details: [],
    values: { brightness: 0, exposure_ev: 0, stereo_brightness: 0 },
    saved: { brightness: 0, exposure_ev: 0, stereo_brightness: 0 },
  };
  let csiActive = false;
  let stereoActive = false;

  const formatPicture = (key, value) => (key === "exposure_ev" ? `${value > 0 ? "+" : ""}${value.toFixed(1)} EV` : value.toFixed(2));

  function pictureSlider(key, label, min, max, step) {
    const input = h("input", { id: `vision-${key}`, type: "range", min: String(min), max: String(max), step: String(step), value: "0" });
    const output = h("output", { for: `vision-${key}`, text: formatPicture(key, 0) });
    input.addEventListener("input", () => {
      picture.values[key] = Number(input.value);
      output.textContent = formatPicture(key, picture.values[key]);
      renderPictureNotice();
    });
    const el = h("div", { class: "field" }, h("label", { for: `vision-${key}` }, label, " ", output), input);
    return { input, output, el, key };
  }

  const csiBrightness = pictureSlider("brightness", "PiCam2 brightness", -1, 1, 0.05);
  const csiExposure = pictureSlider("exposure_ev", "PiCam2 exposure compensation", -4, 4, 0.1);
  const stereoBrightness = pictureSlider("stereo_brightness", "Stereo brightness", -1, 1, 0.05);
  const sliderOf = { brightness: csiBrightness, exposure_ev: csiExposure, stereo_brightness: stereoBrightness };

  const csiNotice = h("p", { class: "frame-caption" });
  const stereoNotice = h("p", { class: "frame-caption" });
  const csiApply = actionButton("Apply PiCam2 picture", { iconName: "refresh", onclick: () => applyGroup(["brightness", "exposure_ev"]) });
  const csiReset = actionButton("Reset PiCam2 picture", { iconName: "refresh", onclick: () => resetGroup(["brightness", "exposure_ev"]) });
  const stereoApply = actionButton("Apply stereo brightness", { iconName: "refresh", onclick: () => applyGroup(["stereo_brightness"]) });
  const stereoReset = actionButton("Reset stereo brightness", { iconName: "refresh", onclick: () => resetGroup(["stereo_brightness"]) });
  const csiPicture = h("div", {}, h("div", { class: "form-row" }, csiBrightness.el, csiExposure.el), h("div", { class: "actions" }, csiApply, csiReset), csiNotice);
  const stereoPicture = h("div", {}, stereoBrightness.el, h("div", { class: "actions" }, stereoApply, stereoReset), stereoNotice);

  function dirtyKeys(keys) {
    return keys.filter((key) => Math.abs(picture.values[key] - picture.saved[key]) > 1e-9);
  }

  function syncSlider(key) {
    const slider = sliderOf[key];
    const value = picture.values[key];
    slider.input.value = String(value);
    slider.output.textContent = formatPicture(key, value);
  }

  function applyDisabledState() {
    const csi = picture.available && csiActive && !picture.busy;
    const stereo = picture.available && stereoActive && !picture.busy;
    for (const slider of [csiBrightness, csiExposure]) slider.input.disabled = !csi;
    csiApply.disabled = !csi;
    csiReset.disabled = !csi;
    stereoBrightness.input.disabled = !stereo;
    stereoApply.disabled = !stereo;
    stereoReset.disabled = !stereo;
  }

  function renderPictureNotice() {
    const lines = [];
    if (picture.error) lines.push(picture.error);
    else if (picture.message) lines.push(picture.message);
    else if (!picture.available) lines.push("The camera picture controls are not available on this backend.");
    const refused = picture.details.filter(([name]) => name !== "range");
    if (refused.length) lines.push(`Refused: ${refused.map(([name, why]) => `${name}: ${why}`).join("; ")}.`);
    const text = lines.join(" ");
    csiNotice.textContent = picture.group === "stereo" ? "" : text;
    stereoNotice.textContent = picture.group === "csi" ? "" : text;
  }

  function adoptPicture(reply, { force = false } = {}) {
    picture.available = reply.available === true;
    const controls = reply.controls || {};
    const state = reply.picture_controls || {};
    picture.details = Object.entries(state.refused || {});
    for (const key of Object.keys(sliderOf)) {
      const value = controls[key];
      if (typeof value !== "number") continue;
      // A dirty slider belongs to the operator: a poll must not rewrite it. An acknowledgement
      // does, because it is the result of the operator's own Apply.
      if (!force && dirtyKeys([key]).length) continue;
      picture.values[key] = value;
      picture.saved[key] = value;
      syncSlider(key);
    }
  }

  async function loadPicture(preserveError = false) {
    const prior = picture.error;
    try {
      const reply = await api("/api/vision/picture");
      adoptPicture(reply);
      picture.error = null;
    } catch (err) {
      picture.available = false;
      picture.error = err.message;
    }
    if (preserveError && prior) picture.error = prior;
    applyDisabledState();
    renderPictureNotice();
  }

  async function sendPicture(patch) {
    picture.busy = true;
    picture.error = null;
    picture.message = null;
    applyDisabledState();
    renderPictureNotice();
    try {
      const reply = await api("/api/vision/picture", { method: "POST", body: patch });
      adoptPicture(reply, { force: true });
      picture.message = "Saved: the camera acknowledged the change.";
      if (!paused) loadFrame();
      if (!stereoPaused) loadStereo();
    } catch (err) {
      picture.error = err.message;
      // A timeout leaves the applied state unknown: re-read once, never retry blindly.
      await loadPicture(true);
    } finally {
      picture.busy = false;
      applyDisabledState();
      renderPictureNotice();
    }
  }

  async function applyGroup(keys) {
    if (picture.busy) return;
    picture.group = keys.includes("stereo_brightness") ? "stereo" : "csi";
    const patch = {};
    for (const key of dirtyKeys(keys)) patch[key] = picture.values[key];
    if (Object.keys(patch).length === 0) {
      picture.message = "No change to apply.";
      picture.error = null;
      renderPictureNotice();
      return;
    }
    await sendPicture(patch);
  }

  async function resetGroup(keys) {
    picture.group = keys.includes("stereo_brightness") ? "stereo" : "csi";
    const patch = {};
    for (const key of keys) {
      picture.values[key] = 0;
      syncSlider(key);
      patch[key] = 0;
    }
    await sendPicture(patch);
  }

  shell.el.append(
    panel("Pi Camera (CSI)", "Newest frame, refreshed every two seconds", [now, pause], camera, csiPicture, frameBox, frameCaption),
    panel("USB stereo camera", "The depth map by default, or one still of each eye; refreshed every two seconds; the camera service alone opens the camera", [stereoNow, stereoPause, stereoToggle], stereoStatusBox, stereoPicture, depthFigure, stereoPair, stereoNote),
    detectors,
    panel("Hailo-8: USB stereo camera, left eye", "Boxes are drawn on an empty frame of the size the Hailo analysed; the camera's own pictures are in the panel above", null, hailoFrame),
  );

  // Mean luma (0-255) and the clipped-white share of a downsampled copy of the frame. null when
  // the JPEG cannot be decoded, so a truncated answer is never published as a picture.
  async function measureBrightness(blob) {
    try {
      const bitmap = await createImageBitmap(blob);
      const canvas = document.createElement("canvas");
      canvas.width = 32;
      canvas.height = 18;
      const context = canvas.getContext("2d", { willReadFrequently: true });
      context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
      bitmap.close();
      const { data } = context.getImageData(0, 0, canvas.width, canvas.height);
      let sum = 0;
      let white = 0;
      for (let i = 0; i < data.length; i += 4) {
        const luma = 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2];
        sum += luma;
        if (luma >= CLIPPED_AT) white += 1;
      }
      const count = data.length / 4;
      return {
        brightness: Math.round(sum / count),
        clipped: count > 0 && white / count >= CLIPPED_FRACTION,
      };
    } catch (err) {
      return null;
    }
  }

  async function loadFrame() {
    if (frameAbort) return; // one refresh in flight: a slow answer must not stack up
    const controller = new AbortController();
    frameAbort = controller;
    try {
      const response = await fetch("/api/vision/frame", { cache: "no-store", signal: controller.signal });
      if (!response.ok) {
        let message = `The panel answered ${response.status}.`;
        try {
          message = (await response.json()).error || message;
        } catch (err) {
          // keep the status text
        }
        frameState = { ...frameState, error: message };
        drawFrame();
        return;
      }
      const blob = await response.blob();
      const measured = await measureBrightness(blob);
      if (!measured) {
        frameState = { ...frameState, error: "The frame did not decode as a JPEG; keeping the last good picture." };
        drawFrame();
        return;
      }
      const id = response.headers.get("X-Frame-Id");
      const unchanged = id && frameState.meta && id === frameState.meta.id ? (frameState.unchanged || 0) + 1 : 0;
      const url = URL.createObjectURL(blob);
      if (frameUrl) URL.revokeObjectURL(frameUrl);
      frameUrl = url;
      frameState = {
        error: null,
        meta: {
          id,
          width: Number(response.headers.get("X-Frame-Width")) || null,
          height: Number(response.headers.get("X-Frame-Height")) || null,
          brightness: measured.brightness,
          clipped: measured.clipped,
        },
        at: performance.now(),
        unchanged,
      };
      drawFrame();
    } catch (err) {
      if (err && err.name === "AbortError") return;
      frameState = { ...frameState, error: "The panel does not answer." };
      drawFrame();
    } finally {
      if (frameAbort === controller) frameAbort = null;
    }
  }

  // ---- the stereo camera

  const headerNumber = (response, name) => {
    const text = response.headers.get(name);
    if (text === null || text === "") return null;
    const value = Number(text);
    return Number.isFinite(value) ? value : null;
  };

  function eyeNote(eye, text) {
    const box = eyes[eye];
    box.frame.className = "frame blank";
    box.frame.style.aspectRatio = "4 / 3";
    box.frame.replaceChildren();
    box.reading.replaceChildren();
    box.caption.textContent = text;
    if (eyeUrl[eye]) URL.revokeObjectURL(eyeUrl[eye]);
    eyeUrl[eye] = null;
  }

  function drawEye(eye, blob, response) {
    const box = eyes[eye];
    const meta = {
      id: response.headers.get("X-Frame-Id"),
      age: headerNumber(response, "X-Frame-Age-S"),
      brightness: headerNumber(response, "X-Frame-Brightness"),
      width: headerNumber(response, "X-Frame-Width") || 1280,
      height: headerNumber(response, "X-Frame-Height") || 960,
    };
    const url = URL.createObjectURL(blob);
    const img = h("img", { alt: `The newest frame from the stereo camera's ${eye} eye`, src: url, width: String(meta.width), height: String(meta.height) });
    box.frame.className = "frame";
    box.frame.style.aspectRatio = `${meta.width} / ${meta.height}`;
    box.frame.replaceChildren(img);
    if (eyeUrl[eye]) URL.revokeObjectURL(eyeUrl[eye]);
    eyeUrl[eye] = url;
    const fresh = meta.age !== null && meta.age <= STEREO_FRESH_S;
    const dark = meta.brightness !== null && meta.brightness < DARK_BELOW;
    box.reading.replaceChildren(
      ...[
      readouts(
        readout("Brightness", meta.brightness === null ? "–" : num(meta.brightness, 1), meta.brightness === null ? null : "of 255", null, true),
        readout("Frame age", meta.age === null ? "–" : num(meta.age, 2), meta.age === null ? null : "s"),
      ),
      meta.brightness === null ? null : meter((meta.brightness / 255) * 100, dark ? "warn" : "ok"),
      ].filter(Boolean),
    );
    const parts = [`Frame ${meta.id || "?"}, ${meta.width} × ${meta.height}.`];
    if (meta.age !== null && !fresh) parts.push(`Stale: ${num(meta.age, 1)} s old, so this is not what the camera sees now.`);
    if (meta.brightness === null) parts.push("Brightness was not measured: the JPEG is not a kind the panel reads.");
    else if (dark && fresh) parts.push("The frame is fresh and dark: a dark scene reads near 0: not a camera fault (night, or a covered lens).");
    else if (dark) parts.push("The frame is dark.");
    box.caption.textContent = parts.join(" ");
  }

  async function loadEye(eye) {
    try {
      const response = await fetch(`/api/vision/stereo/frame?eye=${eye}`, { cache: "no-store" });
      if (!response.ok) {
        let message = `The panel answered ${response.status}.`;
        try {
          message = (await response.json()).error || message;
        } catch (err) {
          // keep the status text
        }
        eyeNote(eye, `No picture: ${message}`);
        return;
      }
      drawEye(eye, await response.blob(), response);
    } catch (err) {
      eyeNote(eye, "No picture: the panel does not answer.");
    }
  }

  function depthNote(text) {
    depthFrame.className = "frame blank";
    depthFrame.style.aspectRatio = "4 / 3";
    depthFrame.replaceChildren();
    depthReading.replaceChildren();
    depthCaption.textContent = text;
    if (depthUrl) URL.revokeObjectURL(depthUrl);
    depthUrl = null;
  }

  // Both views say the same thing when there is nothing to show.
  function pictureNote(text) {
    for (const eye of EYES) eyeNote(eye, text);
    depthNote(text);
  }

  function setStereoView(next) {
    stereoView = next;
    stereoPair.hidden = next !== "eyes";
    depthFigure.hidden = next !== "depth";
    stereoToggle.lastChild.textContent = next === "depth" ? "Show the two eyes" : "Show depth";
    stereoNote.textContent = "";
    // Switching to the eyes starts a fetch for them, so say so until it answers - the same hint the
    // mount path gives, now only when the eyes are the view actually being loaded.
    if (next === "eyes") for (const eye of EYES) eyeNote(eye, "Waiting for the first frame…");
    loadStereo();
  }

  function drawDepth(blob, response) {
    const meta = {
      id: response.headers.get("X-Frame-Id"),
      age: headerNumber(response, "X-Frame-Age-S"),
      matched: headerNumber(response, "X-Depth-Valid-Fraction"),
      width: headerNumber(response, "X-Frame-Width") || 480,
      height: headerNumber(response, "X-Frame-Height") || 360,
    };
    const url = URL.createObjectURL(blob);
    const img = h("img", { alt: "Stereo depth map: red is close, blue is far, black has no match", src: url, width: String(meta.width), height: String(meta.height) });
    depthFrame.className = "frame";
    depthFrame.style.aspectRatio = `${meta.width} / ${meta.height}`;
    depthFrame.replaceChildren(img);
    if (depthUrl) URL.revokeObjectURL(depthUrl);
    depthUrl = url;
    const fresh = meta.age !== null && meta.age <= STEREO_FRESH_S;
    depthReading.replaceChildren(
      readouts(
        readout("Depth matched", meta.matched === null ? "–" : num(meta.matched * 100, 0), meta.matched === null ? null : "% of the picture", null, true),
        readout("Frame age", meta.age === null ? "–" : num(meta.age, 2), meta.age === null ? null : "s"),
      ),
    );
    const parts = [`Frame ${meta.id || "?"}, ${meta.width} × ${meta.height}.`];
    if (meta.age !== null && !fresh) parts.push(`Stale: ${num(meta.age, 1)} s old, so this is not what the camera sees now.`);
    if (meta.matched !== null && meta.matched < 0.05) parts.push("Almost nothing matched: a dark, blank or very near scene has nothing for the two eyes to agree on. That is the scene, not a camera fault.");
    depthCaption.textContent = parts.join(" ");
  }

  async function loadDepth(info) {
    if (!info || !info.ok) {
      depthNote(info && info.predates ? `${info.error} Show the two eyes instead.` : `No depth map: ${info && info.error ? info.error : "the panel has no depth information."}`);
      return;
    }
    try {
      const response = await fetch("/api/vision/stereo/frame?eye=depth", { cache: "no-store" });
      if (!response.ok) {
        let message = `The panel answered ${response.status}.`;
        try {
          message = (await response.json()).error || message;
        } catch (err) {
          // keep the status text
        }
        depthNote(`No depth map: ${message}`);
        return;
      }
      drawDepth(await response.blob(), response);
    } catch (err) {
      depthNote("No depth map: the panel does not answer.");
    }
  }

  async function loadStereo() {
    if (stereoBusy) return;
    stereoBusy = true;
    try {
      let data;
      try {
        data = await api(`/api/vision/stereo?view=${stereoView}`);
      } catch (err) {
        setIfChanged(stereoStatusBox, { panel: err.message }, () => [notice("fault", err.message)]);
        pictureNote("No picture: the panel does not answer.");
        stereoNote.textContent = "";
        return;
      }
      const section = data.stereo;
      setIfChanged(stereoStatusBox, section, () => stereoStatus(section));
      const state = section.ok && section.data ? section.data.state : null;
      stereoActive = state === "active";
      applyDisabledState();
      if (state !== "active") {
        const why = section.available === false && section.status === 404 ? STEREO_MISSING : !section.ok ? "the backend gives no stereo status." : state === "failed" ? `the camera is not delivering${section.data.error ? `: ${section.data.error}` : ""}.` : state === "disabled" ? "the stereo camera is disabled." : "the camera service's state is not known.";
        pictureNote(`No picture: ${why}`);
        stereoNote.textContent = "";
        return;
      }
      if (stereoView === "depth") {
        await loadDepth(data.depth);
        stereoNote.textContent = "Colour is how far apart the two eyes see each spot: red is close, blue is far, black has no match. The eyes are not calibrated or aligned, so this is a relative view, never metres.";
      } else {
        await Promise.all(EYES.map((eye) => loadEye(eye)));
        stereoNote.textContent = "Each picture is one JPEG of that eye at the camera's own size, scaled to fit. Brightness is the mean luma the panel measured in that very frame.";
      }
    } finally {
      stereoBusy = false;
    }
  }

  function npuEntry() {
    const list = latest && latest.detectors && latest.detectors.data ? latest.detectors.data.detectors || [] : [];
    return list.find((d) => d.id === "alta_npu") || null;
  }

  function drawFrame() {
    const meta = frameState.meta;
    if (!frameUrl || !meta) {
      frameBox.className = "frame blank";
      frameBox.style.aspectRatio = "16 / 9";
      frameBox.replaceChildren();
      frameCaption.textContent = frameState.error || "Waiting for the first frame…";
      return;
    }
    const width = meta.width || 1920;
    const height = meta.height || 1080;
    frameBox.className = "frame";
    frameBox.style.aspectRatio = `${width} / ${height}`;
    const img = h("img", { alt: "The newest frame from the Pi Camera", src: frameUrl, width: String(width), height: String(height) });
    const npu = npuEntry();
    const boxes = npu && npu.online ? npuBoxes(npu, width, height) : [];
    frameBox.replaceChildren(img, boxLayer(width, height, boxes));
    const dark = typeof meta.brightness === "number" && meta.brightness < DARK_BELOW;
    frameBox.classList.toggle("dark", dark);
    // A failed refresh, an unchanged frame id across two intervals, or two intervals without
    // any answer: the picture stays on screen but says it is not what the camera sees now.
    const ageS = frameState.at === null ? null : (performance.now() - frameState.at) / 1000;
    const stale = Boolean(frameState.error) || (frameState.unchanged || 0) >= 2 || (ageS !== null && ageS > (2 * FRAME_EVERY_MS) / 1000);
    frameBox.classList.toggle("stale", stale);
    const parts = [`Frame ${meta.id || "?"}, ${width} × ${height}.`];
    if (stale) parts.push(frameState.error ? `Stale: ${frameState.error}` : "Stale: the newest frame has not changed for two refreshes, so this is not what the camera sees now.");
    if (meta.clipped) parts.push(`${CLIPPED_TEXT}.`);
    else if (typeof meta.brightness === "number") parts.push(`Mean brightness ${meta.brightness} of 255${dark ? ": the frame is dark (night, or the lens is covered), which is not a camera fault" : ""}.`);
    parts.push(boxes.length ? `Boxes: the Alta NPU's newest set (${npu.age_ms} ms old), which may be a moment apart from this frame.` : npu && npu.online ? "The Alta NPU reports no objects." : "The Alta NPU is offline: no boxes.");
    frameCaption.textContent = parts.join(" ");
  }

  function update(data) {
    latest = data;
    const cam = data.camera;
    csiActive = Boolean(cam.ok && cam.data && cam.data.is_active);
    applyDisabledState();
    setIfChanged(camera, { ok: cam.ok, e: cam.error, d: cam.data }, () => {
      const problem = sectionNotice(cam, "Camera status");
      if (problem) return [problem];
      const c = cam.data || {};
      const out = [];
      if (c.error_message) out.push(notice("fault", c.error_message));
      out.push(
        readouts(
          readout("State", c.is_active ? status("ok", "Streaming") : status("fault", `Not streaming (${c.mode || "unknown"})`), null, c.device_path || null, true),
          readout("Sensor", c.sensor || "–", null, c.configuration && c.configuration.width ? `${c.configuration.width} × ${c.configuration.height} ${c.configuration.format || ""}` : null),
          readout("Frame rate", c.statistics ? num(c.statistics.current_fps, 1) : "–", "fps", c.statistics ? `target ${num(c.statistics.target_fps, 0)}, average ${num(c.statistics.average_fps, 1)}` : null),
          readout("Frames", c.statistics ? int(c.statistics.frames_captured) : "–", null, c.statistics ? `${int(c.statistics.frames_dropped)} dropped` : null),
          readout("Clients", c.client_count === undefined ? "–" : String(c.client_count)),
        ),
      );
      return [h("div", { class: "actions" }, ageTag(cam)), ...out];
    });

    const det = data.detectors;
    setIfChanged(detectors, det, () => {
      if (det.available === false && det.status === 404) {
        return [panel("Detectors", "Hailo-8 and the Alta NPU", null, notice("info", h("strong", { text: "Detectors route not available on this backend." }), " The backend predates GET /api/v2/ai/detectors; the panel shows the camera only."))];
      }
      const problem = sectionNotice(det, "Detectors");
      if (problem) return [panel("Detectors", "Hailo-8 and the Alta NPU", [ageTag(det)], problem)];
      const list = det.data.detectors || [];
      const hailo = list.find((d) => d.id === "hailo");
      const npu = list.find((d) => d.id === "alta_npu");
      return [
        h(
          "div",
          { class: "grid wide" },
          hailo ? detectorCard(hailo, "Hailo-8", "USB stereo camera, left eye") : panel("Hailo-8", null, null, empty("Not reported", "The backend lists no Hailo detector.")),
          npu ? detectorCard(npu, "Alta NPU", "Pi Camera (CSI), over the Ethernet link") : panel("Alta NPU", null, null, empty("Not reported", "The backend lists no Alta NPU detector.")),
        ),
      ];
    });

    // The Hailo's boxes on an empty frame of its own size.
    const list = det.ok && det.data ? det.data.detectors || [] : [];
    const hailo = list.find((d) => d.id === "hailo");
    setIfChanged(hailoFrame, hailo ? { f: hailo.frame, d: hailo.detections, o: hailo.online } : null, () => {
      if (!hailo || !hailo.frame || !hailo.frame.width) return [empty("No frame analysed yet", hailo && hailo.online ? "The Hailo has not analysed a frame." : "The Hailo detector is offline.")];
      const box = h("div", { class: "frame blank" });
      box.style.aspectRatio = `${hailo.frame.width} / ${hailo.frame.height}`;
      box.append(boxLayer(hailo.frame.width, hailo.frame.height, hailoBoxes(hailo)));
      return [box, h("p", { class: "frame-caption", text: `${hailo.frame.width} × ${hailo.frame.height}, ${(hailo.detections || []).length} objects, source: ${hailo.frame.source || "unknown"}.` })];
    });

    if (frameState.meta || frameState.error || frameUrl) drawFrame();
  }

  loadPicture();
  loadFrame();
  frameTimer = setInterval(() => {
    if (!paused && !document.hidden && shell.el.isConnected) loadFrame();
    else if (!shell.el.isConnected) clearInterval(frameTimer);
  }, FRAME_EVERY_MS);
  // Only the view being fetched can be waiting: in depth mode the two eyes are hidden and never
  // requested, so an unconditional "waiting" line would sit there forever and tell the operator
  // nothing true.
  if (stereoView === "eyes") for (const eye of EYES) eyeNote(eye, "Waiting for the first frame…");
  loadStereo();
  stereoTimer = setInterval(() => {
    if (!stereoPaused && !document.hidden && shell.el.isConnected) loadStereo();
    else if (!shell.el.isConnected) clearInterval(stereoTimer);
  }, FRAME_EVERY_MS);

  return {
    ...shell,
    update,
    destroy() {
      clearInterval(frameTimer);
      clearInterval(stereoTimer);
      if (frameAbort) frameAbort.abort();
      if (frameUrl) URL.revokeObjectURL(frameUrl);
      for (const eye of EYES) if (eyeUrl[eye]) URL.revokeObjectURL(eyeUrl[eye]);
    },
  };
}
