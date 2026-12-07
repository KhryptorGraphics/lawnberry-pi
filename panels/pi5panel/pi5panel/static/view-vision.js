// Vision: the Pi Camera (CSI) feeding the Alta's NPU, and the two detectors. The Hailo
// reads the USB stereo camera's left eye, which the backend serves no picture of, so its
// boxes are drawn on an empty frame of the same size.

import { actionButton } from "./api.js";
import { empty, h, int, liveAge, notice, num, panel, readout, readouts, setIfChanged, status, svg, table } from "./dom.js";
import { npuLabel } from "./labels.js";
import { ageTag, sectionNotice, viewShell } from "./view.js";

const FRAME_EVERY_MS = 2000;
const DARK_BELOW = 12; // mean luma of 255 under which a frame is called dark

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
    .map((d) => ({ x: d.box[1] * width, y: d.box[0] * height, w: (d.box[3] - d.box[1]) * width, h: (d.box[2] - d.box[0]) * height, label: npuLabel(d.class_id), confidence: `${d.score} %` }));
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
  if (entry.id === "alta_npu") items.push(readout("Datagrams", `${int(entry.accepted)} accepted`, null, entry.rejected ? `${int(entry.rejected)} rejected${entry.last_rejection ? `: ${entry.last_rejection}` : ""}` : null));
  const message = entry.error || entry.detections_error || entry.detail;
  const rows = entry.id === "hailo" ? entry.detections || [] : (entry.detections || []).map((d) => ({ class: npuLabel(d.class_id), confidence: d.score / 100, bbox: null }));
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

export function visionView() {
  const shell = viewShell({ title: "Vision", lede: "The Pi Camera (CSI) feeds the Alta's NPU; the USB stereo camera's left eye feeds this Pi's Hailo-8.", every: 1500 });
  let paused = false;
  let frameUrl = null;
  let frameTimer = null;
  let latest = null;
  let frameState = { error: null, meta: null };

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

  shell.el.append(
    panel("Pi Camera (CSI)", "Newest frame, refreshed every two seconds", [now, pause], camera, frameBox, frameCaption),
    detectors,
    panel("Hailo-8: USB stereo camera, left eye", "No picture of this camera is served; its boxes are drawn on an empty frame of the same size", null, hailoFrame),
  );

  // Mean brightness (0-255) of a downsampled copy of the frame; null when it cannot be read.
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
      for (let i = 0; i < data.length; i += 4) sum += 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2];
      return Math.round(sum / (data.length / 4));
    } catch (err) {
      return null;
    }
  }

  async function loadFrame() {
    try {
      const response = await fetch("/api/vision/frame", { cache: "no-store" });
      if (!response.ok) {
        let message = `The panel answered ${response.status}.`;
        try {
          message = (await response.json()).error || message;
        } catch (err) {
          // keep the status text
        }
        frameState = { error: message, meta: null };
        drawFrame();
        return;
      }
      const blob = await response.blob();
      const brightness = await measureBrightness(blob);
      const url = URL.createObjectURL(blob);
      if (frameUrl) URL.revokeObjectURL(frameUrl);
      frameUrl = url;
      frameState = {
        error: null,
        meta: { id: response.headers.get("X-Frame-Id"), width: Number(response.headers.get("X-Frame-Width")) || null, height: Number(response.headers.get("X-Frame-Height")) || null, brightness },
        at: performance.now(),
      };
      drawFrame();
    } catch (err) {
      frameState = { error: "The panel does not answer.", meta: null };
      drawFrame();
    }
  }

  function npuEntry() {
    const list = latest && latest.detectors && latest.detectors.data ? latest.detectors.data.detectors || [] : [];
    return list.find((d) => d.id === "alta_npu") || null;
  }

  function drawFrame() {
    if (frameState.error || !frameUrl) {
      frameBox.className = "frame blank";
      frameBox.style.aspectRatio = "16 / 9";
      frameBox.replaceChildren();
      frameCaption.textContent = frameState.error || "Waiting for the first frame…";
      return;
    }
    const meta = frameState.meta;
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
    const light = typeof meta.brightness === "number" ? ` Mean brightness ${meta.brightness} of 255${dark ? ": the frame is dark (night, or the lens is covered), which is not a camera fault" : ""}.` : "";
    frameCaption.textContent = `Frame ${meta.id || "?"}, ${width} × ${height}.${light} ${boxes.length ? `Boxes: the Alta NPU's newest set (${npu.age_ms} ms old), which may be a moment apart from this frame.` : npu && npu.online ? "The Alta NPU reports no objects." : "The Alta NPU is offline: no boxes."}`;
  }

  function update(data) {
    latest = data;
    const cam = data.camera;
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

  loadFrame();
  frameTimer = setInterval(() => {
    if (!paused && !document.hidden && shell.el.isConnected) loadFrame();
    else if (!shell.el.isConnected) clearInterval(frameTimer);
  }, FRAME_EVERY_MS);

  return {
    ...shell,
    update,
    destroy() {
      clearInterval(frameTimer);
      if (frameUrl) URL.revokeObjectURL(frameUrl);
    },
  };
}
