// IMU: the Sense HAT sits on the Libre Alta and streams over the Ethernet link. Nothing here
// reads a sensor on this Pi.

import { empty, h, int, legend, lineChart, notice, num, panel, readout, readouts, setIfChanged, signed, status, svg } from "./dom.js";
import { ageTag, sectionNotice, viewShell } from "./view.js";

const SPAN_S = 60;
const STALE_S = 0.5;
// Kept across tab visits so the chart does not start empty each time.
const history = [];

function remember(roll, pitch, now) {
  history.push({ at: now, a: typeof roll === "number" ? roll : null, b: typeof pitch === "number" ? pitch : null });
  while (history.length && now - history[0].at > SPAN_S * 1000) history.shift();
}

function gauge(roll, pitch, limit) {
  const size = 200;
  const c = size / 2;
  const r = 78;
  const scale = (limit || 30) * 1.25;
  const dot = (v) => Math.max(-1, Math.min(1, v / scale)) * (r * 1.25);
  const has = typeof roll === "number" && typeof pitch === "number";
  const out = Boolean(limit && has && Math.hypot(roll, pitch) > limit);
  const root = svg("svg", { viewBox: `0 0 ${size} ${size}`, class: "level-gauge", role: "img", "data-alarm": String(out), "aria-label": has ? `Roll ${roll.toFixed(1)} degrees, pitch ${pitch.toFixed(1)} degrees` : "No attitude" });
  root.append(svg("circle", { class: "ring", cx: c, cy: c, r: r * 1.25 }));
  root.append(svg("line", { class: "cross", x1: c - r * 1.25, x2: c + r * 1.25, y1: c, y2: c }));
  root.append(svg("line", { class: "cross", x1: c, x2: c, y1: c - r * 1.25, y2: c + r * 1.25 }));
  if (limit) root.append(svg("circle", { class: "limit", cx: c, cy: c, r: (limit / scale) * r * 1.25 }));
  root.append(svg("text", { class: "gauge-label", x: c, y: 13, "text-anchor": "middle", text: "pitch +" }));
  root.append(svg("text", { class: "gauge-label", x: size - 6, y: c - 5, "text-anchor": "end", text: "roll +" }));
  if (limit) root.append(svg("text", { class: "gauge-label", x: c, y: c + (limit / scale) * r * 1.25 + 11, "text-anchor": "middle", text: `${limit}° limit` }));
  if (has) root.append(svg("circle", { class: "bubble", cx: c + dot(roll), cy: c - dot(pitch), r: 9 }));
  return root;
}

export function imuView() {
  const shell = viewShell({ title: "IMU", lede: "The Sense HAT on the Libre Alta, streamed to this Pi over the Ethernet link. This Pi has no IMU of its own.", every: 250 });
  const feed = h("div");
  const attitude = h("div");
  const chart = h("div");
  const tilt = h("div");
  let lastChart = 0;

  shell.el.append(
    panel("Feed", "Sense HAT on the Alta, over Ethernet", null, feed),
    h("div", { class: "grid wide" }, panel("Attitude", "Roll against pitch; the dashed ring is the tilt limit", null, attitude), panel("Roll and pitch", `The last ${SPAN_S} seconds`, null, chart)),
    panel("Tilt protection", "As the tractor safety monitor sees it", null, tilt),
  );

  function update(data) {
    const now = performance.now();
    const imuSection = data.imu;
    const d = imuSection.data || {};
    const reading = d.reading || null;
    const live = imuSection.ok && reading && typeof d.last_read_age_s === "number" && d.last_read_age_s <= STALE_S;
    remember(live ? reading.roll : null, live ? reading.pitch : null, now);

    const tiltSection = data.tilt;
    const limit = tiltSection.ok && tiltSection.data && typeof tiltSection.data.limit_deg === "number" ? tiltSection.data.limit_deg : null;

    const stream = d.stream || null;
    setIfChanged(feed, { s: imuSection.ok, e: imuSection.error, st: stream, src: d.source, run: d.running, det: d.detail, age: live }, () => {
      const problem = sectionNotice(imuSection, "IMU status");
      if (problem) return [problem];
      const out = [];
      if (!reading) out.push(notice("fault", h("strong", { text: "No reading from the Alta's IMU stream." }), ` ${d.detail || "The Alta is not sending, or this Pi rejects what it sends."}`));
      else if (!live) out.push(notice("fault", h("strong", { text: "The IMU stream has stalled." }), ` The last reading is ${num(d.last_read_age_s, 1)} s old.`));
      out.push(
        readouts(
          readout("Source", d.source === "real" ? status("ok", "Real sensor") : status(d.source === "simulated" ? "warn" : "absent", d.source === "simulated" ? "Simulated" : d.source || "Unknown"), null, "Sense HAT on the Alta, over Ethernet", true),
          readout("Running", d.running ? "Yes" : "No"),
          readout("Stream from", stream ? stream.peer : "–", null, stream ? `boot ${stream.boot_id}, sequence ${int(stream.seq)}` : null),
          readout("Accepted / rejected", stream ? `${int(stream.accepted)} / ${int(stream.rejected)}` : "–", null, stream && stream.rejected ? "rejected datagrams failed authentication, source or sequence checks" : null),
        ),
      );
      return [h("div", { class: "actions" }, ageTag(imuSection)), ...out];
    });

    const roll = live ? reading.roll : null;
    const pitch = live ? reading.pitch : null;
    setIfChanged(attitude, { roll, pitch, limit, r: reading && [reading.yaw_relative, reading.accel_x, reading.accel_y, reading.accel_z, reading.calibration_status, reading.heading_reference, reading.age_s] }, () => {
      if (!reading) return [empty("No attitude", "The Alta's IMU stream is not delivering readings.")];
      return [
        h(
          "div",
          { class: "imu-top" },
          gauge(roll, pitch, limit),
          readouts(
            readout("Roll", signed(roll, 1), "°", null, true),
            readout("Pitch", signed(pitch, 1), "°", null, true),
            readout("Yaw (relative)", signed(reading.yaw_relative, 1), "°", reading.heading_reference || null),
            readout("Acceleration", `${num(reading.accel_x, 2)} · ${num(reading.accel_y, 2)} · ${num(reading.accel_z, 2)}`, "m/s²", "x · y · z"),
            readout("Gyro offset", reading.calibration_status ? reading.calibration_status.replaceAll("_", " ") : "–"),
            readout("Reading age", typeof reading.age_s === "number" ? num(reading.age_s * 1000, 0) : "–", "ms"),
          ),
        ),
      ];
    });

    if (now - lastChart >= 480) {
      lastChart = now;
      const points = history.map((p) => ({ t: (p.at - now) / 1000, a: p.a, b: p.b }));
      chart.replaceChildren(lineChart({ points, labelA: "Roll", labelB: "Pitch", limit, span: SPAN_S }), legend([{ color: "var(--chart-a)", label: "Roll" }, { color: "var(--chart-b)", label: "Pitch" }]));
    }

    const t = tiltSection.data;
    setIfChanged(tilt, { s: tiltSection.ok, e: tiltSection.error, t }, () => {
      const problem = sectionNotice(tiltSection, "Tilt state");
      if (problem) return [problem];
      if (!t) return [empty("No tilt data", "The backend reported no tilt block.")];
      return [
        readouts(
          readout("Protection", t.tilt_protection_active ? status("ok", "Active") : status("warn", "Inactive"), null, null, true),
          readout("Source", t.source || "–"),
          readout("Limit", num(t.limit_deg, 0), "°"),
          readout("Roll / pitch", `${signed(t.roll_deg, 1)} · ${signed(t.pitch_deg, 1)}`, "°"),
          readout("Age", t.age_s === null || t.age_s === undefined ? "–" : num(t.age_s * 1000, 0), "ms"),
        ),
        t.detail ? notice(t.tilt_protection_active ? "ok" : "warn", t.detail) : null,
      ];
    });
  }

  return { ...shell, update, interval: () => 250 };
}
