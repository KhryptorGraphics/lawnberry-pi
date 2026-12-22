// DOM helpers, the icon set, number formats and the small components every view shares.
// All dynamic text (SSIDs, unit descriptions, log lines, backend messages) is untrusted
// and is only ever inserted as text nodes.

const SVG_NS = "http://www.w3.org/2000/svg";

export function h(tag, attrs, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (value === true) node.setAttribute(key, "");
    else node.setAttribute(key, value);
  }
  append(node, children);
  return node;
}

export function append(node, children) {
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(typeof child === "string" || typeof child === "number" ? String(child) : child);
  }
  return node;
}

export function svg(tag, attrs, ...children) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined) continue;
    if (key === "class") node.setAttribute("class", value);
    else if (key === "text") node.textContent = value;
    else node.setAttribute(key, value);
  }
  for (const child of children.flat(Infinity)) if (child) node.append(child);
  return node;
}

// ---------------------------------------------------------------- icons
// One authored set: 24 x 24, 1.75 stroke, round caps and joins.
const ICONS = {
  overview: "M4 4h6.5v6.5H4zM13.5 4H20v6.5h-6.5zM4 13.5h6.5V20H4zM13.5 13.5H20V20h-6.5z",
  network: "M12 3a9 9 0 100 18 9 9 0 000-18zM3 12h18M12 3c2.6 2.5 4 5.6 4 9s-1.4 6.5-4 9c-2.6-2.5-4-5.6-4-9s1.4-6.5 4-9z",
  halow:
    "M12 12.9a1.1 1.1 0 100-2.2 1.1 1.1 0 000 2.2zM8.4 8.4a5.1 5.1 0 000 7.2M15.6 8.4a5.1 5.1 0 010 7.2M5.5 5.5a9.2 9.2 0 000 13M18.5 5.5a9.2 9.2 0 010 13",
  link: "M7 3h10v8h-2v3H9v-3H7zM12 14v7M10 6v2M14 6v2",
  rtk: "M12 7.5a4.5 4.5 0 100 9 4.5 4.5 0 000-9zM12 3v4M12 17v4M3 12h4M17 12h4M12 11a1 1 0 100 2 1 1 0 000-2z",
  imu: "M3 8.5h18v7H3zM9 8.5v2.5M15 8.5v2.5M12 14.2a1.4 1.4 0 100-2.8 1.4 1.4 0 000 2.8z",
  vision: "M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12zM12 9a3 3 0 100 6 3 3 0 000-6z",
  mower: "M12 3l7.5 3v5.5c0 4.5-3.2 8.3-7.5 9.5-4.3-1.2-7.5-5-7.5-9.5V6zM8.8 12l2.4 2.4 4.3-4.4",
  services: "M4 5h16v5H4zM4 14h16v5H4zM7.5 7.5h.01M7.5 16.5h.01",
  devices: "M7 7h10v10H7zM10 3v4M14 3v4M10 17v4M14 17v4M3 10h4M3 14h4M17 10h4M17 14h4",
  system: "M12 3v8M6.4 6.8a8 8 0 1011.2 0",
  ok: "M12 3a9 9 0 100 18 9 9 0 000-18zM8 12.3l2.7 2.7L16 9.6",
  warn: "M12 4l9.2 16H2.8zM12 10v4M12 17h.01",
  fault: "M12 3a9 9 0 100 18 9 9 0 000-18zM9 9l6 6M15 9l-6 6",
  absent: "M12 3a9 9 0 100 18 9 9 0 000-18zM8 12h8",
  unknown: "M12 3a9 9 0 100 18 9 9 0 000-18zM9.6 9.6a2.5 2.5 0 114 2c-.9.6-1.6 1.1-1.6 2.3M12 17h.01",
  chevron: "M9 6l6 6-6 6",
  refresh: "M20 11a8 8 0 10-2.3 5.7M20 5v6h-6",
  sun: "M12 8a4 4 0 100 8 4 4 0 000-8zM12 2.5V5M12 19v2.5M2.5 12H5M19 12h2.5M5.3 5.3l1.8 1.8M16.9 16.9l1.8 1.8M5.3 18.7l1.8-1.8M16.9 7.1l1.8-1.8",
  moon: "M20 14.5A8.5 8.5 0 019.5 4a8.5 8.5 0 1010.5 10.5z",
  logout: "M9 4H5v16h4M15 8l4 4-4 4M19 12H9",
  info: "M12 3a9 9 0 100 18 9 9 0 000-18zM12 11v5M12 8h.01",
  plus: "M12 5v14M5 12h14",
  trash: "M5 7h14M10 7V4h4v3M7 7l1 13h8l1-13",
  edit: "M4 20l1-4L16 5l3 3L8 19z",
  flask: "M9 3h6M10 3v6L5 19a1 1 0 00.9 1.5h12.2A1 1 0 0019 19l-5-10V3M8 14h8",
  swap: "M7 7h12l-3-3M17 17H5l3 3",
  external: "M14 4h6v6M20 4l-9 9M18 14v5H5V6h5",
  scan: "M12 12l5-5M12 3a9 9 0 109 9M12 7a5 5 0 105 5",
  restart: "M4 12a8 8 0 018-8c2.4 0 4.5 1 6 2.7M20 4v4h-4M20 12a8 8 0 01-8 8c-2.4 0-4.5-1-6-2.7M4 20v-4h4",
  log: "M6 3h9l4 4v14H6zM9 12h7M9 16h7M9 8h3",
};

export function icon(name, extra) {
  const node = svg("svg", {
    viewBox: "0 0 24 24",
    class: "icon" + (extra ? " " + extra : ""),
    "aria-hidden": "true",
    focusable: "false",
  });
  node.append(svg("path", { d: ICONS[name] || ICONS.unknown }));
  return node;
}

// ---------------------------------------------------------------- formats

export function num(value, digits = 1) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "–";
}

export function int(value) {
  return typeof value === "number" && Number.isFinite(value) ? Math.round(value).toLocaleString("en-US") : "–";
}

export function signed(value, digits = 1) {
  return typeof value === "number" && Number.isFinite(value) ? (value >= 0 ? "+" : "−") + Math.abs(value).toFixed(digits) : "–";
}

export function duration(seconds) {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds < 0) return "–";
  const s = Math.floor(seconds);
  const d = Math.floor(s / 86400);
  const hr = Math.floor((s % 86400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  if (d) return `${d} d ${hr} h`;
  if (hr) return `${hr} h ${m} min`;
  if (m) return `${m} min ${s % 60} s`;
  return `${s} s`;
}

export function age(seconds) {
  if (typeof seconds !== "number" || !Number.isFinite(seconds)) return "–";
  if (seconds < 1) return `${Math.round(seconds * 1000)} ms`;
  if (seconds < 100) return `${seconds.toFixed(seconds < 10 ? 1 : 0)} s`;
  return duration(seconds);
}

export function bytes(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "–";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let v = value;
  let i = 0;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i += 1;
  }
  return `${v >= 100 || i === 0 ? v.toFixed(0) : v.toFixed(1)} ${units[i]}`;
}

// ---------------------------------------------------------------- components

const LEVEL_TEXT = { ok: "OK", warn: "Check", fault: "Fault", absent: "Not fitted", unknown: "No data" };

export function levelIcon(level) {
  const node = icon(level in LEVEL_TEXT ? level : "unknown", "level-icon");
  node.dataset.level = level;
  return node;
}

export function status(level, text) {
  return h("span", { class: "status", "data-level": level }, icon(level in LEVEL_TEXT ? level : "unknown"), text || LEVEL_TEXT[level] || level);
}

export function notice(level, ...content) {
  const name = level === "info" || !(level in LEVEL_TEXT) ? "info" : level;
  return h("div", { class: "notice", "data-level": level, role: level === "fault" ? "alert" : "status" }, icon(name), h("div", null, ...content));
}

export function empty(title, text) {
  return h("div", { class: "empty" }, h("strong", { text: title }), text ? h("span", { text }) : null);
}

export function skeleton() {
  return h("div", { class: "skeleton", "aria-hidden": "true" }, h("span"), h("span"), h("span"));
}

export function readout(label, value, unit, note, big) {
  const dd = h("dd", { class: big ? "big" : null });
  dd.append(value === null || value === undefined ? "–" : value);
  if (unit) dd.append(h("span", { class: "unit", text: unit }));
  if (note) {
    const small = h("span", { class: "note" });
    small.append(note);
    dd.append(small);
  }
  return h("div", { class: "readout" }, h("dt", { text: label }), dd);
}

export function readouts(...items) {
  return h("dl", { class: "readouts" }, items.filter(Boolean));
}

export function panel(title, sub, actions, ...body) {
  return h(
    "section",
    { class: "panel" },
    h(
      "div",
      { class: "panel-head" },
      h("div", null, h("h3", { text: title }), sub ? h("div", { class: "sub", text: sub }) : null),
      actions && actions.length ? h("div", { class: "actions" }, actions) : null,
    ),
    ...body,
  );
}

export function meter(percent, level) {
  const bar = h("span");
  bar.style.width = `${Math.max(0, Math.min(100, percent || 0))}%`;
  return h("div", { class: "meter", "data-level": level || "ok", role: "presentation" }, bar);
}

// Rows of a table; `columns` is [{ label, key | cell(row), num, data, hide }].
export function table(columns, rows, { stack = true, dim } = {}) {
  const head = h("tr", null, columns.map((c) => h("th", { scope: "col", text: c.label })));
  const body = rows.map((row) =>
    h(
      "tr",
      { class: dim && dim(row) ? "dim" : null },
      columns.map((c) => {
        const content = c.cell ? c.cell(row) : row[c.key];
        const cell = h("td", { class: [c.num ? "num" : "", c.data ? "data" : ""].join(" ").trim() || null, "data-label": c.label });
        append(cell, [content === null || content === undefined || content === "" ? "–" : content]);
        return cell;
      }),
    ),
  );
  return h("div", { class: "table-wrap" }, h("table", { class: stack ? "stack-table" : null }, h("thead", null, head), h("tbody", null, body)));
}

// Replace a node's children only when the data behind them changed, so that open logs,
// focused fields and text selections survive the refresh.
export function setIfChanged(node, data, build) {
  const signature = JSON.stringify(data);
  if (node._signature === signature) return false;
  node._signature = signature;
  node.replaceChildren(...[].concat(build()).filter((child) => child !== null && child !== undefined && child !== false));
  return true;
}

export function region(tag = "div", attrs) {
  return h(tag, attrs);
}

// ---------------------------------------------------------------- freshness
// A view head shows how old its data is. The age is measured from this browser's own
// receive time (plus the backend's reported age for the data it relays), never from a
// timestamp that depends on both clocks agreeing.

const freshNodes = new Set();

export function freshness(everyMs) {
  const node = h("span", { class: "freshness", "aria-live": "off" }, h("span", { class: "age", text: "Loading…" }));
  node._everyMs = everyMs;
  node._at = null;
  node._base = 0;
  freshNodes.add(node);
  return node;
}

export function markFresh(node, base = 0) {
  node._at = performance.now();
  node._base = base || 0;
  renderFresh(node);
}

export function markFailed(node) {
  node._failed = true;
  renderFresh(node);
}

export function clearFailed(node) {
  node._failed = false;
}

function renderFresh(node) {
  if (!node.isConnected && node._at !== null && !document.body.contains(node)) {
    freshNodes.delete(node);
    return;
  }
  const label = node.firstChild;
  if (node._at === null) return;
  const seconds = (performance.now() - node._at) / 1000 + node._base;
  const stale = node._failed || seconds * 1000 > Math.max(node._everyMs * 3, 4000);
  node.dataset.stale = stale ? "true" : "false";
  label.textContent = node._failed ? `Not updating · last data ${age(seconds)} old` : `Data ${age(seconds)} old`;
}

// A span whose text is an age that keeps counting between polls. `baseSeconds` is how old
// the thing was when the data was read (computed from the server's own clock, so the
// browser's clock never enters into it).
const liveNodes = new Set();

export function liveAge(baseSeconds, suffix = " ago") {
  const node = h("span", { class: "live-age" });
  node._base = typeof baseSeconds === "number" && Number.isFinite(baseSeconds) ? Math.max(0, baseSeconds) : null;
  node._at = performance.now();
  node._suffix = suffix;
  renderLive(node);
  if (node._base !== null) liveNodes.add(node);
  return node;
}

function renderLive(node) {
  if (node._base === null) {
    node.textContent = "–";
    return;
  }
  node.textContent = age(node._base + (performance.now() - node._at) / 1000) + node._suffix;
}

setInterval(() => {
  freshNodes.forEach(renderFresh);
  for (const node of liveNodes) {
    if (!document.body.contains(node)) liveNodes.delete(node);
    else renderLive(node);
  }
}, 1000);

// ---------------------------------------------------------------- charts

// A two-series time chart over the last `span` seconds. `points` are { t, a, b }: t in
// seconds before now (negative or zero), a and b numbers or null. `limit` draws ± lines.
export function lineChart({ width = 640, height = 180, points, labelA, labelB, limit, unit = "°", span = 60 }) {
  const pad = { left: 38, right: 10, top: 10, bottom: 22 };
  const values = points.flatMap((p) => [p.a, p.b]).filter((v) => typeof v === "number");
  const peak = Math.max(10, limit || 0, ...values.map((v) => Math.abs(v)));
  const bound = Math.ceil((peak * 1.1) / 5) * 5;
  const w = width - pad.left - pad.right;
  const hgt = height - pad.top - pad.bottom;
  const x = (t) => pad.left + ((span + t) / span) * w;
  const y = (v) => pad.top + ((bound - v) / (2 * bound)) * hgt;
  const root = svg("svg", { viewBox: `0 0 ${width} ${height}`, class: "chart", role: "img", "aria-label": `${labelA} and ${labelB} over the last ${span} seconds` });
  for (const mark of [bound, bound / 2, 0, -bound / 2, -bound]) {
    root.append(svg("line", { class: "grid-line", x1: pad.left, x2: width - pad.right, y1: y(mark), y2: y(mark) }));
    root.append(svg("text", { class: "axis-label", x: pad.left - 6, y: y(mark) + 4, "text-anchor": "end", text: `${mark}${unit}` }));
  }
  if (limit) {
    for (const sign of [1, -1]) root.append(svg("line", { class: "limit-line", x1: pad.left, x2: width - pad.right, y1: y(sign * limit), y2: y(sign * limit) }));
    root.append(svg("text", { class: "axis-label", x: width - pad.right, y: y(limit) - 4, "text-anchor": "end", text: `limit ±${limit}${unit}` }));
  }
  root.append(svg("text", { class: "axis-label", x: pad.left, y: height - 5, text: `−${span} s` }));
  root.append(svg("text", { class: "axis-label", x: width - pad.right, y: height - 5, "text-anchor": "end", text: "now" }));
  for (const [key, cls] of [
    ["a", "series-a"],
    ["b", "series-b"],
  ]) {
    let d = "";
    let pen = false;
    for (const p of points) {
      const v = p[key];
      if (typeof v !== "number") {
        pen = false;
        continue;
      }
      d += `${pen ? "L" : "M"}${x(p.t).toFixed(1)} ${y(v).toFixed(1)}`;
      pen = true;
    }
    if (d) root.append(svg("path", { class: cls, d }));
  }
  return root;
}

export function legend(items) {
  return h(
    "div",
    { class: "legend" },
    items.map((item) => {
      const swatch = h("span", { class: "swatch" });
      swatch.style.background = item.color;
      return h("span", null, swatch, item.label);
    }),
  );
}
