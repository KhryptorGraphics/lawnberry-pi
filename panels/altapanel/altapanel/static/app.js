(() => {
"use strict";

// All dynamic text (SSIDs, unit descriptions, log lines, backend messages) is
// untrusted and is only ever inserted as text nodes / textContent.

const REFRESH_MS = 5000;
const TABS = ["overview", "network", "halow", "imu", "services"];
const TAB_ROUTES = { network: "/api/network", halow: "/api/halow", imu: "/api/imu", services: "/api/services" };

const $ = (id) => document.getElementById(id);
const state = { overview: null, network: null, halow: null, imu: null, services: null };
let view = null;                 // null (undecided) | "login" | "app"
let currentTab = "overview";

// ---------------------------------------------------------------- helpers

function h(tag, attrs, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (typeof value === "boolean") node[key] = value;
    else node.setAttribute(key, value);
  }
  for (const child of children) {
    if (child !== null && child !== undefined && child !== false) node.append(child);
  }
  return node;
}

function setMsg(node, text, kind) {
  node.textContent = text || "";
  node.className = "msg " + (kind || "");
  node.hidden = !text;
}

// Rebuild a node's children only when the data behind them changed, so that
// buttons are not swapped out from under the user's finger every refresh.
function setIfChanged(node, data, build) {
  const signature = JSON.stringify(data);
  if (node._signature === signature) return;
  node._signature = signature;
  node.replaceChildren(...build().filter((child) => child !== null && child !== undefined));
}

// Keep one persistent card per item (so open logs survive refreshes), in order.
function syncCards(container, items, keyOf, create, update) {
  const existing = new Map();
  for (const card of container.children) existing.set(card.dataset.key, card);
  let previous = null;
  for (const item of items) {
    const key = keyOf(item);
    let card = existing.get(key);
    if (card) existing.delete(key);
    else {
      card = create(item);
      card.dataset.key = key;
    }
    const wanted = previous ? previous.nextSibling : container.firstChild;
    if (card !== wanted) container.insertBefore(card, wanted);
    update(card, item);
    previous = card;
  }
  for (const card of existing.values()) card.remove();
}

function safely(render) {
  try {
    render();
  } catch (err) {
    console.error(err);
  }
}

function toast(text, kind) {
  const node = h("div", { class: "toast " + (kind || ""), text, role: kind === "error" ? "alert" : "status" });
  node.addEventListener("click", () => node.remove());
  $("toasts").append(node);
  setTimeout(() => node.remove(), kind === "error" ? 15000 : 5000);
}

function badge(text, kind) {
  return h("span", { class: "badge " + (kind || ""), text });
}

function field(label, control, help, id) {
  return h("div", { class: "field" },
    h("label", { for: id, text: label }),
    control,
    help ? h("p", { class: "help", text: help }) : null);
}

let uniqueId = 0;
const nextId = () => `f${++uniqueId}`;

function passwordInput(attrs) {
  const input = h("input", { type: "password", autocomplete: "off", autocapitalize: "none", spellcheck: "false", ...attrs });
  const toggle = h("button", { type: "button", class: "small", text: "Show" });
  toggle.addEventListener("click", () => {
    const reveal = input.type === "password";
    input.type = reveal ? "text" : "password";
    toggle.textContent = reveal ? "Hide" : "Show";
  });
  return { input, row: h("div", { class: "inline" }, input, toggle) };
}

function facts(pairs) {
  const list = h("dl", { class: "facts" });
  for (const [name, value] of pairs) {
    if (value === null || value === undefined || value === "") continue;
    list.append(h("dt", { text: name }), value instanceof Node ? h("dd", null, value) : h("dd", { text: String(value) }));
  }
  return list;
}

function table(headings, rows) {
  return h("div", { class: "table-scroll" }, h("table", null,
    h("thead", null, h("tr", null, ...headings.map((t) => h("th", { text: t })))),
    h("tbody", null, ...rows.map((cells) => h("tr", null, ...cells.map((cell) =>
      cell instanceof Node ? h("td", null, cell) : h("td", { text: cell === null || cell === undefined ? "" : String(cell) })))))));
}

function bar(fraction, kind) {
  const fill = h("span", { class: "fill " + (kind || "") });
  fill.style.width = `${Math.max(0, Math.min(1, fraction)) * 100}%`;   // CSSOM: allowed by the CSP
  return h("span", { class: "bar" }, fill);
}

function meter(percent, text, warnAt, errorAt) {
  if (percent === null || percent === undefined) return text || "";
  const kind = percent >= errorAt ? "weak" : percent >= warnAt ? "fair" : "good";
  return h("span", { class: "meter" }, h("span", { text: text || `${percent.toFixed(1)} %` }), bar(percent / 100, kind));
}

function card(title, ...children) {
  return h("div", { class: "card" }, h("div", { class: "card-head" }, h("h3", { text: title })), ...children);
}

function fmtDuration(seconds) {
  if (seconds === null || seconds === undefined) return "";
  seconds = Math.max(0, Math.round(seconds));
  const days = Math.floor(seconds / 86400);
  const hours = Math.floor((seconds % 86400) / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  if (days) return `${days} d ${hours} h`;
  if (hours) return `${hours} h ${String(minutes).padStart(2, "0")} min`;
  return minutes ? `${minutes} min` : `${seconds} s`;
}

function fmtTime(value) {
  if (value === null || value === undefined || value === "") return "";
  const date = typeof value === "number" ? new Date(value * 1000) : new Date(value);
  return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString();
}

function fmtBytes(bytes) {
  if (bytes === null || bytes === undefined) return "";
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value.toFixed(unit ? 1 : 0)} ${units[unit]}`;
}

function unitBadge(unit) {
  if (!unit.installed) return badge("not installed");
  const kind = unit.state === "active" ? "ok" : unit.state === "failed" ? "error" : unit.state === "activating" || unit.state === "deactivating" ? "warn" : "";
  return badge(unit.sub_state && unit.sub_state !== unit.state ? `${unit.state} (${unit.sub_state})` : unit.state, kind);
}

// ---------------------------------------------------------------- API

class ApiError extends Error {
  constructor(message, status, data) {
    super(message);
    this.status = status;        // 0: the panel could not be reached
    this.data = data || {};
  }
}

async function api(method, path, body, timeoutMs = method === "GET" ? 20000 : 150000) {
  const options = { method, credentials: "same-origin", cache: "no-store", headers: {} };
  if (method === "POST") {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body || {});
  }
  const controller = new AbortController();
  options.signal = controller.signal;
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  let response;
  let data = null;
  try {
    response = await fetch(path, options);
    data = await response.json().catch(() => null);
  } catch (err) {
    throw new ApiError("The panel cannot be reached.", 0);
  } finally {
    clearTimeout(timer);
  }
  if (response.status === 401 && path !== "/api/login") {
    showLogin(view === "app" ? "Your session has ended. Sign in again." : "");
    throw new ApiError("Sign in required.", 401);
  }
  if (!response.ok) {
    throw new ApiError((data && data.error) || `Request failed (HTTP ${response.status}).`, response.status, data);
  }
  return data;
}

// A POST that interrupts halow0 is refused (409, own_link) when this browser
// uses halow0; ask once and resend with the confirmation.
async function guardedPost(path, body) {
  try {
    return await api("POST", path, body);
  } catch (err) {
    if (err.status === 409 && err.data.own_link && window.confirm(`${err.message}\n\nContinue anyway?`)) {
      return api("POST", path, { ...body, confirm_own_link: true });
    }
    throw err;
  }
}

// ---------------------------------------------------------------- views

function showLogin(message) {
  if (view !== "login") {
    view = "login";
    for (const key of Object.keys(state)) state[key] = null;
    halowUi = null;
    imuUi = null;
    stopImu();
    imuChart.rows = [];
    imuChart.seq = 0;
    for (const id of ["overview-status", "overview-cards", "overview-interfaces", "overview-routes", "network-cards", "network-routes",
      "halow-cards", "imu-cards", "services", "toasts"]) {
      $(id).replaceChildren();
      delete $(id)._signature;
    }
    $("app").hidden = true;
    $("login").hidden = false;
    $("login-password").value = "";
    $("login-password").focus();
  }
  setMsg($("login-error"), message, "error");
}

function showApp() {
  if (view === "app") return;
  view = "app";
  $("login").hidden = true;
  $("app").hidden = false;
}

function selectTab(name) {
  if (!TABS.includes(name)) name = "overview";
  currentTab = name;
  for (const tab of TABS) $("tab-" + tab).hidden = tab !== name;
  for (const button of $("tabs").children) button.classList.toggle("active", button.dataset.tab === name);
  if (location.hash !== "#" + name) history.replaceState(null, "", "#" + name);
  if (name !== "imu") stopImu();
  if (view === "app") {
    if (name === "imu") startImu();
    else loadTab(name);
  }
}

// ---------------------------------------------------------------- refresh

let refreshing = false;
const tabLoading = {};

async function refresh() {
  if (refreshing) return;
  refreshing = true;
  try {
    state.overview = await api("GET", "/api/overview", null, 15000);
  } catch (err) {
    if (err.status !== 401) {
      if (view === null) showApp();
      $("offline").textContent = err.status === 0 ? "Connection lost, retrying…" : err.message;
      $("offline").hidden = false;
    }
    return;
  } finally {
    refreshing = false;
  }
  if (view === "login") return;  // signed out while the request was in flight
  showApp();
  $("offline").hidden = true;
  $("hostname").textContent = state.overview.hostname || "";
  document.title = state.overview.hostname ? `altapanel · ${state.overview.hostname}` : "altapanel";
  safely(renderOverview);
  if (currentTab === "imu") startImu();
  else if (currentTab !== "overview") loadTab(currentTab);
}

const RENDERERS = {};
const ERROR_BOXES = { network: "network-error", halow: "halow-error", imu: "imu-error", services: "services-error" };

async function loadTab(name, path) {
  const route = path || TAB_ROUTES[name];
  if (!route || tabLoading[name]) return;
  tabLoading[name] = true;
  try {
    state[name] = await api(path ? "POST" : "GET", route);
    setMsg($(ERROR_BOXES[name]), "");
    safely(RENDERERS[name]);
  } catch (err) {
    if (err.status !== 0 && err.status !== 401) setMsg($(ERROR_BOXES[name]), err.message, "error");
  } finally {
    tabLoading[name] = false;
  }
}

// ---------------------------------------------------------------- overview

const LEVEL_TEXT = { ok: "OK", warn: "attention", error: "problem" };

function probeCell(probe) {
  if (!probe) return h("span", { class: "muted", text: "…" });
  const via = probe.interface ? h("span", { class: "muted", text: ` via ${probe.interface}` }) : null;
  if (probe.self) return h("span", null, badge(probe.ok ? "this machine" : "down", probe.ok ? "ok" : "error"), via, probe.error ? ` ${probe.error}` : "");
  if (probe.ok === null) return h("span", null, badge("not known"), " ", h("span", { class: "muted", text: probe.error || "" }));
  if (!probe.ok) return h("span", null, badge(probe.error && probe.error.startsWith("down") ? "down" : "unreachable", "error"), via, " ",
    h("span", { class: "muted", text: probe.error || "" }));
  return h("span", null, badge(`${probe.rtt_ms === null ? "?" : probe.rtt_ms.toFixed(1)} ms`, probe.loss_pct ? "warn" : "ok"), via,
    probe.loss_pct ? ` ${probe.loss_pct} % loss` : "");
}

function devicesCard(devices) {
  const when = devices.measured_at ? `Measured ${fmtTime(devices.measured_at)} from this Alta${devices.measuring ? "; refreshing…" : ""}.` : "Measuring…";
  return card("Devices",
    h("div", { class: "devices" }, ...devices.machines.map((m) => h("div", { class: "device" },
      h("div", null, h("div", { class: "strong", text: m.label }), h("div", { class: "muted", text: m.role }),
        m.self ? h("span", { class: "muted", text: "this panel" })
          : h("a", { href: m.panel, target: "_blank", rel: "noopener", text: m.panel.replace(/^http:\/\//, "").replace(/\/$/, "") })),
      h("div", null, h("div", { class: "label", text: "LAN" }), h("code", { text: m.lan + (m.lan_alt ? ` / ${m.lan_alt}` : "") }), " ", probeCell(m.lan_probe)),
      h("div", null, h("div", { class: "label", text: "HaLow" }), h("code", { text: m.halow || "" }), " ", probeCell(m.halow_probe))))),
    h("p", { class: "help", text: `${when} Latency is the average of 3 pings. Every ping is bound to its interface (ping -I): LAN pings ` +
      "to the interface on the house network, HaLow pings to halow0. A link that is down is reported down and not pinged, so one link " +
      "never stands in for another." }),
    devices.error ? h("p", { class: "msg error", text: devices.error }) : null);
}

function renderOverview() {
  const o = state.overview;
  const memory = o.memory || {};
  const disk = (o.disks || [])[0];
  const active = o.services.filter((u) => u.installed);
  const failed = active.filter((u) => u.state === "failed");
  const env = (o.imu && o.imu.env) || {};
  setIfChanged($("overview-status"), [o.subsystems, o.devices], () => [
    h("div", { class: "card span-all" }, h("div", { class: "card-head" }, h("h3", { text: "Subsystems" })),
      h("ul", { class: "rows" }, ...o.subsystems.map((item) => h("li", null,
        h("span", { class: "strong subsystem", text: item.name }), badge(LEVEL_TEXT[item.level], item.level),
        h("span", { class: "grow", text: item.reason }),
        item.tab !== "overview" ? h("button", { type: "button", class: "small", text: "Open", onclick: () => selectTab(item.tab) }) : null)))),
    h("div", { class: "span-all" }, devicesCard(o.devices)),
  ]);
  setIfChanged($("overview-cards"), [o.model, o.os, o.kernel, Math.floor((o.uptime_s || 0) / 60), o.load, o.cpu_percent,
    o.cpu_clusters, o.temperatures, memory, disk, env, active.map((u) => [u.unit, u.state])], () => [
    card("System", facts([
      ["Model", o.model],
      ["OS", o.os],
      ["Kernel", o.kernel],
      ["Uptime", fmtDuration(o.uptime_s)],
      ["Load", o.load.length ? o.load.map((v) => v.toFixed(2)).join(" / ") : ""],
      ["CPU", meter(o.cpu_percent, o.cpu_percent === null ? "" : `${o.cpu_percent.toFixed(0)} % of ${o.cpus} cores`, 70, 90)],
      ["Clock", o.cpu_clusters.map((c) => `${c.mhz} MHz (CPU ${c.cpus.join(",")})`).join(", ")],
    ])),
    card("Health", facts([
      ...o.temperatures.map((t) => [t.name, meter(t.celsius, `${t.celsius.toFixed(1)} °C`, 70, 85)]),
      ["Memory", memory.total ? meter(memory.used_percent, `${fmtBytes(memory.total - memory.available)} of ${fmtBytes(memory.total)}`, 80, 95) : ""],
      ["Swap", memory.swap_total ? `${fmtBytes(memory.swap_used)} of ${fmtBytes(memory.swap_total)}` : ""],
      ["Disk /", disk ? meter(disk.used_percent, `${fmtBytes(disk.used)} used, ${fmtBytes(disk.free)} free`, 80, 95) : ""],
      ["Air pressure", env.pressure_hpa === undefined ? "" : `${env.pressure_hpa.toFixed(1)} hPa`],
      ["Humidity", env.humidity_pct === undefined ? "" : `${env.humidity_pct.toFixed(1)} % RH`],
    ])),
    card("Key services",
      h("p", { class: "muted", text: `${active.filter((u) => u.state === "active").length} of ${active.length} installed units active` +
        (failed.length ? `, ${failed.length} failed` : "") + ". All units are on the Services tab." }),
      h("ul", { class: "rows" }, ...o.services.map((u) => h("li", null,
        h("span", { class: "grow", text: u.unit }), unitBadge(u))))),
  ]);
  setIfChanged($("overview-interfaces"), [o.interfaces, o.routes, o.via], () => [interfaceTable(o.interfaces, o.routes, o.via)]);
  setIfChanged($("overview-routes"), o.routes, () => [routesTable(o.routes)]);
}

function interfaceTable(interfaces, routes, via) {
  if (!interfaces.length) return h("p", { class: "muted", text: "No interfaces." });
  return table(["Interface", "Kind", "State", "IPv4", "Default route"], interfaces.map((i) => {
    const route = routes.find((r) => r.device === i.name);
    return [h("span", null, i.name, " ", i.name === via ? badge("this browser", "ok") : null), i.kind,
      badge(i.state, i.state === "up" ? "ok" : i.state === "down" ? "" : "warn"),
      i.ipv4.join(", "), route ? `metric ${route.metric}` : ""];
  }));
}

function routesTable(routes) {
  if (!routes.length) return h("p", { class: "muted", text: "No default route: this board has no way out of its local networks." });
  return table(["Interface", "Gateway", "Metric", "Source address", "Origin"], routes.map((route, index) => [
    h("span", null, route.device, " ", index === 0 ? badge("preferred", "ok") : null),
    route.gateway || "on-link", String(route.metric), route.source, route.protocol]));
}

// ---------------------------------------------------------------- network

function createNetCard() {
  const node = h("div", { class: "card" });
  node._s = { head: h("div", { class: "card-head" }), body: h("div") };
  node.append(node._s.head, node._s.body);
  return node;
}

function updateNetCard(node, i) {
  const n = state.network;
  const route = n.routes.find((r) => r.device === i.name);
  const wifi = i.wifi;
  setIfChanged(node._s.head, [i.name, i.kind, i.state, n.via === i.name], () => [
    h("h3", { text: i.name }), badge(i.kind === "halow" ? "Wi-Fi HaLow" : i.kind), n.via === i.name ? badge("this browser", "ok") : null,
    badge(i.state, i.state === "up" ? "ok" : i.state === "down" ? "" : "warn"),
  ]);
  setIfChanged(node._s.body, [i, route, n.routes[0] === route], () => [
    i.kind === "halow" ? h("p", { class: "muted", text: "Managed by the HaLow client; see the HaLow client tab." }) : null,
    facts([
      ["Wi-Fi", wifi ? (wifi.connected ? `“${wifi.ssid}”` : "not connected") : ""],
      ["Signal", wifi && wifi.signal_dbm !== null ? `${wifi.signal_dbm} dBm` : ""],
      ["Frequency", wifi && wifi.freq_mhz !== null ? `${wifi.freq_mhz} MHz` : ""],
      ["Access point", wifi ? wifi.bssid : ""],
      ["Bit rate", wifi ? [wifi.tx_bitrate && `tx ${wifi.tx_bitrate}`, wifi.rx_bitrate && `rx ${wifi.rx_bitrate}`].filter(Boolean).join(", ") : ""],
      ["IPv4", i.ipv4.join(", ")],
      ["IPv6", i.ipv6.join(", ")],
      ["Default route", route ? `metric ${route.metric} via ${route.gateway || "on-link"}${n.routes[0] === route ? " (preferred)" : ""}` : ""],
      ["networkd", i.networkd ? `${i.networkd.setup} (${i.networkd.operational})` : ""],
      ["MAC", i.mac],
      ["Driver", i.driver],
      ["MTU", i.mtu],
    ]),
  ]);
}

RENDERERS.network = () => {
  const n = state.network;
  syncCards($("network-cards"), n.interfaces, (i) => i.name, createNetCard, updateNetCard);
  setIfChanged($("network-routes"), n.routes, () => [routesTable(n.routes)]);
  const policy = n.policy;
  setIfChanged($("network-policy"), policy, () => [
    table(["Priority", "From", "Table"], policy.rules.map((r) => [String(r.priority), r.from, r.table])),
    ...Object.entries(policy.tables).map(([name, routes]) => h("div", null,
      h("h4", { text: `Table ${name}` }),
      routes.length ? table(["Destination", "Gateway", "Interface", "Source"], routes.map((r) => [r.destination, r.gateway || "on-link", r.device, r.source]))
        : h("p", { class: "msg error", text: "This table is empty: traffic from its source address falls back to the main table." }))),
    h("p", { class: "help", text: "Traffic sent from the HaLow address leaves through halow0 even though another interface has the preferred default route." }),
  ]);
};

// ---------------------------------------------------------------- HaLow

let halowUi = null;

// Resolves to null on success, else to the error message (already toasted
// unless `quiet`, for callers that show it next to a form).
async function halowAction(path, body, button, done, quiet) {
  if (button) button.disabled = true;
  try {
    const result = await guardedPost(path, body);
    if (!quiet) toast(result.message || "Done.", "ok");
    if (done) done(result);
    return null;
  } catch (err) {
    if (err.status !== 401 && !quiet) toast(err.message, "error");
    return err.status === 401 ? "" : err.message;
  } finally {
    if (button) button.disabled = false;
    loadTab("halow");
  }
}

function buildHalow() {
  const u = {};
  u.statusBadge = h("span");
  u.statusFacts = h("div");
  u.statusNote = h("p", { class: "msg", hidden: true });
  const status = card("Link", u.statusNote, u.statusFacts);
  status.querySelector(".card-head").append(u.statusBadge);

  u.reconnectBtn = h("button", { type: "button", class: "primary", text: "Reconnect",
    onclick: (e) => halowAction("/api/halow/reconnect", {}, e.target) });
  u.restartBtn = h("button", { type: "button", text: "Restart client", onclick: (e) => {
    if (!window.confirm("Restart halow-client.service? The HaLow link drops for a few seconds.")) return;
    halowAction("/api/halow/restart", {}, e.target);
  } });
  u.actionNote = h("p", { class: "help" });
  const actions = card("Actions", h("p", { class: "help", text: "Reconnect asks the supplicant to reassociate with the access point. " +
    "Restart client restarts the supplicant service. The watchdog reconnects on its own after dropouts." }),
  h("div", { class: "actions" }, u.reconnectBtn, u.restartBtn), u.actionNote);

  const ids = { ssid: nextId(), pass: nextId(), country: nextId(), metric: nextId() };
  u.ssid = h("input", { type: "text", id: ids.ssid, maxlength: 32, required: true, autocomplete: "off", autocapitalize: "none", spellcheck: "false" });
  const pass = passwordInput({ id: ids.pass, minlength: 8, maxlength: 63 });
  u.pass = pass.input;
  u.country = h("select", { id: ids.country });
  u.dhcp = h("input", { type: "checkbox" });
  u.metric = h("input", { type: "number", id: ids.metric, step: 1 });
  u.metricHelp = h("p", { class: "help" });
  u.save = h("button", { type: "submit", class: "primary", text: "Save and apply" });
  u.formMsg = h("p", { class: "msg", hidden: true });
  u.fieldset = h("fieldset", null,
    field("Network name (SSID)", u.ssid, null, ids.ssid),
    field("Passphrase (WPA3-SAE)", pass.row, "Leave blank to keep the stored passphrase.", ids.pass),
    field("Country", u.country, "Must match the access point; it selects the sub-1 GHz channel plan.", ids.country),
    h("div", { class: "field check" }, h("label", null, u.dhcp, "Get an IPv4 address by DHCP (off: link only)")),
    h("div", { class: "field" }, h("label", { for: ids.metric, text: "Route metric" }), u.metric, u.metricHelp),
    h("div", { class: "actions" }, u.save,
      h("button", { type: "button", text: "Reset", onclick: () => { fillHalow(); setMsg(u.formMsg, ""); } })));
  u.form = h("form", { novalidate: "" }, u.fieldset);
  u.dirty = false;
  u.form.addEventListener("input", () => { u.dirty = true; });
  u.form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const values = {
      ssid: u.ssid.value, passphrase: u.pass.value === "" ? null : u.pass.value, country: u.country.value,
      dhcp: u.dhcp.checked, route_metric: u.metric.value.trim() === "" ? null : Number(u.metric.value),
    };
    if (!window.confirm("Apply these settings? The HaLow client restarts and the link drops for a few seconds.")) return;
    u.fieldset.disabled = true;
    setMsg(u.formMsg, "Applying…", "progress");
    const error = await halowAction("/api/halow/settings", { values }, null, (result) => {
      u.dirty = false;
      u.pass.value = "";
      setMsg(u.formMsg, result.message || "Applied.", "ok");
    }, true);
    if (error !== null) setMsg(u.formMsg, error, "error");
    u.fieldset.disabled = false;
  });
  u.settingsNote = h("p", { class: "msg", hidden: true });
  const settings = card("Settings", u.settingsNote, u.form, u.formMsg);

  u.radioBadge = h("span");
  u.radioFacts = h("div");
  u.mcs = h("div");
  const radio = card("Radio", u.radioFacts, h("h4", { text: "TX MCS (frames sent per modulation and coding scheme)" }), u.mcs,
    h("p", { class: "help", text: "From morse_cli stats/channel and wpa_cli_s1g signal_poll. The 5 GHz figures nl80211 (iw) reports " +
      "for the Morse driver are placeholders and are not shown. Counters run since the driver was loaded." }));
  radio.querySelector(".card-head").append(u.radioBadge);

  u.watchdogFacts = h("div");
  u.watchdogLog = h("pre", { class: "log" });
  const watchdog = card("Watchdog", u.watchdogFacts,
    h("h4", { text: "Escalations and link changes (newest first)" }), u.watchdogLog,
    h("p", { class: "help", text: "Escalation ladder: reassociate after 60 s without association, restart halow-client after 90 s, " +
      "reload the Morse driver after 135 s (backing off between reloads)." }));

  u.units = h("div");
  u.log = h("pre", { class: "log" });
  const service = card("Service", u.units, h("h4", { text: "Recent log (halow-client, halow-watchdog)" }), u.log);

  $("halow-cards").replaceChildren(status, radio, actions, watchdog, settings, service);
  return u;
}

function fillHalow() {
  const u = halowUi;
  const s = state.halow.settings || { ssid: "", passphrase_set: false, country: "US", dhcp: true, route_metric: 700 };
  u.ssid.value = s.ssid;
  u.pass.value = "";
  u.pass.placeholder = s.passphrase_set ? "unchanged" : "";
  const countries = [...state.halow.countries];
  if (s.country && !countries.includes(s.country)) countries.push(s.country);
  u.country.replaceChildren(...countries.map((c) => h("option", { value: c, text: c })));
  u.country.value = s.country || "US";
  u.dhcp.checked = s.dhcp;
  u.metric.value = s.route_metric === null ? "" : String(s.route_metric);
  u.dirty = false;
}

RENDERERS.halow = () => {
  const d = state.halow;
  if (!halowUi) {
    halowUi = buildHalow();
    fillHalow();
  }
  const u = halowUi;
  const s = d.state;
  setMsg($("halow-error"), d.error || d.settings_error, "error");
  setMsg($("halow-setup"), d.setup ? "" : "The HaLow client is not set up yet: /run/halow-client/state.json does not exist " +
    "(halow-watchdog.service has not run). This tab fills in as soon as it publishes its state.", "");

  let statusBadge = ["no data", ""];
  if (s) {
    if (s.stale) statusBadge = ["no update", "warn"];
    else if (s.associated) statusBadge = ["associated", "ok"];
    else statusBadge = [s.driver_loaded === false ? "driver not loaded" : "not associated", "error"];
  }
  setIfChanged(u.statusBadge, statusBadge, () => [badge(...statusBadge)]);
  setMsg(u.statusNote, s && s.stale ? `The watchdog has not updated its state for ${fmtDuration(s.age_s)}; the values below may be out of date.` :
    !d.interface_present ? `The ${d.interface} interface does not exist right now.` : "", s && s.stale ? "error" : "");
  const yes = (v) => (v === true ? "yes" : v === false ? "no" : "unknown");
  const net = d.settings || {};
  const spare = s && s.ssid && s.ssid === net.fallback_ssid && s.ssid !== net.ssid;
  setIfChanged(u.statusFacts, s ? [s, Math.floor((s.duration_s || 0) / 10), d.interface_present] : null, () => [s ? facts([
    ["Interface", `${s.interface || d.interface}${d.interface_present ? "" : " (absent)"}`],
    ["Driver loaded", yes(s.driver_loaded)],
    ["Associated", yes(s.associated)],
    ["SSID", spare ? `${s.ssid} (fallback while ${net.ssid} is off the air)` : s.ssid],
    ["Access point", s.bssid],
    ["Signal (watchdog)", s.signal_dbm === null ? "" : `${s.signal_dbm} dBm`],
    ["Frequency", s.freq_mhz === null ? "" : `${s.freq_mhz} MHz`],
    ["IPv4", s.ipv4],
    ["Gateway reachable", yes(s.gateway_reachable)],
    [s.associated ? "Connected for" : "Down for", fmtDuration(s.duration_s)],
    ["Reconnects", s.reconnects],
    ["Driver reloads", s.driver_reloads],
    ["Last event", s.last_event],
    ["State updated", s.updated ? `${fmtTime(s.updated)} (${fmtDuration(s.age_s)} ago)` : ""],
  ]) : h("p", { class: "muted", text: "No link state published." })]);

  renderRadio(u, d);

  u.reconnectBtn.disabled = d.busy || !d.can_reconnect;
  u.restartBtn.disabled = d.busy;
  u.actionNote.textContent = [!d.can_reconnect ? "Reconnect needs wpa_cli_s1g, which is not installed." : "",
    d.via_halow ? "You reach this panel through halow0: these actions interrupt your own connection." : ""].filter(Boolean).join(" ");

  setMsg(u.settingsNote, !d.can_apply ? "Settings cannot be applied: /usr/local/sbin/halow-client-apply is not installed." :
    d.settings ? "" : "No settings stored yet (/etc/halow-client/settings.json).", !d.can_apply ? "error" : "");
  u.fieldset.disabled = !d.can_apply || d.busy;
  u.metric.min = String(d.min_route_metric);
  u.metricHelp.textContent = `Default route priority of halow0. At least ${d.min_route_metric}, so eth0 (100) and the Wi-Fi dongle (600) stay preferred.`;
  if (!u.dirty && !u.form.contains(document.activeElement)) fillHalow();

  setIfChanged(u.units, d.units, () => d.units.map((unit) => h("div", { class: "unit" },
    h("div", { class: "unit-head" }, h("span", { class: "grow strong", text: unit.unit }), unitBadge(unit)),
    h("p", { class: "help", text: [unit.since ? `since ${fmtTime(unit.since)}` : "",
      unit.restarts ? `${unit.restarts} automatic restarts` : "",
      unit.result && unit.result !== "success" ? `last result: ${unit.result}` : ""].filter(Boolean).join(" · ") }))));
  u.log.textContent = d.log.length ? d.log.join("\n") : "(no log lines)";
};

function dbm(value) {
  return value === null || value === undefined ? "n/a" : `${value} dBm`;
}

function renderRadio(u, d) {
  const r = d.radio;
  const w = d.watchdog;
  const s = d.state || {};
  let level = ["n/a", ""];
  if (r && r.snr_db !== null) level = r.snr_db >= 20 ? [`SNR ${r.snr_db} dB`, "ok"] : r.snr_db >= 10 ? [`SNR ${r.snr_db} dB`, "warn"] : [`SNR ${r.snr_db} dB`, "error"];
  setIfChanged(u.radioBadge, level, () => [badge(...level)]);
  setIfChanged(u.radioFacts, r, () => [r ? facts([
    ["RSSI / average", `${dbm(r.rssi_dbm)} / ${dbm(r.avg_rssi_dbm)}`],
    ["Noise floor", dbm(r.noise_dbm)],
    ["SNR", r.snr_db === null ? "n/a" : `${r.snr_db} dB`],
    ["Received power", dbm(r.rx_power_dbm)],
    ["Channel", r.frequency_mhz === null ? "n/a" : `${r.frequency_mhz} MHz, ${r.bandwidth_mhz} MHz wide, primary ${r.primary_bandwidth_mhz} MHz (index ${r.primary_channel_index})`],
    ["TX success", r.tx_success_pct === null ? "n/a" : `${r.tx_success_pct} % (ACK ok ${r.tx_ack_valid}, ACK timeout ${r.tx_ack_timeout})`],
    ["RX FCS failures", r.rx_fcs_fail_pct === null ? "n/a" : `${r.rx_fcs_fail_pct} % of ${r.rx_total} frames`],
    ["Beacons received / lost", r.beacons_rx === null ? "n/a" : `${r.beacons_rx} / ${r.beacon_loss}`],
    ["Narrowband interference", dbm(r.interference_dbm)],
    ["Radio chip temperature", r.chip_temp_c === null ? "n/a" : `${r.chip_temp_c} °C`],
    ["Errors", r.errors.join("; ")],
  ]) : h("p", { class: "muted", text: "halow0 is absent: no radio figures." })]);
  const counts = r ? (r.tx_mcs_recent && r.tx_mcs_recent.some((v) => v) ? r.tx_mcs_recent : r.tx_mcs) : [];
  const recent = r && counts === r.tx_mcs_recent;
  setIfChanged(u.mcs, [counts, recent], () => {
    const total = counts.reduce((a, b) => a + b, 0);
    if (!total) return [h("p", { class: "muted", text: "n/a" })];
    const top = counts.indexOf(Math.max(...counts));
    return [h("p", { class: "help", text: `${recent ? `Last ${r.tx_mcs_recent_s} s` : "Since driver load"}: ${total} frames, most at MCS ${top}.` }),
      ...counts.map((count, mcs) => (count ? h("div", { class: "mcs-row" }, h("span", { text: `MCS ${mcs}` }), bar(count / total, mcs === top ? "good" : ""),
        h("span", { class: "muted", text: `${(100 * count / total).toFixed(1)} %` })) : null)).filter(Boolean)];
  });
  setIfChanged(u.watchdogFacts, [s.reconnects, s.driver_reloads, w && w.counts], () => [facts([
    ["Reconnects (state.json)", s.reconnects],
    ["Driver reloads (state.json)", s.driver_reloads],
    ["In the journal", w ? `${w.counts.reassociate} reassociate, ${w.counts["client restart"]} client restarts, ${w.counts["driver reload"]} driver reloads` : ""],
  ])]);
  u.watchdogLog.textContent = w && w.lines.length ? w.lines.join("\n") : "(no escalations in the journal)";
}

// ---------------------------------------------------------------- IMU

let imuUi = null;
const IMU_SAMPLES_MS = 400;      // chart data: ~2.5 requests per second
const IMU_STATUS_MS = 1000;      // everything else
const CHART_RATE_HZ = 25;        // points per second on the charts
const imuChart = { rows: [], seq: 0, window: 30 };
let imuTimers = { samples: null, status: null };

function axes(values, unit, digits) {
  return values ? `x ${values[0].toFixed(digits)} · y ${values[1].toFixed(digits)} · z ${values[2].toFixed(digits)} ${unit}` : "";
}

function num(value, digits, unit) {
  return value === null || value === undefined ? "n/a" : `${Number(value).toFixed(digits)} ${unit}`;
}

function imuActive() {
  return view === "app" && currentTab === "imu" && !document.hidden;
}

function stopImu() {
  clearTimeout(imuTimers.samples);
  clearTimeout(imuTimers.status);
  imuTimers = { samples: null, status: null };
}

function startImu() {
  if (imuTimers.samples === null) imuSamplesLoop();
  if (imuTimers.status === null) imuStatusLoop();
}

async function imuStatusLoop() {
  imuTimers.status = 0;
  await loadTab("imu");
  if (imuActive()) imuTimers.status = setTimeout(imuStatusLoop, IMU_STATUS_MS);
  else imuTimers.status = null;
}

async function imuSamplesLoop() {
  imuTimers.samples = 0;
  try {
    const data = await api("GET", `/api/imu/samples?since=${imuChart.seq}&rate=${CHART_RATE_HZ}&window=60`, null, 8000);
    if (data.seq < imuChart.seq) imuChart.rows = [];          // the sampler restarted (new rate)
    imuChart.seq = data.seq;
    imuChart.rows.push(...data.rows);
    const last = imuChart.rows.length ? imuChart.rows[imuChart.rows.length - 1][0] : 0;
    let drop = 0;
    while (drop < imuChart.rows.length && imuChart.rows[drop][0] < last - 60) drop += 1;
    if (drop) imuChart.rows.splice(0, drop);
    if (imuUi) safely(drawImuCharts);
  } catch (err) {
    // the status loop reports errors
  }
  if (imuActive()) imuTimers.samples = setTimeout(imuSamplesLoop, IMU_SAMPLES_MS);
  else imuTimers.samples = null;
}

// ---- canvas charts (drawn with the CSSOM/canvas API; nothing is parsed as HTML)

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function prepareCanvas(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.font = "11px system-ui, sans-serif";
  return { ctx, width, height };
}

function niceStep(span) {
  const raw = span / 4;
  const power = Math.pow(10, Math.floor(Math.log10(raw)));
  const unit = raw / power;
  return (unit < 1.5 ? 1 : unit < 3.5 ? 2 : unit < 7.5 ? 5 : 10) * power;
}

// series: [{ values: [[x, y]...], color }]
function plot(canvas, series, opts) {
  const { ctx, width, height } = prepareCanvas(canvas);
  const left = 46, right = 8, top = 8, bottom = 20;
  const plotW = width - left - right, plotH = height - top - bottom;
  let ymin = Infinity, ymax = -Infinity;
  for (const s of series) for (const [, y] of s.values) if (y !== null) { ymin = Math.min(ymin, y); ymax = Math.max(ymax, y); }
  if (!Number.isFinite(ymin)) { ymin = -1; ymax = 1; }
  if (opts.zero) { ymin = Math.min(ymin, 0); ymax = Math.max(ymax, 0); }
  const pad = Math.max((ymax - ymin) * 0.08, opts.minSpan || 0.01);
  ymin = opts.zero && ymin >= 0 ? 0 : ymin - pad;
  ymax += pad;
  const step = niceStep(ymax - ymin);
  const xOf = (x) => left + (x - opts.xmin) / (opts.xmax - opts.xmin) * plotW;
  const yOf = (y) => top + (ymax - y) / (ymax - ymin) * plotH;
  ctx.strokeStyle = cssVar("--border");
  ctx.fillStyle = cssVar("--muted");
  ctx.lineWidth = 1;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const digits = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  for (let y = Math.ceil(ymin / step) * step; y <= ymax; y += step) {
    ctx.beginPath(); ctx.moveTo(left, yOf(y)); ctx.lineTo(width - right, yOf(y)); ctx.stroke();
    ctx.fillText(y.toFixed(digits), left - 4, yOf(y));
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const tick of opts.xticks) {
    ctx.beginPath(); ctx.moveTo(xOf(tick.x), top); ctx.lineTo(xOf(tick.x), top + plotH); ctx.stroke();
    ctx.fillText(tick.label, Math.min(Math.max(xOf(tick.x), left + 12), width - right - 12), top + plotH + 4);
  }
  ctx.save();
  ctx.beginPath(); ctx.rect(left, top, plotW, plotH); ctx.clip();
  ctx.lineWidth = 1.4;
  for (const s of series) {
    ctx.strokeStyle = s.color;
    ctx.beginPath();
    let pen = false;
    for (const [x, y] of s.values) {
      if (y === null) { pen = false; continue; }
      if (pen) ctx.lineTo(xOf(x), yOf(y)); else ctx.moveTo(xOf(x), yOf(y));
      pen = true;
    }
    ctx.stroke();
  }
  if (opts.marker !== undefined) {
    ctx.strokeStyle = cssVar("--error");
    ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(xOf(opts.marker), top); ctx.lineTo(xOf(opts.marker), top + plotH); ctx.stroke();
  }
  ctx.restore();
}

function drawImuCharts() {
  const rows = imuChart.rows;
  const window = imuChart.window;
  const end = rows.length ? rows[rows.length - 1][0] : 0;
  const visible = rows.filter((r) => r[0] >= end - window);
  const xticks = [];
  const tickStep = window <= 20 ? 5 : window <= 30 ? 10 : 15;
  for (let s = 0; s <= window; s += tickStep) xticks.push({ x: -s, label: s ? `−${s} s` : "now" });
  const colors = [cssVar("--axis-x"), cssVar("--axis-y"), cssVar("--axis-z")];
  for (const [canvas, offset, minSpan] of [[imuUi.accelChart, 1, 0.02], [imuUi.gyroChart, 4, 1], [imuUi.magChart, 7, 2]]) {
    plot(canvas, [0, 1, 2].map((i) => ({ color: colors[i], values: visible.map((r) => [r[0] - end, r[offset + i]]) })),
      { xmin: -window, xmax: 0, xticks, minSpan });
  }
}

function drawSpectrum(spectrum) {
  const canvas = imuUi.spectrumChart;
  if (!spectrum) {
    prepareCanvas(canvas);
    return;
  }
  const n = spectrum.amplitudes_g.length;
  const values = spectrum.amplitudes_g.map((a, i) => [i * spectrum.nyquist_hz / (n - 1), a * 1000]);   // mg
  const step = spectrum.nyquist_hz > 100 ? 50 : spectrum.nyquist_hz > 40 ? 10 : 5;
  const xticks = [];
  for (let f = 0; f <= spectrum.nyquist_hz; f += step) xticks.push({ x: f, label: `${f} Hz` });
  plot(canvas, [{ color: cssVar("--accent"), values }], { xmin: 0, xmax: spectrum.nyquist_hz, xticks, zero: true, minSpan: 0.05,
    marker: spectrum.peak ? spectrum.peak.hz : undefined });
}

// ---- tab

async function imuPost(path, body, button, confirmText) {
  if (confirmText && !window.confirm(confirmText)) return null;
  if (button) button.disabled = true;
  try {
    const result = await api("POST", path, body, 30000);
    if (result.message) toast(result.message, "ok");
    loadTab("imu");
    return result;
  } catch (err) {
    if (err.status !== 401) toast(err.message, "error");
    return null;
  } finally {
    if (button) button.disabled = false;
  }
}

function selectInput(id, options) {
  return h("select", { id }, ...options.map(([value, label]) => h("option", { value: String(value), text: label })));
}

function buildImu() {
  const u = {};
  // status
  u.statusBadge = h("span");
  u.statusFacts = h("div");
  u.statusMsg = h("p", { class: "msg error", hidden: true });
  const status = card("Sampler", u.statusMsg, u.statusFacts);
  status.querySelector(".card-head").append(u.statusBadge);

  // orientation
  u.headingBadge = h("span");
  u.orientation = h("div");
  const orientation = card("Orientation", u.orientation);
  orientation.querySelector(".card-head").append(u.headingBadge);

  // charts
  u.windowSelect = selectInput(nextId(), [[10, "10 s"], [20, "20 s"], [30, "30 s"], [60, "60 s"]]);
  u.windowSelect.value = String(imuChart.window);
  u.windowSelect.addEventListener("change", () => { imuChart.window = Number(u.windowSelect.value); drawImuCharts(); });
  const legend = h("span", { class: "legend" }, h("span", { class: "key x", text: "x" }), h("span", { class: "key y", text: "y" }),
    h("span", { class: "key z", text: "z" }));
  u.accelChart = h("canvas", { class: "chart", "aria-label": "Acceleration chart" });
  u.gyroChart = h("canvas", { class: "chart", "aria-label": "Rotation rate chart" });
  u.magChart = h("canvas", { class: "chart", "aria-label": "Magnetic field chart" });
  const charts = h("div", { class: "card span-all" },
    h("div", { class: "card-head" }, h("h3", { text: "Live charts" }), legend, h("label", { class: "inline" }, "Window ", u.windowSelect)),
    h("p", { class: "chart-title", text: "Acceleration (g)" }), u.accelChart,
    h("p", { class: "chart-title", text: "Rotation rate (°/s)" }), u.gyroChart,
    h("p", { class: "chart-title", text: "Magnetic field (µT, calibrated)" }), u.magChart,
    h("p", { class: "help", text: `Shown at ${CHART_RATE_HZ} points per second; the sampler keeps every sample for the CSV download.` }));

  // vibration
  u.vibration = h("div");
  u.spectrumChart = h("canvas", { class: "chart", "aria-label": "Vibration spectrum" });
  u.peak = h("p", { class: "strong" });
  const vibration = card("Vibration", u.vibration,
    h("p", { class: "chart-title", text: "Spectrum of |a|: amplitude (mg) against frequency (Hz)" }), u.spectrumChart, u.peak,
    h("p", { class: "help", text: "RMS and peak are taken after removing the mean (gravity and slow tilt); crest factor = peak / RMS. " +
      "Values near 3 are steady vibration, much higher values are knocks. The dominant frequency ignores everything below 1 Hz." }));

  // environment
  u.env = h("div");
  const env = card("Environment", u.env,
    h("p", { class: "help", text: "The LPS25H and HTS221 sit on the HAT next to the board and read a few degrees above the air around it." }));

  // events
  const ids = { shock: nextId(), tilt: nextId(), accel: nextId(), gyro: nextId(), odr: nextId(), tau: nextId(), csv: nextId() };
  u.shock = h("input", { type: "number", id: ids.shock, min: 0.1, max: 16, step: 0.05 });
  u.tilt = h("input", { type: "number", id: ids.tilt, min: 3, max: 89, step: 1 });
  u.eventsForm = h("form", { novalidate: "" },
    h("div", { class: "inline-fields" },
      field("Shock threshold (g)", u.shock, "Dynamic acceleration ||a| − 1 g|.", ids.shock),
      field("Tilt threshold (°)", u.tilt, "Fused roll or pitch.", ids.tilt)),
    h("div", { class: "actions" }, h("button", { type: "submit", class: "primary", text: "Save thresholds" }),
      h("button", { type: "button", text: "Clear log", onclick: (e) => imuPost("/api/imu/events/clear", {}, e.target, "Clear the event log?") })));
  u.eventsForm.addEventListener("input", () => { u.eventsDirty = true; });
  u.eventsForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const result = await imuPost("/api/imu/config", { values: { shock_g: Number(u.shock.value), tilt_deg: Number(u.tilt.value) } });
    if (result) { u.eventsDirty = false; toast("Thresholds saved.", "ok"); }
  });
  u.events = h("div");
  const events = card("Shock and tilt events", u.eventsForm, u.events);

  // configuration
  u.accelRange = h("select", { id: ids.accel });
  u.gyroRange = h("select", { id: ids.gyro });
  u.odr = h("select", { id: ids.odr });
  u.tau = h("input", { type: "number", id: ids.tau, min: 0.05, max: 20, step: 0.05 });
  u.configForm = h("form", { novalidate: "" },
    field("Accelerometer range", u.accelRange, "Smaller ranges resolve finer; larger ones do not clip hard knocks.", ids.accel),
    field("Gyroscope range", u.gyroRange, null, ids.gyro),
    field("Sample rate (ODR)", u.odr, "Accelerometer and gyroscope sample together at this rate. Changing it restarts the charts.", ids.odr),
    field("Fusion time constant (s)", u.tau, "How quickly the fused roll/pitch follow the accelerometer; larger = smoother but slower.", ids.tau),
    h("div", { class: "actions" }, h("button", { type: "submit", class: "primary", text: "Apply" }),
      h("button", { type: "button", text: "Reset", onclick: () => { u.configDirty = false; fillImuConfig(true); } })));
  u.configForm.addEventListener("input", () => { u.configDirty = true; });
  u.configForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const values = { accel_range: Number(u.accelRange.value), gyro_range: Number(u.gyroRange.value), odr: Number(u.odr.value),
      filter_tau_s: Number(u.tau.value) };
    const result = await imuPost("/api/imu/config", { values }, null, "Reconfigure the IMU? Sampling continues with the new settings.");
    if (result) { u.configDirty = false; toast("IMU settings applied.", "ok"); }
  });
  const config = card("Configuration", u.configForm);

  // calibration
  u.calFacts = h("div");
  u.magProgress = h("p", { class: "msg", hidden: true });
  const calButton = (text, action, confirmText, cls) => h("button", { type: "button", class: cls || "", text,
    onclick: (e) => imuPost("/api/imu/calibrate", { action }, e.target, confirmText) });
  u.magStart = calButton("Start", "mag_start", null, "primary");
  u.magFinish = calButton("Finish and save", "mag_finish", null, "primary");
  u.magCancel = calButton("Cancel", "mag_cancel");
  const calibration = card("Calibration",
    u.calFacts,
    h("h4", { text: "Gyroscope bias and level" }),
    h("p", { class: "help", text: "Both take 2 s and need the sensor (the mower) standing still. Level makes the current attitude read roll 0°, pitch 0°: do it on flat ground." }),
    h("div", { class: "actions" },
      calButton("Zero gyroscope", "gyro", "Measure the gyroscope bias now? Keep the sensor completely still for 2 s.", "primary"),
      calButton("Set level", "level", "Store the current attitude as level? The mower must stand on flat ground and stay still for 2 s."),
      calButton("Clear gyro", "clear_gyro", "Clear the gyroscope bias?", "danger"),
      calButton("Clear level", "clear_level", "Clear the level calibration?", "danger")),
    h("h4", { text: "Magnetometer (hard iron / soft iron)" }),
    h("p", { class: "help", text: "Press Start, then turn the sensor slowly through every direction (or, mounted in the mower, drive or turn it " +
      "through at least one full circle on level ground), then Finish. Up to 120 s are collected." }),
    u.magProgress,
    h("div", { class: "actions" }, u.magStart, u.magFinish, u.magCancel,
      calButton("Clear", "clear_mag", "Clear the magnetometer calibration?", "danger")));

  // CSV
  u.csvSeconds = h("input", { type: "number", id: ids.csv, min: 1, max: 60, step: 1, value: "10" });
  u.csvLink = h("a", { class: "button-link", href: "/api/imu/csv?seconds=10", download: "", text: "Download CSV" });
  u.csvSeconds.addEventListener("input", () => {
    const seconds = Math.min(60, Math.max(1, Math.round(Number(u.csvSeconds.value) || 10)));
    u.csvLink.setAttribute("href", `/api/imu/csv?seconds=${seconds}`);
  });
  const csv = card("Recording", field("Last N seconds (1–60)", u.csvSeconds, "Every sample at the full rate: time (Unix s), acceleration (g), " +
    "rotation (°/s), magnetic field (µT), fused roll and pitch (°).", ids.csv), h("div", { class: "actions" }, u.csvLink));

  // detection
  u.detection = h("div");
  u.rescan = h("button", { type: "button", text: "Rescan buses", onclick: (e) => imuPost("/api/imu/rescan", {}, e.target) });
  const detection = card("I2C devices", u.detection, h("div", { class: "actions" }, u.rescan));

  $("imu-cards").replaceChildren(status, orientation, charts, vibration, env, events, calibration, config, csv, detection);
  return u;
}

function fillImuConfig(force) {
  const s = state.imu.sampler;
  const u = imuUi;
  if (!s) return;
  if (force || (!u.configDirty && !u.configForm.contains(document.activeElement))) {
    u.accelRange.replaceChildren(...s.choices.accel_range.map((g) => h("option", { value: String(g), text: `±${g} g` })));
    u.gyroRange.replaceChildren(...s.choices.gyro_range.map((d) => h("option", { value: String(d), text: `±${d} °/s` })));
    u.odr.replaceChildren(...s.choices.odr.map((f) => h("option", { value: String(f), text: `${f} Hz` })));
    u.accelRange.value = String(s.config.accel_range);
    u.gyroRange.value = String(s.config.gyro_range);
    u.odr.value = String(s.config.odr);
    u.tau.value = String(s.config.filter_tau_s);
  }
  if (force || (!u.eventsDirty && !u.eventsForm.contains(document.activeElement))) {
    u.shock.value = String(s.config.shock_g);
    u.tilt.value = String(s.config.tilt_deg);
    u.eventsDirty = false;
  }
}

function vibrationTable(a) {
  const w1 = a.window_1s || {};
  const w10 = a.window_10s || {};
  const cell = (w, axis, key, digits) => (w[axis] && w[axis][key] !== null && w[axis][key] !== undefined ? w[axis][key].toFixed(digits) : "n/a");
  return table(["Axis", "RMS 1 s (g)", "Peak 1 s (g)", "Crest 1 s", "RMS 10 s (g)", "Peak 10 s (g)", "Crest 10 s"],
    ["x", "y", "z", "magnitude"].map((axis) => [axis === "magnitude" ? "|a|" : axis,
      cell(w1, axis, "rms_g", 4), cell(w1, axis, "peak_g", 4), cell(w1, axis, "crest", 2),
      cell(w10, axis, "rms_g", 4), cell(w10, axis, "peak_g", 4), cell(w10, axis, "crest", 2)]));
}

RENDERERS.imu = () => {
  const d = state.imu;
  const s = d ? d.sampler : null;
  if (!imuUi) {
    imuUi = buildImu();
    if (s) fillImuConfig(true);
  }
  const u = imuUi;
  if (!s) {
    setMsg(u.statusMsg, d ? "The IMU sampler is not running in this panel." : "IMU data unavailable: the panel returned no reading.", "error");
    return;
  }
  fillImuConfig(false);
  const running = s.state === "running";
  const rate = s.rate;
  const slow = rate.measured_hz !== null && rate.measured_hz < 0.9 * rate.nominal_hz;
  const statusLevel = !running ? [s.state, "error"] : rate.measured_hz === null ? ["starting", "warn"]
    : slow || rate.dropped ? ["running", "warn"] : ["running", "ok"];
  setIfChanged(u.statusBadge, statusLevel, () => [badge(...statusLevel)]);
  setMsg(u.statusMsg, s.error, "error");
  setIfChanged(u.statusFacts, [s.sensors, s.bus, rate, s.config], () => [facts([
    ["Sensors", [s.sensors.lsm9ds1 && "LSM9DS1 accel/gyro", s.sensors.magnetometer && "magnetometer", s.sensors.lps25h && "LPS25H",
      s.sensors.hts221 && "HTS221"].filter(Boolean).join(", ") || "none"],
    ["Bus", s.bus],
    ["Configured rate", `${rate.nominal_hz} Hz`],
    ["Measured rate", rate.measured_hz === null ? "measuring…" : `${rate.measured_hz.toFixed(2)} Hz`],
    ["Samples", String(rate.samples)],
    ["Dropped samples", `${rate.dropped} (FIFO overruns: ${rate.fifo_overruns}, I2C errors: ${rate.read_errors})`],
    ["Ranges", `±${s.config.accel_range} g, ±${s.config.gyro_range} °/s, magnetometer ±400 µT`],
    ["Buffer", `${rate.buffer_s} s`],
  ])]);

  const l = s.latest;
  const hs = s.heading_state;
  setIfChanged(u.headingBadge, hs, () => [badge(hs.level === "ok" ? "heading calibrated" : hs.level === "error" ? "no heading" : "heading uncalibrated", hs.level)]);
  setIfChanged(u.orientation, [l, hs, s.calibration.gyro_at], () => [l ? h("div", null,
    h("div", { class: "big-values" },
      h("div", null, h("span", { class: "label", text: "Roll (fused)" }), h("span", { class: "value", text: `${l.roll_deg.toFixed(1)}°` })),
      h("div", null, h("span", { class: "label", text: "Pitch (fused)" }), h("span", { class: "value", text: `${l.pitch_deg.toFixed(1)}°` })),
      h("div", null, h("span", { class: "label", text: "Heading (magnetic)" }), h("span", { class: "value", text: l.heading_deg === null ? "n/a" : `${l.heading_deg.toFixed(0)}°` }))),
    facts([
      ["Roll / pitch (accelerometer)", `${l.accel_roll_deg.toFixed(1)}° / ${l.accel_pitch_deg.toFixed(1)}°`],
      ["Acceleration", axes(l.accel_g, "g", 3)],
      ["", axes(l.accel_ms2, "m/s²", 2)],
      ["|a|", `${l.accel_magnitude_g.toFixed(3)} g (${(l.accel_magnitude_g * 9.80665).toFixed(2)} m/s²)`],
      ["Rotation rate", axes(l.gyro_dps, "°/s", 2)],
      ["Magnetic field", l.mag_ut ? `${axes(l.mag_ut, "µT", 1)}; |B| ${l.mag_field_ut.toFixed(1)} µT` : "n/a"],
      ["Heading quality", hs.text],
    ]),
    s.calibration.gyro_at ? null : h("p", { class: "msg", text: "The gyroscope bias is not calibrated: the fused roll/pitch lean by a few degrees until you zero it (Calibration card)." }),
  ) : h("p", { class: "muted", text: "No samples yet." })]);

  const a = d.analysis || {};
  setIfChanged(u.vibration, [a.window_1s, a.window_10s], () => [vibrationTable(a)]);
  const peak = a.spectrum && a.spectrum.peak;
  u.peak.textContent = a.spectrum ? (peak ? `Dominant frequency ${peak.hz.toFixed(2)} Hz, amplitude ${(peak.amplitude_g * 1000).toFixed(2)} mg ` +
    `(${a.spectrum.n} samples, ${a.spectrum.resolution_hz.toFixed(3)} Hz resolution)` : "No peak above 1 Hz.") : "Collecting samples…";
  drawSpectrum(a.spectrum);

  const env = s.env;
  setIfChanged(u.env, env, () => [facts([
    ["IMU temperature", num(env.imu_temp_c, 1, "°C")],
    ["Air pressure", num(env.pressure_hpa, 2, "hPa")],
    ["Pressure sensor temperature", num(env.baro_temp_c, 1, "°C")],
    ["Relative humidity", num(env.humidity_pct, 1, "%")],
    ["Humidity sensor temperature", num(env.humid_temp_c, 1, "°C")],
    ["Read", env.at ? fmtTime(env.at) : "n/a"],
  ])]);

  setIfChanged(u.events, s.events, () => [s.events.length ? table(["Time", "Event", "Value", "Detail"], s.events.map((e) => [
    fmtTime(e.t), e.kind === "shock" ? badge("shock", "error") : e.kind === "tilt" ? badge("tilt", "warn") : badge("level again", "ok"),
    `${e.value} ${e.unit}`, e.detail])) : h("p", { class: "muted", text: "No events since the panel started." })]);

  const cal = s.calibration;
  const collecting = cal.mag_collecting;
  setIfChanged(u.calFacts, [cal.gyro_bias_dps, cal.gyro_at, cal.level_at, cal.mag], () => [facts([
    ["Gyroscope bias", cal.gyro_at ? `${axes(cal.gyro_bias_dps, "°/s", 3)} (${fmtTime(cal.gyro_at)})` : "not calibrated"],
    ["Level", cal.level_at ? `set ${fmtTime(cal.level_at)}` : "not set (sensor axes as mounted)"],
    ["Magnetometer", cal.mag ? `${cal.mag.mode.toUpperCase()} fit ${fmtTime(cal.mag.at)}: offset ${axes(cal.mag.offset, "µT", 1)}, ` +
      `scale ${cal.mag.scale.map((v) => v.toFixed(3)).join(" / ")}, field ${cal.mag.field_ut.toFixed(1)} µT, residual ${cal.mag.residual_pct.toFixed(1)} %, ` +
      `coverage ${(cal.mag.coverage * 100).toFixed(0)} %` : "not calibrated"],
  ])]);
  setMsg(u.magProgress, collecting ? `Collecting: ${collecting.points} samples in ${collecting.elapsed_s.toFixed(0)} s of ${collecting.max_s} s; ` +
    `${(collecting.coverage * 100).toFixed(0)} % of 3D directions, ${(collecting.planar_coverage * 100).toFixed(0)} % of flat headings covered.` : "",
  collecting ? "progress" : "");
  u.magStart.hidden = Boolean(collecting);
  u.magFinish.hidden = u.magCancel.hidden = !collecting;

  const det = d.detection;
  const boards = det.buses.filter((b) => b.board);
  setIfChanged(u.detection, [det.buses, det.scanned_at], () => [
    ...boards.map((b) => h("p", { class: "strong", text: `i2c-${b.bus}: ${b.board}` })),
    ...det.buses.map((b) => h("div", null, h("h4", { text: `i2c-${b.bus} · ${b.name}` }),
      b.skipped || b.error ? h("p", { class: "muted", text: b.skipped || b.error })
        : b.devices.length ? h("ul", { class: "rows" }, ...b.devices.map((dev) => h("li", null, h("code", { text: dev.address }),
          h("span", { class: "grow", text: dev.chip || dev.note || (dev.candidates.length ? dev.candidates.join(" / ") : "unknown device") }))))
          : h("p", { class: "muted", text: "No devices answered." }))),
    h("p", { class: "help", text: `Scanned ${fmtTime(det.scanned_at)}. The sampler only writes the control registers of the LSM9DS1, LPS25H ` +
      "and HTS221; the LED matrix controller (0x46) is never addressed and no GPIO is touched." }),
  ]);
};

// ---------------------------------------------------------------- services

const openLogs = new Map();      // unit -> <pre>

async function loadUnitLog(unit, pre) {
  try {
    const result = await api("GET", "/api/services/log?unit=" + encodeURIComponent(unit));
    pre.textContent = result.log.length ? result.log.join("\n") : "(no log lines)";
  } catch (err) {
    if (err.status !== 401) pre.textContent = err.message;
  }
}

function createUnitRow(unit) {
  const row = h("div", { class: "unit" });
  const s = row._s = {};
  s.head = h("div", { class: "unit-head" });
  s.detail = h("p", { class: "help" });
  s.logBtn = h("button", { type: "button", class: "small", text: "Log" });
  s.restartBtn = h("button", { type: "button", class: "small", text: "Restart" });
  s.pre = h("pre", { class: "log", hidden: true });
  s.logBtn.addEventListener("click", () => {
    const show = s.pre.hidden;
    s.pre.hidden = !show;
    s.logBtn.textContent = show ? "Hide log" : "Log";
    if (show) {
      openLogs.set(row.dataset.key, s.pre);
      s.pre.textContent = "Loading…";
      loadUnitLog(row.dataset.key, s.pre);
    } else openLogs.delete(row.dataset.key);
  });
  s.restartBtn.addEventListener("click", async () => {
    const unitName = row.dataset.key;
    if (!window.confirm(`Restart ${unitName}?`)) return;
    s.restartBtn.disabled = true;
    try {
      await guardedPost("/api/services/restart", { unit: unitName });
      toast(`${unitName} restarted.`, "ok");
    } catch (err) {
      if (err.status !== 401) toast(err.message, "error");
    } finally {
      s.restartBtn.disabled = false;
      loadTab("services");
    }
  });
  row.append(s.head, s.detail, s.pre);
  return row;
}

function updateUnitRow(row, unit) {
  const s = row._s;
  setIfChanged(s.head, [unit.unit, unit.state, unit.sub_state, unit.installed, unit.restartable], () => [
    h("span", { class: "grow strong", text: unit.unit }), unitBadge(unit),
    unit.installed ? s.logBtn : null, unit.restartable && unit.installed ? s.restartBtn : null,
  ]);
  s.detail.textContent = [unit.installed && unit.description !== unit.unit ? unit.description : "", unit.enabled ? `enabled: ${unit.enabled}` : "",
    unit.since ? `since ${fmtTime(unit.since)}` : "", unit.restarts ? `${unit.restarts} automatic restarts` : "",
    unit.result && unit.result !== "success" ? `last result: ${unit.result}` : ""].filter(Boolean).join(" · ");
  if (!s.pre.hidden) loadUnitLog(unit.unit, s.pre);
}

RENDERERS.services = () => {
  syncCards($("services"), state.services.units, (u) => u.unit, createUnitRow, updateUnitRow);
};

// ---------------------------------------------------------------- wiring

$("login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("login-submit").disabled = true;
  try {
    await api("POST", "/api/login", { password: $("login-password").value });
    $("login-password").value = "";
    setMsg($("login-error"), "");
    view = null;
    await refresh();
  } catch (err) {
    setMsg($("login-error"), err.message, "error");
  } finally {
    $("login-submit").disabled = false;
  }
});

$("logout").addEventListener("click", async () => {
  try {
    await api("POST", "/api/logout", {});
  } catch (err) {
    if (err.status !== 401) {
      toast(`Could not sign out: ${err.message}`, "error");
      return;
    }
  }
  showLogin("");
});

$("tabs").addEventListener("click", (event) => {
  const button = event.target.closest("button[data-tab]");
  if (button) selectTab(button.dataset.tab);
});
window.addEventListener("hashchange", () => selectTab(location.hash.slice(1)));
document.addEventListener("visibilitychange", () => {
  if (!document.hidden && view === "app") refresh();
});
setInterval(() => {
  if (view === "app" && !document.hidden) refresh();
}, REFRESH_MS);

selectTab(location.hash.slice(1));
refresh();
})();
