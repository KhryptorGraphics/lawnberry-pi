(() => {
"use strict";

// All dynamic text (SSIDs, profile names, backend messages) is untrusted and
// is only ever inserted as text nodes / textContent, never parsed as HTML.

const REFRESH_MS = 5000;
const SLOW_EVERY = 2;            // saved networks and access points: every 2nd refresh
const AP_JOB_POLL_MS = 1500;
const CONFIRM_DELAY_MS = 3000;   // let a change settle before proving the panel is still reachable
const CONFIRM_RETRY_MS = 1500;
const DEFAULT_WINDOW_S = 90;

const $ = (id) => document.getElementById(id);
const NETWORK_ONLY = document.body.hasAttribute("data-network-only");   // a board without an RTK base
if (NETWORK_ONLY) {
  $("tabs").querySelector('[data-tab="rtk"]').remove();
  $("tab-rtk").remove();
}
const TABS = Array.from($("tabs").children, (button) => button.dataset.tab);
const state = { status: null, saved: [], ap: null, rtk: null, overview: null, halow: null, services: null };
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
// `build` returns nodes and strings; null entries are skipped.
function setIfChanged(node, data, build) {
  const signature = JSON.stringify(data);
  if (node._signature === signature) return;
  node._signature = signature;
  node.replaceChildren(...build().filter((child) => child !== null));
}

// Keep one persistent card per item (so forms survive refreshes), in order.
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

// ---------------------------------------------------------------- API

class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;        // 0: the panel could not be reached
  }
}

// Every request has a deadline: after an address change the old address just
// swallows packets, and nothing would ever fail on its own.
// `credentials` is fetch's own default, stated so nobody widens it: the panel's
// session cookie must never travel to another origin.
const SAME_ORIGIN = "same-origin";
async function api(method, path, body, timeoutMs = method === "GET" ? 20000 : 120000) {
  const options = { method, credentials: SAME_ORIGIN, cache: "no-store", headers: {} };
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
    throw new ApiError((data && data.error) || `Request failed (HTTP ${response.status}).`, response.status);
  }
  return data;
}

// ---------------------------------------------------------------- views

function showLogin(message) {
  if (view !== "login") {
    view = "login";
    endChange();
    clearTimeout(apTimer);
    clearTimeout(rtkTimer);
    rtkTimer = null;
    watchedRadios.clear();
    state.status = null;
    state.saved = [];
    state.ap = null;
    state.rtk = null;
    state.overview = null;
    state.halow = null;
    state.services = null;
    if (!NETWORK_ONLY) resetRtk();
    for (const id of ["devices", "routes", "wifi", "wifi-other-list", "interfaces", "radios", "relay", "toasts",
      "glance", "machines", "halow-cards", "halow-stations", "services"]) {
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
  if (name === "rtk" && view === "app") loadRtk();
  if (view === "app") loadTab(true);
}

// ---------------------------------------------------------------- refresh

let refreshing = false;
let ticks = 0;

async function refresh(full) {
  if (refreshing) return;
  refreshing = true;
  try {
    state.status = await api("GET", "/api/status", null, 8000);
  } catch (err) {
    if (err.status !== 401) {
      if (view === null) showApp();
      $("offline").textContent = err.status === 0 ? "Connection lost, retrying…" : err.message;
      $("offline").hidden = false;
      if (err.status === 0 && change.phase === "applying") {
        // Our own change is in flight and the panel went quiet: it probably
        // took the connection down. Start counting and keep trying to confirm.
        change.deadline = change.started + DEFAULT_WINDOW_S * 1000;
        beginConfirm(change.description, CONFIRM_RETRY_MS);
      }
    }
    return;
  } finally {
    refreshing = false;
  }
  if (view === "login") return;  // signed out while the request was in flight
  showApp();
  $("offline").hidden = true;
  $("hostname").textContent = state.status.hostname || "";
  document.title = state.status.hostname ? `netpanel · ${state.status.hostname}` : "netpanel";
  renderStatus();
  trackPending(state.status.pending);
  if (currentTab === "rtk" && rtkTimer === null && !rtkLoading) loadRtk();
  loadTab(full);
  if (full) await Promise.all([loadSaved(), loadAp()]);
}

function renderStatus() {
  safely(renderOverview);
  safely(renderWifi);
  safely(renderInterfaces);
}

async function loadSaved() {
  try {
    state.saved = (await api("GET", "/api/wifi/saved")).profiles;
  } catch (err) {
    return;                      // keep the last list; the next refresh retries
  }
  if (state.status) safely(renderWifi);
}

// ---------------------------------------------------------------- pending change banner
//
// phase: idle | applying (our request is in flight) | watching (someone
// else's change is being applied) | confirming | reverting

const change = { phase: "idle", description: "", started: 0, deadline: 0, ticker: null, retry: null };
let changeEpoch = 0;             // bumped whenever a change ends; forms reload on it

function updateCountdown() {
  const left = Math.max(0, Math.ceil((change.deadline - Date.now()) / 1000));
  $("banner-countdown").textContent = `Undone automatically in ${left} s unless confirmed.`;
}

// mode: "plain" | "hint" (shows the address-change hint) | "live" (hint, countdown and Revert)
function showBanner(title, mode) {
  const live = mode === "live";
  clearInterval(change.ticker);
  change.ticker = null;
  $("banner-title").textContent = title;
  $("banner-countdown").hidden = !live;
  $("banner-revert").hidden = !live;
  $("banner-hint").hidden = mode === "plain";
  $("banner").hidden = false;
  if (live) {
    updateCountdown();
    change.ticker = setInterval(updateCountdown, 500);
  }
}

function endChange() {
  clearInterval(change.ticker);
  clearTimeout(change.retry);
  change.ticker = change.retry = null;
  change.phase = "idle";
  changeEpoch += 1;
  $("banner").hidden = true;
}

function finishChange(message, kind) {
  endChange();
  toast(message, kind);
  refresh(true);
}

// Send a mutating request. Resolves to null when the change was applied (the
// confirmation then runs by itself) or to an error message.
async function mutate(path, body, description) {
  if (change.phase !== "idle") return "Another network change is still in progress.";
  change.phase = "applying";
  change.description = description;
  change.started = Date.now();
  showBanner(`Applying: ${description}… (this can take up to half a minute)`, "hint");
  let pending;
  try {
    pending = (await api("POST", path, body)).pending;
  } catch (err) {
    if (err.status !== 0) {
      if (change.phase !== "idle") endChange();
      return err.message;
    }
    // The connection dropped mid-change, perhaps because this device's
    // address just changed. Keep trying to confirm for the whole window.
    if (change.phase === "applying") {
      change.deadline = change.started + DEFAULT_WINDOW_S * 1000;
      beginConfirm(description, CONFIRM_RETRY_MS);
    }
    return null;
  }
  // A status refresh may already have seen the pending change and started confirming.
  if (change.phase === "applying") {
    change.deadline = Date.now() + pending.seconds_remaining * 1000;
    beginConfirm(pending.description, CONFIRM_DELAY_MS);
  }
  return null;
}

function beginConfirm(description, delay) {
  change.phase = "confirming";
  change.description = description;
  showBanner(`Change applied: ${description}. Confirming that the panel is still reachable…`, "live");
  clearTimeout(change.retry);
  change.retry = setTimeout(tryConfirm, delay);
}

async function tryConfirm() {
  if (change.phase !== "confirming") return;
  if (Date.now() >= change.deadline) {
    finishChange("This page could not confirm the change in time. Unless it was confirmed from another address, it has been undone.", "error");
    return;
  }
  try {
    await api("POST", "/api/confirm", {}, 5000);
  } catch (err) {
    if (change.phase !== "confirming") return;        // signed out or reverting meanwhile
    if (err.status !== 0) {
      // Refused: either still being applied, or nothing is pending any more.
      let pending;
      try {
        pending = (await api("GET", "/api/status", null, 5000)).pending;
      } catch (statusErr) {
        pending = undefined;
      }
      if (change.phase !== "confirming") return;
      if (pending === null) {
        finishChange("The change is no longer pending: it was already confirmed or undone.", "");
        return;
      }
    }
    change.retry = setTimeout(tryConfirm, CONFIRM_RETRY_MS);
    return;
  }
  if (change.phase === "confirming") finishChange(`Change kept: ${change.description}.`, "ok");
}

async function revertChange() {
  if (change.phase !== "confirming") return;
  change.phase = "reverting";
  clearTimeout(change.retry);
  $("banner-revert").disabled = true;
  try {
    const result = await api("POST", "/api/revert", {}, 40000);
    if (change.phase === "reverting") {
      finishChange(result.warning ? `Change reverted. ${result.warning}` : "Change reverted.", result.warning ? "error" : "ok");
    }
  } catch (err) {
    if (change.phase === "reverting") {
      toast(`Could not revert: ${err.message}`, "error");
      change.phase = "confirming";
      change.retry = setTimeout(tryConfirm, CONFIRM_RETRY_MS);
    }
  } finally {
    $("banner-revert").disabled = false;
  }
}

// Called with the pending record of every status refresh, including the
// first one after a page load: any pending change gets the banner and is
// confirmed automatically, since loading the panel proves it is reachable.
function trackPending(pending) {
  if (!pending) {
    if (change.phase === "watching") endChange();
    return;
  }
  if (pending.state === "pending") {
    if (change.phase === "idle" || change.phase === "watching" || change.phase === "applying") {
      change.deadline = Date.now() + pending.seconds_remaining * 1000;
      beginConfirm(pending.description, change.phase === "applying" ? CONFIRM_DELAY_MS : 0);
    }
  } else if (change.phase === "idle") {
    change.phase = "watching";
    showBanner(`A network change is being applied: ${pending.description}…`, "plain");
  }
}

// ---------------------------------------------------------------- overview

function stateBadge(device) {
  let kind = "";
  if (!device.managed) kind = "";
  else if (device.state_code === 100) kind = "ok";
  else if (device.state_code === 120) kind = "error";
  else if (device.state_code >= 40) kind = "warn";
  return badge(device.state, kind);
}

const canDisconnect = (device) => device.managed && device.state_code >= 40 && device.state_code <= 100;
const canConnect = (device) => device.managed && (device.state_code === 30 || device.state_code === 120);

function facts(pairs) {
  const list = h("dl", { class: "facts" });
  for (const [name, value] of pairs) {
    if (value) list.append(h("dt", { text: name }), h("dd", { text: value }));
  }
  return list;
}

async function deviceAction(action, name) {
  if (action === "disconnect" && !window.confirm(
    `Disconnect ${name}?\n\nIf you reach this panel through ${name}, the change is undone automatically after ${DEFAULT_WINDOW_S} s.`)) return;
  const error = await mutate(`/api/device/${action}`, { device: name }, `${action} ${name}`);
  if (error) toast(error, "error");
}

function createDeviceCard(device) {
  const card = h("div", { class: "card" });
  const s = card._s = {};
  s.head = h("div", { class: "card-head" });
  s.body = h("div");
  s.connect = h("button", { type: "button", text: "Connect", onclick: () => deviceAction("connect", card.dataset.key) });
  s.disconnect = h("button", { type: "button", text: "Disconnect", onclick: () => deviceAction("disconnect", card.dataset.key) });
  s.actions = h("div", { class: "actions" }, s.connect, s.disconnect);
  card.append(s.head, s.body, s.actions);
  return card;
}

function updateDeviceCard(card, device) {
  const s = card._s;
  const routes = state.status.routes;
  const route = routes.find((r) => r.device === device.name);
  setIfChanged(s.head, [device.name, device.type, device.state, device.state_code, device.managed], () => [
    h("h3", { text: device.name }), badge(device.type), stateBadge(device),
  ]);
  setIfChanged(s.body, [device, route, routes[0] === route], () => [
    device.managed ? null : h("p", { class: "muted", text: "Used by an access point; shown read-only." }),
    facts([
      ["Profile", device.connection],
      ["Wi-Fi", device.wifi && device.wifi.ssid ? `${device.wifi.ssid} · signal ${device.wifi.signal}%` : ""],
      ["IPv4", device.ipv4.addresses.join(", ")],
      ["Gateway", device.ipv4.gateway],
      ["DNS", device.ipv4.dns.join(", ")],
      ["IPv6", device.ipv6.addresses.join(", ")],
      ["IPv6 gateway", device.ipv6.gateway],
      ["Default route", route ? `metric ${route.metric}${routes[0] === route ? " (preferred)" : ""}` : ""],
      ["MAC", device.mac],
      ["Driver", device.driver],
    ]),
  ]);
  s.connect.hidden = !canConnect(device);
  s.disconnect.hidden = !canDisconnect(device);
  s.actions.hidden = s.connect.hidden && s.disconnect.hidden;
}

function renderOverview() {
  const status = state.status;
  syncCards($("devices"), status.devices, (d) => d.name, createDeviceCard, updateDeviceCard);
  setIfChanged($("routes"), status.routes, () => {
    if (!status.routes.length) return [h("p", { class: "muted", text: "No default route: this device has no way out of its local networks." })];
    const body = h("tbody");
    status.routes.forEach((route, index) => {
      body.append(h("tr", null,
        h("td", null, route.device, " ", index === 0 ? badge("preferred", "ok") : null),
        h("td", { text: route.gateway || "on-link" }),
        h("td", { text: String(route.metric) }),
        h("td", { text: route.source }),
        h("td", { text: route.protocol })));
    });
    return [h("table", null,
      h("thead", null, h("tr", null, ...["Interface", "Gateway", "Metric", "Source address", "Origin"].map((t) => h("th", { text: t })))),
      body)];
  });
}

// ---------------------------------------------------------------- at a glance
//
// The Overview, the HaLow metrics and the Services tab are polled with the
// status refresh while their tab is shown. Device pings run on the server in
// the background, so no request waits for them.

let overviewLoading = false;
let halowLoading = false;
let servicesLoading = false;
let servicesFastUntil = 0;         // poll every refresh for a while after a restart

function loadTab(full) {
  if (currentTab === "overview") loadOverview();
  else if (currentTab === "ap") { loadHalow(); loadRelay(); }
  else if (currentTab === "services" && (full || Date.now() < servicesFastUntil)) loadServices();
}

async function loadOverview() {
  if (overviewLoading) return;
  overviewLoading = true;
  try {
    state.overview = await api("GET", "/api/overview", null, 20000);
    setMsg($("overview-error"), "");
    safely(renderGlance);
  } catch (err) {
    if (err.status !== 0 && err.status !== 401) setMsg($("overview-error"), err.message, "error");
  } finally {
    overviewLoading = false;
  }
}

const statusBadge = (b) => (b ? badge(b.label, b.kind) : null);
const reasonLine = (b) => (b && b.reason ? h("p", { class: "reason " + (b.kind || ""), text: b.reason }) : null);
const na = (value, unit) => (value === null || value === undefined ? "n/a" : `${value}${unit || ""}`);
const tabLink = (tab, text) => h("a", { href: "#" + tab, text });

function fmtUptime(seconds) {
  const days = Math.floor(seconds / 86400);
  return days ? `${days} d ${fmtDuration(seconds % 86400)}` : fmtDuration(seconds);
}

function fmtBytes(bytes) {
  if (bytes === null || bytes === undefined) return "n/a";
  const units = ["B", "kB", "MB", "GB", "TB"];
  let value = bytes;
  let unit = 0;
  while (value >= 1000 && unit < units.length - 1) { value /= 1000; unit += 1; }
  return `${unit ? value.toFixed(1) : value} ${units[unit]}`;
}

function fmtRate(bps) {
  if (bps === null || bps === undefined) return "n/a";
  if (bps >= 1e6) return `${(bps / 1e6).toFixed(2)} Mbit/s`;
  if (bps >= 1e3) return `${(bps / 1e3).toFixed(1)} kbit/s`;
  return `${bps} bit/s`;
}

function probeText(probe) {
  if (!probe || probe.pending) return "measuring…";
  if (!probe.ok) return probe.error || "no reply";
  if (probe.rtt_ms === null || probe.rtt_ms === undefined) return "up";
  return `${probe.rtt_ms.toFixed(1)} ms${probe.loss_pct ? `, ${probe.loss_pct} % loss` : ""}`;
}

function channelText(c) {
  return `${c.frequency_mhz} MHz, ${c.bw_mhz} MHz wide (${c.primary_bw_mhz} MHz primary, index ${c.primary_index})`;
}

// A card created once and found again by its key; its head shows the
// section's badge, its body the badge's reason and what `build` returns.
function slotCard(container, key, title) {
  for (const card of container.children) if (card.dataset.key === key) return card._s;
  const card = h("div", { class: "card" });
  card.dataset.key = key;
  card._s = { title, head: h("div", { class: "card-head" }), body: h("div") };
  card.append(card._s.head, card._s.body);
  container.append(card);
  return card._s;
}

function fillSlot(slot, section, build) {
  const b = section && section.badge;
  setIfChanged(slot.head, [slot.title, b && b.label, b && b.kind], () => [h("h3", { text: slot.title }), statusBadge(b)]);
  // A section that could not be read at all carries only {error, badge}.
  const broken = !section || (section.error && Object.keys(section).length <= 2);
  setIfChanged(slot.body, section, () => [reasonLine(b),
    section && section.error ? h("p", { class: "msg error", text: section.error }) : null,
    ...(broken ? [] : build())]);
}

function renderGlance() {
  const o = state.overview;
  const glance = $("glance");
  fillSlot(slotCard(glance, "health", "System health"), o.health, () => {
    const x = o.health;
    const t = x.temperature;
    const l = x.load;
    const m = x.memory;
    const d = x.disk;
    return [facts([
      ["CPU temperature", t ? `${t.value} °C` : "n/a"],
      ["Load (1/5/15 min)", l ? `${l.value.map((v) => v.toFixed(2)).join(" / ")} on ${l.cpus} CPUs` : "n/a"],
      ["Memory available", m ? `${m.available_mb} of ${m.total_mb} MB (${m.available_pct} %)` : "n/a"],
      ["Disk /", d ? `${d.free_gb} GB free of ${d.total_gb} GB (${d.used_pct} % used)` : "n/a"],
      ["Uptime", x.uptime_s === undefined ? "n/a" : fmtUptime(x.uptime_s)],
    ])];
  });
  fillSlot(slotCard(glance, "uplink", "Uplink"), o.uplink, () => {
    const u = o.uplink;
    const link = u.link || {};
    const method = u.method === "manual" ? "static" : u.method === "auto" ? "DHCP" : u.method;
    return [facts([
      ["Interface", `${u.device}${u.state ? ` (${u.state})` : ""}`],
      ["Network", u.ssid ? `${u.ssid}${link.bssid ? ` · ${link.bssid}` : ""}` : "none"],
      ["Address", `${(u.addresses || []).join(", ") || "none"}${method ? ` (${method})` : ""}`],
      ["Gateway", u.gateway ? `${u.gateway} · ${probeText(u.gateway_probe)}` : "none"],
      ["Default route", u.preferred ? "preferred" : "not preferred"],
      ["Signal", link.signal_dbm !== undefined ? `${link.signal_dbm} dBm` : ""],
      ["Frequency", link.freq_mhz ? `${link.freq_mhz} MHz` : ""],
      ["Bitrate", link.tx_bitrate ? `TX ${link.tx_bitrate} · RX ${link.rx_bitrate || "n/a"}` : ""],
    ])];
  });
  fillSlot(slotCard(glance, "halow", "HaLow access point"), o.halow, () => {
    const x = o.halow;
    return [facts([
      ["Network", x.ap.ssid ? `${x.ap.ssid} (${x.ap.state})` : x.ap.state || "not running"],
      ["Channel", x.channel ? channelText(x.channel) : "n/a"],
      ["TX power", x.tx_power_dbm === null ? "n/a" : `${x.tx_power_dbm} dBm (configured limit)`],
      ["Noise floor", x.radio ? na(x.radio.noise_dbm, " dBm") : "n/a"],
      ["Stations", String(x.stations.length)],
      ["LAN relay", x.relay.label],
    ]),
    x.stations.length ? h("ul", { class: "rows" }, ...x.stations.map((s) => h("li", null,
      h("span", { class: "grow strong", text: s.name || s.mac }),
      h("span", { class: "muted", text: s.ip || "no IPv4" }),
      h("span", { text: s.rssi_dbm === null ? "RSSI n/a" : `RSSI ${s.rssi_dbm} dBm` })))) : null,
    x.relay.kind !== "ok" ? h("p", { class: "reason " + x.relay.kind, text: `Relay: ${x.relay.reason}` }) : null,
    h("p", { class: "help" }, tabLink("ap", "Radio metrics, stations and events →"))];
  });
  if (!NETWORK_ONLY) fillSlot(slotCard(glance, "rtk", "Base station"), o.rtk, () => {
    const x = o.rtk;
    const surveying = x.stage === "surveying" && x.survey_percent !== null;
    const sh = x.stream_health || {};
    const outs = [];
    if (sh.tcp_listening) outs.push("TCP");
    if (sh.ntrip_listening) outs.push("NTRIP");
    const outText = outs.length ? ` · ${outs.join("+")} listening` : "";
    const corrections = x.streaming
      ? `flowing${sh.data_age_s == null ? "" : ` (${sh.data_age_s.toFixed(1)} s old)`}${outText}`
      : (outs.length || x.listening) ? `no data${outText}` : "not streaming";
    const rcv = x.receiver;
    const receiver = !rcv ? "n/a" : [rcv.firmware,
      rcv.mode != null ? `mode ${rcv.mode}` : null,
      rcv.mean_accuracy_m != null ? `±${rcv.mean_accuracy_m} m${rcv.observations ? ` over ${rcv.observations} obs` : ""}` : null,
    ].filter(Boolean).join(" · ") || "n/a";
    const service = `${x.service}${!x.service_enabled ? "" : x.service_enabled === "enabled" ? " · enabled at boot" : " · not enabled at boot"}`;
    return [facts([
      ["Stage", x.title],
      ["Survey", x.survey_percent === null ? "" : `${x.survey_percent.toFixed(1)} %${x.survey_remaining_s ? `, ${fmtDuration(x.survey_remaining_s)} left` : ""}`],
      ["Service", service],
      ["Corrections", corrections],
      ["Receiver", receiver],
      ["Rovers connected", String(x.rovers.length)],
    ]),
    surveying ? h("div", { class: "progress-row" }, bar(x.survey_percent / 100)) : null,
    x.rovers.length ? h("ul", { class: "rows" }, ...x.rovers.map((r) => h("li", null,
      h("span", { class: "grow strong", text: r.name || r.remote }),
      badge(r.output === "ntrip" ? "NTRIP" : "TCP"),
      h("span", { class: "muted", text: r.remote })))) : null,
    h("p", { class: "help" }, tabLink("rtk", "Workflow and live stream →"))];
  });
  renderMachines(o.devices);
}

function pathRow(label, path) {
  const unknown = path.pending || path.ok === null;
  const kind = path.self ? "ok" : unknown ? "" : path.ok ? (path.loss_pct ? "warn" : "ok") : "error";
  const word = path.self ? "local" : path.pending ? "…" : unknown ? "not known" : path.ok ? "up" : "down";
  return [h("dt", { text: label }), h("dd", null, badge(word, kind), " ", path.self ? "this machine" : probeText(path))];
}

function renderMachines(d) {
  const node = $("machines");
  if (!node.firstChild) {
    node.append(h("div", { class: "card-head" }, h("h3", { text: "Machines" })),
      h("div", { class: "machines" }), h("p", { class: "help" }));
  }
  const [, list, note] = node.children;
  setIfChanged(list, d.machines, () => d.machines.map((m) => {
    const paths = h("dl", { class: "facts" });
    for (const lan of m.lan) paths.append(...pathRow(`LAN ${lan.address}`, lan));
    paths.append(...pathRow(`HaLow ${m.halow.address}`, m.halow));
    const panel = m.panel_status;
    paths.append(h("dt", { text: "Panel" }), h("dd", null,
      m.self ? null : badge(panel.pending ? "…" : panel.ok ? "up" : "down", panel.pending ? "" : panel.ok ? "ok" : "error"),
      m.self ? null : " ",
      h("a", { href: m.panel, target: "_blank", rel: "noopener noreferrer", text: m.panel.replace(/^https?:\/\/|\/$/g, "") })));
    return h("div", { class: "machine" },
      h("div", { class: "machine-head" }, h("strong", { text: m.name }), h("span", { class: "muted", text: m.hostname }), statusBadge(m.badge)),
      h("p", { class: "muted", text: m.role }),
      paths,
      m.badge.kind === "warn" || m.badge.kind === "error" ? reasonLine(m.badge) : null);
  }));
  note.textContent = (d.age_s === null ? "First measurement running; " : `Measured from this board ${Math.round(d.age_s)} s ago; `)
    + `refreshed every ${d.ttl_s} s. HaLow pings leave through br-ap only; LAN pings follow the routing table (wlan0).`;
}

// ---------------------------------------------------------------- Wi-Fi

function profileFits(profile, device) {
  if (profile.device) return profile.device === device.name;
  if (profile.mac) return profile.mac.toUpperCase() === device.mac.toUpperCase();
  if (profile.interface) return profile.interface === device.name;
  return true;
}

async function forgetProfile(profile) {
  if (!window.confirm(`Forget the saved network “${profile.name}”?`)) return;
  const error = await mutate("/api/wifi/forget", { uuid: profile.uuid }, `forget “${profile.name}”`);
  if (error) toast(error, "error");
}

function savedRow(profile) {
  const label = profile.ssid && profile.ssid !== profile.name ? `${profile.name} (${profile.ssid})` : profile.name;
  return h("li", null,
    h("span", { class: "grow" + (profile.device ? " strong" : ""), text: label }),
    profile.device ? badge("connected", "ok") : null,
    badge(profile.mac || profile.interface ? "bound to adapter" : "any adapter"),
    profile.autoconnect ? null : badge("no autoconnect", "warn"),
    h("button", { type: "button", class: "small danger", text: "Forget", onclick: () => forgetProfile(profile) }));
}

function openJoin(card, ssid, secure, hidden) {
  const s = card._s;
  s.ssid.value = ssid;
  s.pass.value = "";
  s.passField.hidden = !secure;
  s.hiddenBox.checked = hidden;
  setMsg(s.joinMsg, "");
  s.join.hidden = false;
  (ssid ? (secure ? s.pass : s.joinBtn) : s.ssid).focus();
  s.join.scrollIntoView({ block: "nearest" });
}

async function joinNetwork(card) {
  const s = card._s;
  const device = card.dataset.key;
  const ssid = s.ssid.value;
  s.joinBtn.disabled = true;
  setMsg(s.joinMsg, "Joining… this can take up to half a minute.", "progress");
  const error = await mutate("/api/wifi/join", {
    device, ssid, passphrase: s.passField.hidden ? "" : s.pass.value, hidden: s.hiddenBox.checked,
  }, `join “${ssid}” on ${device}`);
  s.joinBtn.disabled = false;
  if (error) {
    setMsg(s.joinMsg, error, "error");
    return;
  }
  s.pass.value = "";
  s.join.hidden = true;
}

async function scanNetworks(card) {
  const s = card._s;
  s.scanBtn.disabled = true;
  setMsg(s.scanMsg, "Scanning…", "progress");
  try {
    const result = await api("POST", "/api/wifi/scan", { device: card.dataset.key });
    setMsg(s.scanMsg, result.warning || (result.networks.length ? "" : "No networks found."), result.warning ? "error" : "");
    s.networks.replaceChildren(...result.networks.map((network) => h("li", null,
      h("span", { class: "grow" + (network.in_use ? " strong" : ""), text: network.ssid }),
      badge(network.security || "open", network.security ? "" : "warn"),
      h("span", { class: "muted", text: `${network.signal}%` }),
      network.in_use
        ? badge("connected", "ok")
        : h("button", { type: "button", class: "small", text: "Join",
            onclick: () => openJoin(card, network.ssid, Boolean(network.security), false) }))));
    s.networksTitle.hidden = result.networks.length === 0;
  } catch (err) {
    if (err.status !== 401) setMsg(s.scanMsg, err.message, "error");
  } finally {
    s.scanBtn.disabled = false;
  }
}

function createWifiCard() {
  const card = h("div", { class: "card" });
  const s = card._s = {};
  s.head = h("div", { class: "card-head" });
  s.info = h("p", { class: "muted" });
  s.scanBtn = h("button", { type: "button", class: "primary", text: "Scan", onclick: () => scanNetworks(card) });
  s.disconnectBtn = h("button", { type: "button", text: "Disconnect", onclick: () => deviceAction("disconnect", card.dataset.key) });
  s.scanMsg = h("p", { class: "msg", hidden: true });
  s.networksTitle = h("h4", { text: "Networks in range", hidden: true });
  s.networks = h("ul", { class: "rows" });

  const ssidId = nextId();
  const passId = nextId();
  s.ssid = h("input", { type: "text", id: ssidId, required: true, maxlength: 32, autocomplete: "off", autocapitalize: "none", spellcheck: "false" });
  const pass = passwordInput({ id: passId, minlength: 8, maxlength: 63 });
  s.pass = pass.input;
  s.passField = field("Passphrase", pass.row, "Leave blank for an open network, or to reuse the passphrase already saved for it.", passId);
  s.hiddenBox = h("input", { type: "checkbox" });
  s.joinBtn = h("button", { type: "submit", class: "primary", text: "Join" });
  s.joinMsg = h("p", { class: "msg", hidden: true });
  s.join = h("form", { hidden: true },
    h("h4", { text: "Join network" }),
    field("Network name (SSID)", s.ssid, null, ssidId),
    s.passField,
    h("div", { class: "field check" }, h("label", null, s.hiddenBox, "Hidden network (does not broadcast its name)")),
    h("div", { class: "actions" }, s.joinBtn,
      h("button", { type: "button", text: "Cancel", onclick: () => { s.join.hidden = true; s.pass.value = ""; } })),
    s.joinMsg);
  s.join.addEventListener("submit", (event) => {
    event.preventDefault();
    joinNetwork(card);
  });

  s.savedEmpty = h("p", { class: "muted", text: "No saved networks for this adapter." });
  s.saved = h("ul", { class: "rows" });
  card.append(s.head, s.info,
    h("div", { class: "actions" }, s.scanBtn,
      h("button", { type: "button", text: "Join other network…", onclick: () => openJoin(card, "", true, true) }),
      s.disconnectBtn),
    s.scanMsg, s.networksTitle, s.networks, s.join,
    h("h4", { text: "Saved networks" }), s.savedEmpty, s.saved);
  return card;
}

function updateWifiCard(card, device) {
  const s = card._s;
  setIfChanged(s.head, [device.name, device.state, device.state_code], () => [h("h3", { text: device.name }), stateBadge(device)]);
  const wifi = device.wifi || {};
  s.info.textContent = wifi.ssid ? `Connected to “${wifi.ssid}”, signal ${wifi.signal}%.` : "Not connected to a network.";
  s.disconnectBtn.hidden = !canDisconnect(device);
  const saved = state.saved.filter((profile) => profileFits(profile, device));
  s.savedEmpty.hidden = saved.length > 0;
  setIfChanged(s.saved, saved, () => saved.map(savedRow));
}

function renderWifi() {
  const stations = state.status.devices.filter((d) => d.type === "wifi" && d.managed);
  $("wifi-empty").hidden = stations.length > 0;
  syncCards($("wifi"), stations, (d) => d.name, createWifiCard, updateWifiCard);
  const orphans = state.saved.filter((profile) => !stations.some((device) => profileFits(profile, device)));
  $("wifi-other").hidden = orphans.length === 0;
  setIfChanged($("wifi-other-list"), orphans, () => orphans.map(savedRow));
}

// ---------------------------------------------------------------- interfaces

function selectedProfile(card) {
  const s = card._s;
  return s.profiles.find((profile) => profile.uuid === s.profile.value) || null;
}

function fillInterface(card) {
  const s = card._s;
  const profile = selectedProfile(card);
  if (!profile) return;
  const editable = profile.method === "auto" || profile.method === "manual";
  s.otherMethod.hidden = s.otherMethod.disabled = editable;
  if (!editable) {
    s.otherMethod.value = profile.method;
    s.otherMethod.textContent = `${profile.method} (not editable here)`;
  }
  s.method.value = profile.method;
  s.address.value = profile.address;
  s.prefix.value = profile.prefix === null ? "24" : String(profile.prefix);
  s.gateway.value = profile.gateway;
  s.dns.value = profile.dns.join(", ");
  s.metric.value = profile.metric === null ? "" : String(profile.metric);
  s.autoconnect.checked = profile.autoconnect;
  s.staticBox.hidden = s.method.value !== "manual";
  const notes = [];
  if (!profile.active) notes.push("This profile is not active: changes are saved and take effect when it is next activated.");
  if (profile.extra_addresses) notes.push(`This profile has ${profile.extra_addresses} more static address(es); applying keeps only the one shown.`);
  s.note.textContent = notes.join(" ");
  s.note.hidden = notes.length === 0;
  s.dirty = false;
}

async function loadInterface(card, preferActive) {
  const s = card._s;
  if (s.loading) return;
  s.loading = true;
  try {
    const result = await api("GET", "/api/interface?device=" + encodeURIComponent(card.dataset.key));
    const keep = s.profile.value;
    s.profiles = result.profiles;
    s.profile.replaceChildren(...s.profiles.map((profile) => h("option", {
      value: profile.uuid, text: profile.active ? `${profile.name} (active)` : profile.name })));
    if (!preferActive && s.profiles.some((profile) => profile.uuid === keep)) s.profile.value = keep;
    s.profileField.hidden = s.profiles.length < 2;
    s.form.hidden = s.profiles.length === 0;
    s.empty.hidden = s.profiles.length > 0;
    if (s.msg.classList.contains("ok")) setMsg(s.msg, "");
    fillInterface(card);
  } catch (err) {
    if (err.status !== 401) setMsg(s.msg, err.message, "error");
  } finally {
    s.loading = false;
  }
}

async function applyInterface(card) {
  const s = card._s;
  const device = card.dataset.key;
  const profile = selectedProfile(card);
  if (!profile) return;
  const method = s.method.value;
  if (method !== "auto" && method !== "manual") {
    setMsg(s.msg, "Choose DHCP or static to change this profile.", "error");
    return;
  }
  const metric = s.metric.value.trim();
  const body = {
    device, uuid: profile.uuid, method,
    metric: metric === "" ? null : Number(metric),
    autoconnect: s.autoconnect.checked,
  };
  if (method === "manual") {
    body.address = s.address.value.trim();
    body.prefix = Number(s.prefix.value);
    body.gateway = s.gateway.value.trim();
    body.dns = s.dns.value.split(/[\s,;]+/).filter(Boolean);
  }
  s.applyBtn.disabled = true;
  setMsg(s.msg, "Applying…", "progress");
  const error = await mutate("/api/interface", body, `IPv4 settings of ${device}`);
  s.applyBtn.disabled = false;
  if (error) {
    setMsg(s.msg, error, "error");
    return;
  }
  s.dirty = false;                // reloaded from the server once the change is confirmed or undone
  setMsg(s.msg, profile.active ? "Applied." : "Saved.", "ok");
}

function createInterfaceCard() {
  const card = h("div", { class: "card" });
  const s = card._s = { profiles: [], dirty: false, loading: false, activeUuid: undefined, epoch: -1 };
  const ids = { profile: nextId(), method: nextId(), address: nextId(), gateway: nextId(), dns: nextId(), metric: nextId() };
  s.head = h("div", { class: "card-head" });
  s.summary = h("p", { class: "muted" });
  s.empty = h("p", { class: "muted", hidden: true, text: "No saved profile applies to this device yet. Connect it (or join a network) first." });

  s.profile = h("select", { id: ids.profile });
  s.profile.addEventListener("change", () => fillInterface(card));
  s.profileField = field("Profile", s.profile, null, ids.profile);
  s.otherMethod = h("option", { hidden: true, disabled: true });
  s.method = h("select", { id: ids.method },
    h("option", { value: "auto", text: "Automatic (DHCP)" }),
    h("option", { value: "manual", text: "Static" }),
    s.otherMethod);
  s.method.addEventListener("change", () => { s.staticBox.hidden = s.method.value !== "manual"; });
  s.address = h("input", { type: "text", id: ids.address, inputmode: "decimal", placeholder: "IPv4 address", autocomplete: "off" });
  s.prefix = h("input", { type: "number", class: "narrow", min: 1, max: 32, step: 1, "aria-label": "Prefix length" });
  s.gateway = h("input", { type: "text", id: ids.gateway, inputmode: "decimal", placeholder: "none", autocomplete: "off" });
  s.dns = h("input", { type: "text", id: ids.dns, placeholder: "none", autocomplete: "off" });
  s.staticBox = h("div", null,
    field("Address / prefix length", h("div", { class: "inline" }, s.address, h("span", { text: "/" }), s.prefix), null, ids.address),
    field("Gateway", s.gateway, null, ids.gateway),
    field("DNS servers", s.dns, "IPv4 addresses separated by commas or spaces.", ids.dns));
  s.metric = h("input", { type: "number", id: ids.metric, min: 0, max: 4294967295, step: 1, placeholder: "default" });
  s.autoconnect = h("input", { type: "checkbox" });
  s.note = h("p", { class: "help", hidden: true });
  s.applyBtn = h("button", { type: "submit", class: "primary", text: "Apply" });
  s.form = h("form", { hidden: true, novalidate: "" },
    s.profileField,
    field("IPv4 method", s.method, null, ids.method),
    s.staticBox,
    field("Route metric", s.metric, "Lower wins when several interfaces have a default route. Blank uses the default.", ids.metric),
    h("div", { class: "field check" }, h("label", null, s.autoconnect, "Connect automatically")),
    s.note,
    h("div", { class: "actions" }, s.applyBtn,
      h("button", { type: "button", text: "Reset", onclick: () => { s.dirty = false; setMsg(s.msg, ""); loadInterface(card, false); } })));
  s.form.addEventListener("input", (event) => { if (event.target !== s.profile) s.dirty = true; });
  s.form.addEventListener("submit", (event) => {
    event.preventDefault();
    applyInterface(card);
  });
  s.msg = h("p", { class: "msg", hidden: true });
  card.append(s.head, s.summary, s.empty, s.form, s.msg);
  return card;
}

function updateInterfaceCard(card, device) {
  const s = card._s;
  setIfChanged(s.head, [device.name, device.type, device.state, device.state_code], () => [
    h("h3", { text: device.name }), badge(device.type), stateBadge(device),
  ]);
  s.summary.textContent = device.ipv4.addresses.length
    ? `Current IPv4: ${device.ipv4.addresses.join(", ")}${device.ipv4.gateway ? `, gateway ${device.ipv4.gateway}` : ""}`
    : "No IPv4 address at the moment.";
  // Reload the stored settings when the active profile changed or a change
  // finished, but never while the user is editing the form.
  if (!s.dirty && (s.activeUuid !== device.uuid || s.epoch !== changeEpoch)) {
    const preferActive = s.activeUuid !== device.uuid;
    s.activeUuid = device.uuid;
    s.epoch = changeEpoch;
    loadInterface(card, preferActive);
  }
}

function renderInterfaces() {
  const devices = state.status.devices.filter((d) => d.managed);
  $("interfaces-empty").hidden = devices.length > 0;
  syncCards($("interfaces"), devices, (d) => d.name, createInterfaceCard, updateInterfaceCard);
}

// ---------------------------------------------------------------- access points

const watchedRadios = new Set();  // radios whose apply job we are waiting for
let apTimer = null;
let apLoading = false;

async function loadAp() {
  if (apLoading) return;
  apLoading = true;
  clearTimeout(apTimer);
  apTimer = null;
  try {
    state.ap = await api("GET", "/api/ap");
    safely(renderAp);
  } catch (err) {
    if (err.status !== 0 && err.status !== 401) setMsg($("ap-error"), err.message, "error");
  } finally {
    apLoading = false;
  }
  // Poll quickly while a job runs, also across a dropped connection (an
  // access point restarting may be the very link the browser uses).
  if (view === "app" && ((state.ap && state.ap.busy) || watchedRadios.size)) {
    apTimer = setTimeout(loadAp, AP_JOB_POLL_MS);
  }
}

function buildRadioField(spec, inputs) {
  const id = nextId();
  const label = spec.label || spec.name;
  const help = spec.help ? h("p", { class: "help", text: spec.help }) : null;
  let input;
  let control;
  if (spec.type === "checkbox") {
    input = inputs[spec.name] = h("input", { type: "checkbox" });
    return h("div", { class: "field check" }, h("label", null, input, label), help);
  }
  if (spec.type === "select") {
    input = h("select", { id }, ...(spec.choices || []).map((choice) => h("option", {
      value: String(choice.value), text: choice.label === undefined ? String(choice.value) : choice.label })));
    control = input;
  } else if (spec.type === "password") {
    const password = passwordInput({ id, minlength: spec.minlength, maxlength: spec.maxlength });
    input = password.input;
    control = password.row;
  } else if (spec.type === "number") {
    input = h("input", { type: "number", id, min: spec.min, max: spec.max, step: spec.step === undefined ? "any" : spec.step });
    control = spec.unit ? h("div", { class: "inline" }, input, h("span", { class: "unit muted", text: spec.unit })) : input;
  } else {
    input = h("input", { type: "text", id, minlength: spec.minlength, maxlength: spec.maxlength, autocomplete: "off", autocapitalize: "none", spellcheck: "false" });
    control = input;
  }
  if (spec.required) input.required = true;
  inputs[spec.name] = input;
  return h("div", { class: "field" }, h("label", { for: id, text: label }), control, help);
}

function writeRadioField(spec, input, value) {
  if (spec.type === "checkbox") {
    input.checked = Boolean(value);
    return;
  }
  const text = value === null || value === undefined ? "" : String(value);
  if (spec.type === "select" && !Array.from(input.options).some((option) => option.value === text)) {
    // Keep a stored value the backend no longer offers visible instead of silently switching.
    input.append(h("option", { value: text, text: text === "" ? "(not set)" : `${text} (current)` }));
  }
  input.value = text;
}

function readRadioField(spec, input) {
  if (spec.type === "checkbox") return input.checked;
  if (spec.type === "number") return input.value.trim() === "" ? null : Number(input.value);
  return input.value;
}

function fillRadio(card) {
  const s = card._s;
  const values = s.radio.values || {};
  for (const spec of s.fields) writeRadioField(spec, s.inputs[spec.name], values[spec.name]);
  s.dirty = false;
}

async function submitRadio(card) {
  const s = card._s;
  const radio = card.dataset.key;
  const values = {};
  for (const spec of s.fields) values[spec.name] = readRadioField(spec, s.inputs[spec.name]);
  s.fieldset.disabled = true;
  setMsg(s.msg, "Applying…", "progress");
  try {
    const result = await api("POST", "/api/ap/apply", { radio, values });
    s.watching = result.job.id;
    watchedRadios.add(radio);
    loadAp();
  } catch (err) {
    s.fieldset.disabled = !s.radio.available;
    if (err.status !== 401) setMsg(s.msg, err.message, "error");
  }
}

async function restartRadio(card) {
  const s = card._s;
  const radio = card.dataset.key;
  s.fieldset.disabled = true;
  setMsg(s.msg, "Restarting…", "progress");
  try {
    await api("POST", "/api/ap/restart", { radio });
    watchedRadios.add(radio);
    loadAp();
  } catch (err) {
    s.fieldset.disabled = !s.radio.available;
    if (err.status !== 401) setMsg(s.msg, err.message, "error");
  }
}

async function kickStation(radio, mac) {
  try {
    await api("POST", "/api/ap/station", { radio, mac });
    loadAp();
  } catch (err) {
    if (err.status !== 401) setMsg($("ap-error"), err.message, "error");
  }
}

function createRadioCard() {
  const card = h("div", { class: "card" });
  const s = card._s = { radio: null, schema: null, fields: [], inputs: {}, dirty: false, watching: null };
  s.head = h("div", { class: "card-head" });
  s.note = h("p", { class: "msg", hidden: true });
  s.detail = h("p", { class: "muted" });
  s.clients = h("div");
  s.fieldsBox = h("div");
  s.fieldset = h("fieldset", null, s.fieldsBox,
    h("div", { class: "actions" },
      h("button", { type: "submit", class: "primary", text: "Save" }),
      h("button", { type: "button", text: "Reset", onclick: () => { fillRadio(card); setMsg(s.msg, ""); } }),
      h("button", { type: "button", text: "Restart access point", onclick: () => restartRadio(card) })));
  s.form = h("form", null, s.fieldset);
  s.form.addEventListener("input", () => { s.dirty = true; });
  s.form.addEventListener("submit", (event) => {
    event.preventDefault();
    submitRadio(card);
  });
  s.msg = h("p", { class: "msg", hidden: true });
  card.append(s.head, s.note, s.detail, h("h4", { text: "Clients" }), s.clients, h("h4", { text: "Settings" }), s.form, s.msg);
  return card;
}

function updateRadioCard(card, radio) {
  const s = card._s;
  const status = radio.state || {};
  const clients = status.clients || [];
  const fields = radio.fields || [];
  const job = (state.ap.jobs || {})[radio.id];
  const running = Boolean(job) && job.state === "running";
  s.radio = radio;

  setIfChanged(s.head, [radio.label, radio.kind, status.running], () => [
    h("h3", { text: radio.label || radio.id }),
    badge(radio.kind === "halow" ? "Wi-Fi HaLow" : "Wi-Fi"),
    status.running ? badge("running", "ok") : badge("stopped"),
  ]);
  setMsg(s.note, radio.note, radio.available ? "" : "error");
  s.detail.textContent = status.detail || "";
  s.detail.hidden = !status.detail;
  setIfChanged(s.clients, clients, () => {
    if (!clients.length) return [h("p", { class: "muted", text: "No clients connected." })];
    // HaLow radios report no signal here (their metrics are in the HaLow cards above).
    const signal = clients.some((client) => client.signal);
    const headings = ["MAC", "IP", signal ? "Signal" : null, "Action"].filter(Boolean);
    const rows = clients.map((client) => {
      const cells = [
        h("td", { text: client.mac || "" }),
        h("td", { text: client.ip || "" }),
      ];
      if (signal) cells.push(h("td", { text: client.signal ? String(client.signal) : "" }));
      cells.push(h("td", null, h("button", {
        type: "button", text: "Disconnect",
        onclick: () => kickStation(radio.id, client.mac),
      })));
      return h("tr", null, ...cells);
    });
    return [h("table", null,
      h("thead", null, h("tr", null, ...headings.map((t) => h("th", { text: t })))),
      h("tbody", null, ...rows))];
  });

  const schema = JSON.stringify(fields);
  if (schema !== s.schema && (!s.dirty || s.schema === null)) {
    s.schema = schema;
    s.fields = fields;
    s.inputs = {};
    s.fieldsBox.replaceChildren(...fields.map((spec) => buildRadioField(spec, s.inputs)));
    fillRadio(card);
  } else if (!s.dirty && !running && s.watching === null && !card.contains(document.activeElement)) {
    fillRadio(card);
  }

  if (running) {
    s.watching = job.id;
    watchedRadios.add(radio.id);
    setMsg(s.msg, `Applying… ${job.elapsed} s (this can take about half a minute)`, "progress");
  } else if (job && s.watching === job.id) {
    s.watching = null;
    watchedRadios.delete(radio.id);
    if (job.state === "error") {
      setMsg(s.msg, job.error, "error");   // the backend's message, verbatim
    } else {
      fillRadio(card);
      setMsg(s.msg, "Saved.", "ok");
    }
  }
  s.fieldset.disabled = !radio.available || s.watching !== null;
}

function renderAp() {
  const ap = state.ap;
  setMsg($("ap-error"), ap.error, "error");
  const relay = ap.relay;
  $("relay").hidden = !relay;
  setIfChanged($("relay"), relay, () => (relay ? [
    h("strong", { text: "LAN relay " }),
    relay.active ? badge("active", "ok") : badge("inactive"),
    relay.uplink ? ` uplink ${relay.uplink}` : "",
    relay.mode ? ` · ${relay.mode}${relay.server ? " " + relay.server : ""}` : "",
    relay.detail ? ` — ${relay.detail}` : "",
  ] : []));
  syncCards($("radios"), ap.radios || [], (radio) => String(radio.id), createRadioCard, updateRadioCard);
}

// ---------------------------------------------------------------- HaLow metrics

const EVENT_LABELS = {
  "connected": ["connected", "ok"], "associated": ["associated", "ok"], "disconnected": ["disconnected", "warn"],
  "left": ["left", "warn"], "ap-enabled": ["AP enabled", "ok"], "ap-disabled": ["AP disabled", "error"],
  "service-started": ["service started", ""], "service-stopped": ["service stopped", "warn"],
  "service-failed": ["service failed", "error"],
};

async function loadHalow() {
  if (halowLoading) return;
  halowLoading = true;
  try {
    state.halow = await api("GET", "/api/halow", null, 20000);
    setMsg($("halow-error"), state.halow.error, "error");
    safely(renderHalow);
  } catch (err) {
    if (err.status !== 0 && err.status !== 401) setMsg($("halow-error"), err.message, "error");
  } finally {
    halowLoading = false;
  }
}

let relayLoading = false;

async function loadRelay() {
  if (relayLoading) return;
  relayLoading = true;
  try {
    const data = await api("GET", "/api/relay", null, 10000);
    const input = $("relay-server");
    if (document.activeElement !== input) input.value = (data.settings || {}).server || "";
  } catch (err) {
    if (err.status !== 401) setMsg($("relay-msg"), err.message, "error");
  } finally {
    relayLoading = false;
  }
}

// rows: [{label, count, note}]; bars are shares of the total.
function histogram(rows, empty) {
  const total = rows.reduce((sum, row) => sum + row.count, 0);
  if (!total) return h("p", { class: "muted", text: empty });
  return h("div", { class: "hist" }, ...rows.filter((row) => row.count > 0).map((row) => h("div", { class: "hist-row" },
    h("span", { class: "hist-label", text: row.label }),
    bar(row.count / total),
    h("span", { class: "hist-value", text: `${(100 * row.count / total).toFixed(1)} % · ${row.note}` }))));
}

function windowText(x) {
  return x.window_s === null ? "since the radio started; deltas follow" : `last ${Math.round(x.window_s)} s`;
}

function createStationCard() {
  const card = h("div", { class: "card" });
  card._s = { head: h("div", { class: "card-head" }), body: h("div") };
  card.append(card._s.head, card._s.body);
  return card;
}

function updateStationCard(card, s) {
  const x = state.halow;
  const rssiKind = s.rssi_dbm === null ? "" : s.rssi_dbm >= -80 ? "ok" : s.rssi_dbm >= -95 ? "warn" : "error";
  setIfChanged(card._s.head, [s.name, s.mac, s.authorized, s.rssi_dbm], () => [
    h("h3", { text: s.name || s.mac }),
    badge(s.authorized ? "associated" : "not authorized", s.authorized ? "ok" : "warn"),
    badge(s.rssi_dbm === null ? "RSSI n/a" : `${s.rssi_dbm} dBm`, rssiKind),
  ]);
  setIfChanged(card._s.body, [s, x.window_s], () => {
    const pairs = s.tx_mcs_window || s.tx_mcs_total || [];
    const attempts = pairs.reduce((sum, p) => sum + p[1], 0);
    const successes = pairs.reduce((sum, p) => sum + p[0], 0);
    const counter = (total, delta) => (total === null ? "n/a" : `${delta === null ? "…" : delta} in window · ${total} total`);
    return [facts([
      ["MAC", s.mac],
      ["IPv4", s.ip || "none seen on br-ap"],
      ["AID", na(s.aid)],
      ["RSSI", s.rssi_dbm === null ? "n/a (the driver reports no reading for this station)" : `${s.rssi_dbm} dBm`],
      ["Connected for", s.connected_s === null ? "n/a" : fmtUptime(s.connected_s)],
      ["Last frame", s.inactive_ms === null ? "n/a" : `${(s.inactive_ms / 1000).toFixed(1)} s ago`],
      ["Traffic", `RX ${fmtBytes(s.rx_bytes)} · TX ${fmtBytes(s.tx_bytes)}`],
      ["Throughput", s.rx_bps === null ? "collecting…" : `RX ${fmtRate(s.rx_bps)} · TX ${fmtRate(s.tx_bps)}`],
      ["TX retries", counter(s.tx_retries, s.tx_retries_window)],
      ["TX failed", counter(s.tx_failed, s.tx_failed_window)],
      ["Rate control", attempts ? `${(100 * successes / attempts).toFixed(1)} % of ${attempts} TX attempts succeeded` : "no TX attempts"],
    ]),
    h("h4", { text: `TX MCS, rate controller (${s.tx_mcs_window ? windowText(x) : "since association"})` }),
    histogram(pairs.map((p, i) => ({ label: `MCS ${i}`, count: p[1],
      note: `${p[1]} tries, ${p[1] ? Math.round(100 * p[0] / p[1]) : 0} % ok` })), "No TX attempts in this window."),
    h("p", { class: "help", text: "RX MCS: n/a (the firmware does not report the MCS of received frames)." })];
  });
}

function renderHalow() {
  const x = state.halow;
  const cards = $("halow-cards");
  fillSlot(slotCard(cards, "radio", "HaLow radio (halow0)"), x, () => {
    const r = x.radio;
    const c = x.counters;
    const count = (key) => (c ? (c[key].window === null ? c[key].total : c[key].window) : null);
    const rx = count("rx_total");
    const fcs = count("rx_fcs_fail");
    const mcs = x.tx_mcs ? (x.tx_mcs.window || x.tx_mcs.total) : [];
    const retries = x.retries ? (x.retries.window || x.retries.total) : [];
    return [facts([
      ["Network", x.ap.ssid ? `${x.ap.ssid} · ${x.ap.bssid}` : "n/a"],
      ["hostapd", x.ap.state || "not answering"],
      ["Channel", x.channel ? channelText(x.channel) : "n/a"],
      ["TX power", x.tx_power_dbm === null ? "n/a" : `${x.tx_power_dbm} dBm (configured limit)`],
      ["Noise floor", r ? na(r.noise_dbm, " dBm") : "n/a"],
      ["Chip temperature", r ? na(r.temperature_c, " °C") : "n/a"],
      ["Counters", c ? windowText(x) : "n/a"],
      ["RX frames", c ? `${rx} · FCS failures ${fcs}${rx ? ` (${(100 * fcs / rx).toFixed(1)} %)` : ""}` : "n/a"],
      ["TX frames", c ? `${count("tx_total")} · ACK timeouts ${count("tx_ack_timeout")} · expired ${count("tx_lifetime_expired")}` : "n/a"],
      ["Beacons sent", c ? `${count("beacons_tx")} · expired ${count("beacons_expired")}` : "n/a"],
    ]),
    h("h4", { text: `TX MCS, all stations (${windowText(x)})` }),
    histogram(mcs.map((n, i) => ({ label: `MCS ${i}`, count: n, note: String(n) })), "No frames sent in this window."),
    h("h4", { text: `Retries needed per frame (${windowText(x)})` }),
    histogram(retries.map((n, i) => ({ label: `${i}`, count: n, note: String(n) })), "No frames sent in this window."),
    h("p", { class: "help", text: "RX MCS: n/a (not reported by this firmware). Source: morse_cli stats and channel; "
      + "iw's link numbers for this radio are driver placeholders and are not shown." })];
  });
  const relay = x.relay;
  fillSlot(slotCard(cards, "relay", "LAN relay (br-ap)"), relay, () => [
    h("ul", { class: "rows" }, ...relay.checks.map((check) => h("li", null,
      h("span", { class: "grow", text: check.label }),
      check.detail ? h("span", { class: "muted", text: check.detail }) : null,
      badge(check.ok ? "ok" : "fail", check.ok ? "ok" : "error")))),
    h("h4", { text: "Clients" }),
    relay.clients.length ? table(["Device", "IPv4", "Route", "Proxy"], relay.clients.map((client) => [
      client.name || client.mac, client.ip || "none",
      badge(client.route ? "yes" : "missing", client.route ? "ok" : "error"),
      badge(client.proxy ? "yes" : "missing", client.proxy ? "ok" : "error")])) : h("p", { class: "muted", text: "No clients." }),
    facts([
      [`Proxy ARP on ${relay.uplink || "uplink"}`, relay.proxy_entries.join(", ") || "none"],
      ["Host routes on br-ap", relay.host_routes.join(", ") || "none"],
    ]),
  ]);
  const names = Object.fromEntries(x.stations.map((s) => [s.mac, s.name || s.mac]));
  const events = { badge: null, events: x.events, names };
  fillSlot(slotCard(cards, "events", "Association events"), events, () => [
    x.events.length ? h("ul", { class: "rows" }, ...x.events.map((e) => {
      const [label, kind] = EVENT_LABELS[e.kind] || [e.kind, ""];
      return h("li", null,
        h("span", { class: "muted event-time", text: fmtTime(e.at) }),
        badge(label, kind),
        h("span", { class: "grow", text: e.mac ? `${names[e.mac] || e.mac}${names[e.mac] ? ` (${e.mac})` : ""}` : e.text }));
    })) : h("p", { class: "muted", text: "No association events in the recent journal." }),
    h("p", { class: "help", text: "From the netpanel-ap@halow0 journal, newest first." }),
  ]);
  $("halow-stations-empty").hidden = x.stations.length > 0;
  syncCards($("halow-stations"), x.stations, (s) => s.mac, createStationCard, updateStationCard);
}

// ---------------------------------------------------------------- base station
//
// The tab polls /api/rtk only while it is shown (fast while an action runs).
// Its cards are built once, so forms keep what the user typed; refreshes only
// replace read-only parts whose data changed.

let rtkTimer = null;
let rtkLoading = false;
let rtkWatching = null;            // id of the job this page started and has not reported yet
let rtk = null;                    // the tab's persistent elements

const STAGE_BADGES = {
  "no-position": ["no position", "error"],
  "surveying": ["surveying", "warn"],
  "survey-complete": ["survey complete", "ok"],
  "locked-awaiting-power-cycle": ["power cycle needed", "warn"],
  "verified": ["verified", "ok"],
};
const MESSAGE_NAMES = {
  1005: "Station position (ARP)", 1006: "Station position + height", 1019: "GPS ephemeris",
  1020: "GLONASS ephemeris", 1033: "Receiver/antenna description", 1042: "BeiDou ephemeris",
  1044: "QZSS ephemeris", 1045: "Galileo F/NAV ephemeris", 1046: "Galileo I/NAV ephemeris",
  1230: "GLONASS code-phase biases",
};
const MSM_SYSTEMS = { 107: "GPS", 108: "GLONASS", 109: "Galileo", 110: "SBAS", 111: "QZSS", 112: "BeiDou", 113: "NavIC" };
const CNR_MAX = 55;

function messageName(type) {
  if (MESSAGE_NAMES[type]) return MESSAGE_NAMES[type];
  const system = MSM_SYSTEMS[Math.floor(type / 10)];
  return system && type % 10 >= 1 && type % 10 <= 7 ? `${system} MSM${type % 10} observations` : "";
}

function fmtDuration(seconds) {
  seconds = Math.max(0, Math.round(seconds));
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  if (hours) return `${hours} h ${String(minutes).padStart(2, "0")} min`;
  return minutes ? `${minutes} min` : `${seconds} s`;
}

function fmtAge(seconds) {
  return seconds === null || seconds === undefined ? "" : `${fmtDuration(seconds)} ago`;
}

function fmtTime(value) {
  if (value === null || value === undefined || value === "") return "";
  const date = typeof value === "number" ? new Date(value * 1000) : new Date(value);
  return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString();
}

function cnrKind(cnr) {
  if (cnr === null || cnr === undefined) return "none";
  return cnr >= 40 ? "good" : cnr >= 30 ? "fair" : "weak";
}

function bar(fraction, kind) {
  const fill = h("span", { class: "fill " + (kind || "") });
  fill.style.width = `${Math.max(0, Math.min(1, fraction)) * 100}%`;   // CSSOM: allowed by the CSP
  return h("span", { class: "bar" }, fill);
}

function table(headings, rows) {
  return h("div", { class: "table-scroll" }, h("table", null,
    h("thead", null, h("tr", null, ...headings.map((t) => h("th", { text: t })))),
    h("tbody", null, ...rows.map((cells) => h("tr", null, ...cells.map((cell) =>
      cell instanceof Node ? h("td", null, cell) : h("td", { text: cell === null || cell === undefined ? "" : String(cell) })))))));
}

function resetRtk() {
  if (rtk) $("rtk-cards").replaceChildren();
  rtk = null;
  rtkWatching = null;
  setMsg($("rtk-error"), "");
  setMsg($("rtk-job"), "");
}

async function loadRtk() {
  if (rtkLoading) return;
  rtkLoading = true;
  clearTimeout(rtkTimer);
  rtkTimer = null;
  try {
    state.rtk = await api("GET", "/api/rtk");
    safely(renderRtk);
  } catch (err) {
    if (err.status !== 0 && err.status !== 401) setMsg($("rtk-error"), err.message, "error");
  } finally {
    rtkLoading = false;
  }
  if (view === "app" && currentTab === "rtk" && !document.hidden) {
    const busy = (state.rtk && state.rtk.busy) || rtkWatching !== null;
    rtkTimer = setTimeout(loadRtk, busy ? 1000 : 3000);
  }
}

// Start an action; the job's progress and outcome are shown by renderRtk.
async function rtkAction(path, body, button) {
  if (button) button.disabled = true;
  try {
    const result = await api("POST", path, body);
    rtkWatching = result.job.id;
    setMsg($("rtk-job"), `${result.job.label}…`, "progress");
    loadRtk();
    return true;
  } catch (err) {
    if (err.status !== 401) {
      setMsg($("rtk-job"), err.message, "error");
      toast(err.message, "error");
    }
    return false;
  } finally {
    if (button) button.disabled = false;
  }
}

function buildRtk() {
  const r = {};
  const card = (title, ...children) => h("div", { class: "card" }, h("div", { class: "card-head" }, h("h3", { text: title })), ...children);

  // workflow
  r.stageBadge = h("span");
  r.title = h("p", { class: "strong" });
  r.progress = h("div", { class: "progress-row" });
  r.workflowFacts = h("div");
  r.next = h("p", { class: "next" });
  r.lastError = h("p", { class: "msg error", hidden: true });
  const workflow = card("Workflow", r.title, r.progress, r.workflowFacts, h("h4", { text: "Next step" }), r.next, r.lastError);
  workflow.querySelector(".card-head").append(r.stageBadge);

  // actions
  const button = (text, onclick, cls) => h("button", { type: "button", class: cls || "", text, onclick });
  r.refreshBtn = button("Refresh survey status", (e) => rtkAction("/api/rtk/action", { action: "survey_status" }, e.target));
  r.statusBtn = button("Read receiver status", (e) => rtkAction("/api/rtk/action", { action: "receiver_status" }, e.target));
  r.lockBtn = button("Lock surveyed position", (e) => {
    if (!window.confirm("Store the survey mean as the fixed base position?\n\nThis writes the receiver's flash and ends the survey. "
      + "Afterwards this board must be hard power-cycled before streaming can start.")) return;
    rtkAction("/api/rtk/action", { action: "lock_survey" }, e.target);
  }, "primary");
  r.attest = h("input", { type: "checkbox" });
  r.attestRow = h("div", { class: "field check" }, h("label", null, r.attest,
    "I confirm this board was completely without power (unplugged) after the lock, so the receiver lost power too."));
  r.verifyBtn = button("Verify and start streaming", (e) => rtkAction("/api/rtk/action", { action: "verify", attest: r.attest.checked }, e.target), "primary");
  r.verifyBox = h("div", null, r.attestRow, h("div", { class: "actions" }, r.verifyBtn));
  r.startBtn = button("Start", (e) => rtkAction("/api/rtk/action", { action: "service", verb: "start" }, e.target), "primary");
  r.restartBtn = button("Restart", (e) => rtkAction("/api/rtk/action", { action: "service", verb: "restart" }, e.target));
  r.stopBtn = button("Stop", (e) => {
    if (!window.confirm("Stop the base service? Rovers lose RTK corrections until it is started again.")) return;
    rtkAction("/api/rtk/action", { action: "service", verb: "stop" }, e.target);
  }, "danger");
  r.rtcmBtn = button("Re-apply RTCM settings", (e) => {
    if (!window.confirm("Re-apply the receiver's RTCM output settings (MSM, 1005, ephemeris)? The base position is not changed; "
      + "streaming pauses for a few seconds.")) return;
    rtkAction("/api/rtk/action", { action: "rtcm_only" }, e.target);
  });
  r.enableBtn = button("Enable at boot", (e) => rtkAction("/api/rtk/action", { action: "service", verb: "enable" }, e.target));
  r.disableBtn = button("Disable at boot", (e) => rtkAction("/api/rtk/action", { action: "service", verb: "disable" }, e.target));
  r.serviceRow = h("div", { class: "actions" }, r.startBtn, r.restartBtn, r.stopBtn, r.rtcmBtn, r.enableBtn, r.disableBtn);

  const hoursId = nextId();
  const confirmId = nextId();
  r.hours = h("select", { id: hoursId });
  r.surveyConfirm = h("input", { type: "text", id: confirmId, autocomplete: "off", autocapitalize: "characters", spellcheck: "false", placeholder: "SURVEY" });
  r.surveyBtn = h("button", { type: "submit", class: "danger", text: "Start survey" });
  r.surveyForm = h("form", null,
    h("p", { class: "help", text: "Discards the current survey and any locked position; the receiver starts averaging from scratch. "
      + "Longer surveys give a more accurate base position. Do not move the antenna while it runs." }),
    field("Duration", r.hours, null, hoursId),
    field("Type SURVEY to confirm", r.surveyConfirm, null, confirmId),
    h("div", { class: "actions" }, r.surveyBtn));
  r.surveyForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const ok = await rtkAction("/api/rtk/action", { action: "start_survey", hours: Number(r.hours.value), confirm: r.surveyConfirm.value.trim() }, r.surveyBtn);
    if (ok) r.surveyConfirm.value = "";
  });

  const ids = { mode: nextId(), a: nextId(), b: nextId(), c: nextId(), source: nextId() };
  r.knownMode = h("select", { id: ids.mode },
    h("option", { value: "geodetic", text: "Latitude / longitude / ellipsoidal height" }),
    h("option", { value: "ecef", text: "ECEF X / Y / Z" }));
  r.knownInputs = [ids.a, ids.b, ids.c].map((id) => h("input", { type: "text", id, inputmode: "decimal", autocomplete: "off", spellcheck: "false" }));
  r.knownLabels = [ids.a, ids.b, ids.c].map((id) => h("label", { for: id }));
  r.knownSource = h("input", { type: "text", id: ids.source, maxlength: 200, autocomplete: "off", placeholder: "e.g. OPUS solution 2026-12-01, antenna ARP" });
  r.knownBtn = h("button", { type: "submit", class: "danger", text: "Lock these coordinates" });
  const labelKnown = () => {
    const names = r.knownMode.value === "ecef" ? ["X (m)", "Y (m)", "Z (m)"] : ["Latitude (°, north positive)", "Longitude (°, east positive)", "Ellipsoidal height (m)"];
    r.knownLabels.forEach((label, i) => { label.textContent = names[i]; });
  };
  r.knownMode.addEventListener("change", labelKnown);
  labelKnown();
  r.knownForm = h("form", { novalidate: "" },
    h("p", { class: "help", text: "For an antenna position measured independently (for example by a surveyor or OPUS). "
      + "This ends any running survey and replaces the locked position; a power cycle and Verify follow." }),
    field("Coordinates", r.knownMode, null, ids.mode),
    ...r.knownInputs.map((input, i) => h("div", { class: "field" }, r.knownLabels[i], input)),
    field("Source of these coordinates (required)", r.knownSource, null, ids.source),
    h("div", { class: "actions" }, r.knownBtn));
  r.knownForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const values = r.knownInputs.map((input) => input.value.trim());
    const ecef = r.knownMode.value === "ecef";
    const body = ecef
      ? { action: "lock_known", mode: "ecef", x: values[0], y: values[1], z: values[2], source: r.knownSource.value }
      : { action: "lock_known", mode: "geodetic", lat: values[0], lon: values[1], height: values[2], source: r.knownSource.value };
    const where = ecef ? `ECEF ${values.join(", ")}` : `${values[0]}°, ${values[1]}°, ${values[2]} m`;
    if (!window.confirm(`Lock the base at ${where}?\n\nThis ends any running survey and writes the receiver's flash. `
      + "Wrong coordinates give every rover a wrong position.")) return;
    await rtkAction("/api/rtk/action", body, r.knownBtn);
  });

  r.receiverFacts = h("div");
  const actions = card("Actions",
    h("div", { class: "actions" }, r.refreshBtn, r.statusBtn),
    r.lockRow = h("div", { class: "actions" }, r.lockBtn),
    r.verifyBox,
    r.serviceRow,
    h("details", null, h("summary", { text: "Start a new survey" }), r.surveyForm),
    h("details", null, h("summary", { text: "Lock known coordinates" }), r.knownForm),
    h("h4", { text: "Receiver (last read)" }), r.receiverFacts);

  // positions
  r.positions = h("div");
  const positions = card("Position", r.positions);

  // live
  r.liveBadge = h("span");
  r.liveFacts = h("div");
  r.constellations = h("div");
  r.rates = h("div");
  r.clients = h("div");
  const live = card("Live stream", r.liveFacts, h("h4", { text: "Satellites and signal strength (C/N0)" }), r.constellations,
    h("h4", { text: "Connected rovers" }), r.clients, h("h4", { text: "Messages" }), r.rates);
  live.querySelector(".card-head").append(r.liveBadge);

  // stream settings
  const sid = { port: nextId(), mount: nextId(), user: nextId(), pass: nextId(), access: nextId() };
  r.sNtrip = h("input", { type: "checkbox" });
  r.sPort = h("input", { type: "number", id: sid.port, min: 1024, max: 65535, step: 1 });
  r.sMount = h("input", { type: "text", id: sid.mount, maxlength: 64, autocomplete: "off", autocapitalize: "none", spellcheck: "false" });
  r.sAuth = h("input", { type: "checkbox" });
  r.sUser = h("input", { type: "text", id: sid.user, maxlength: 64, autocomplete: "off", autocapitalize: "none", spellcheck: "false" });
  const pass = passwordInput({ id: sid.pass, maxlength: 64 });
  r.sPass = pass.input;
  r.sTcp = h("input", { type: "checkbox" });
  r.sAccess = h("select", { id: sid.access });
  r.sAuthBox = h("div", null, field("User name", r.sUser, null, sid.user),
    field("Password", pass.row, "Letters, digits, '.', '_' and '-' only. Leave blank to keep the stored password.", sid.pass));
  r.sNtripBox = h("div", null,
    field("Caster port", r.sPort, null, sid.port),
    field("Mountpoint", r.sMount, "Letters, digits, '.', '_' and '-'.", sid.mount),
    h("div", { class: "field check" }, h("label", null, r.sAuth, "Require a user name and password")),
    r.sAuthBox);
  r.sSave = h("button", { type: "submit", class: "primary", text: "Save" });
  r.streamForm = h("form", { novalidate: "" },
    h("div", { class: "field check" }, h("label", null, r.sNtrip, "NTRIP caster")),
    r.sNtripBox,
    h("div", { class: "field check" }, h("label", null, r.sTcp, `Raw RTCM3 over TCP (port 5017) for the network`)),
    field("Who may connect", r.sAccess, "Port 5017 always runs on this board itself; the panel's live view reads it.", sid.access),
    h("div", { class: "actions" }, r.sSave,
      h("button", { type: "button", text: "Reset", onclick: () => { fillStream(); } })));
  r.streamDirty = false;
  const toggles = () => {
    r.sNtripBox.hidden = !r.sNtrip.checked;
    r.sAuthBox.hidden = !r.sAuth.checked;
  };
  r.streamForm.addEventListener("input", () => { r.streamDirty = true; toggles(); });
  r.streamForm.addEventListener("change", toggles);
  r.toggles = toggles;
  r.streamForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const values = {
      ntrip_enabled: r.sNtrip.checked,
      ntrip_port: Number(r.sPort.value),
      mountpoint: r.sMount.value.trim(),
      ntrip_user: r.sAuth.checked ? r.sUser.value.trim() : "",
      ntrip_password: r.sAuth.checked ? (r.sPass.value === "" ? null : r.sPass.value) : "",
      tcp_lan_enabled: r.sTcp.checked,
      access: r.sAccess.value,
    };
    const active = state.rtk && state.rtk.service && state.rtk.service.state === "active";
    if (active && !window.confirm("Saving restarts the base service; connected rovers reconnect after a few seconds.")) return;
    if (await rtkAction("/api/rtk/stream", { values }, r.sSave)) {
      r.streamDirty = false;
      r.sPass.value = "";
    }
  });
  r.urls = h("div");
  r.outputs = h("div");
  const stream = card("Stream settings", h("h4", { text: "Addresses for the rover" }), r.urls, r.outputs,
    h("h4", { text: "Settings" }), r.streamForm);

  // service
  r.serviceBadge = h("span");
  r.serviceFacts = h("div");
  r.log = h("pre", { class: "log" });
  const service = card("Service", r.serviceFacts, h("h4", { text: "Recent log" }), r.log);
  service.querySelector(".card-head").append(r.serviceBadge);

  $("rtk-cards").replaceChildren(workflow, actions, live, positions, stream, service);
  return r;
}

function fillStream() {
  const config = state.rtk.stream;
  rtk.sNtrip.checked = config.ntrip_enabled;
  rtk.sPort.value = String(config.ntrip_port);
  rtk.sMount.value = config.mountpoint;
  rtk.sAuth.checked = Boolean(config.ntrip_user);
  rtk.sUser.value = config.ntrip_user;
  rtk.sPass.value = "";
  rtk.sPass.placeholder = config.ntrip_password_set ? "unchanged" : "";
  rtk.sTcp.checked = config.tcp_lan_enabled;
  rtk.sAccess.value = config.access;
  rtk.streamDirty = false;
  rtk.toggles();
}

function renderRtk() {
  const data = state.rtk;
  if (!data.available) {
    setMsg($("rtk-error"), data.error, "error");
    $("rtk-cards").hidden = true;
    return;
  }
  $("rtk-cards").hidden = false;
  setMsg($("rtk-error"), data.error, "error");
  if (!data.workflow) return;              // the status itself could not be read
  if (!rtk) {
    rtk = buildRtk();
    rtk.hours.replaceChildren(...data.survey_hours.map((hours) => h("option", { value: String(hours), text: `${hours} hours` })));
    rtk.hours.value = data.survey_hours.includes(12) ? "12" : String(data.survey_hours[0]);
    rtk.sAccess.replaceChildren(...data.access_choices.map((choice) => h("option", { value: choice.value, text: choice.label })));
    fillStream();
  }
  const wf = data.workflow;
  const service = data.service;
  const busy = data.busy;

  // ---- job
  const job = data.job;
  if (job && job.state === "running") {
    setMsg($("rtk-job"), `${job.label}… ${job.elapsed} s`, "progress");
  } else if (job && rtkWatching === job.id) {
    rtkWatching = null;
    if (job.state === "error") {
      setMsg($("rtk-job"), `${job.label} failed: ${job.error}`, "error");
      toast(`${job.label} failed.`, "error");
    } else {
      setMsg($("rtk-job"), `${job.label}: done.${job.output ? " " + job.output : ""}`, "ok");
      toast(`${job.label}: done.`, "ok");
      if (job.action === "stream") fillStream();
    }
  } else if ($("rtk-job").classList.contains("progress")) {
    setMsg($("rtk-job"), "");               // a job someone else started has ended
  }

  // ---- workflow
  const [stageText, stageKind] = STAGE_BADGES[wf.stage] || [wf.stage, ""];
  setIfChanged(rtk.stageBadge, [stageText, stageKind], () => [badge(stageText, stageKind)]);
  rtk.title.textContent = wf.title;
  rtk.next.textContent = wf.next_step;
  const survey = wf.survey;
  const showSurvey = survey && (wf.stage === "surveying" || wf.stage === "survey-complete");
  setIfChanged(rtk.progress, showSurvey ? [survey.percent, wf.stage] : null, () => (showSurvey ? [
    bar(survey.percent / 100, wf.stage === "survey-complete" ? "good" : ""),
    h("span", { class: "muted", text: `${survey.percent.toFixed(1)} %` }),
  ] : []));
  rtk.progress.hidden = !showSurvey || survey.has_fix === false;
  const lock = wf.lock;
  setIfChanged(rtk.workflowFacts, [survey, lock, wf.stage], () => [facts([
    ["Survey started", survey ? fmtTime(survey.started_at) : ""],
    ["Planned duration", survey ? fmtDuration(survey.duration_s) : ""],
    ["Elapsed", showSurvey ? fmtDuration(survey.elapsed_s) : ""],
    ["Remaining", showSurvey ? (survey.remaining_s ? fmtDuration(survey.remaining_s) : "planned time reached") : ""],
    ["Mean accuracy", showSurvey && survey.mean_accuracy_m !== null ? `${Number(survey.mean_accuracy_m).toFixed(2)} m (limit ${survey.sample_limit_m} m)` : ""],
    ["Observations", showSurvey && Number.isInteger(survey.observations) ? String(survey.observations) : ""],
    ["Receiver status", showSurvey ? (survey.valid === null ? "not read since the survey started" : `valid=${survey.valid} (2 = complete)`) : ""],
    ["Status read", showSurvey && survey.refreshed_at ? `${fmtTime(survey.refreshed_at)} (${fmtAge(survey.refresh_age_s)})` : ""],
    ["Locked", lock ? `${fmtTime(lock.accepted_at)} from ${lock.source === "arp" ? "known coordinates" : "the survey"}` : ""],
    ["Coordinate source", lock && lock.arp_source ? lock.arp_source : ""],
    ["Restarted since lock", lock && !lock.cold_boot_verified ? (lock.boot_changed ? "yes" : "no") : ""],
  ])]);
  const lastError = wf.last_error;
  setMsg(rtk.lastError, lastError && !lastError.stale
    ? `Last receiver operation failed (${lastError.operation}, ${fmtTime(lastError.at)}): ${lastError.error}` : "", "error");

  // ---- actions
  for (const node of [rtk.refreshBtn, rtk.statusBtn, rtk.lockBtn, rtk.verifyBtn, rtk.startBtn, rtk.restartBtn, rtk.stopBtn,
    rtk.rtcmBtn, rtk.surveyBtn, rtk.knownBtn, rtk.enableBtn, rtk.disableBtn]) node.disabled = busy;
  rtk.lockRow.hidden = wf.stage !== "survey-complete";
  rtk.verifyBox.hidden = wf.stage !== "locked-awaiting-power-cycle";
  rtk.verifyBtn.disabled = busy || !(lock && lock.boot_changed);
  const verified = wf.stage === "verified";
  const active = service.state === "active" || service.state === "activating" || service.state === "reloading";
  rtk.startBtn.hidden = !verified || active;
  rtk.restartBtn.hidden = !verified || !active;
  rtk.stopBtn.hidden = !active;
  rtk.rtcmBtn.hidden = !(verified || wf.stage === "locked-awaiting-power-cycle");
  rtk.enableBtn.hidden = !verified || service.enabled === "enabled";
  rtk.disableBtn.hidden = service.enabled !== "enabled";
  rtk.serviceRow.hidden = rtk.startBtn.hidden && rtk.restartBtn.hidden && rtk.stopBtn.hidden && rtk.rtcmBtn.hidden
    && rtk.enableBtn.hidden && rtk.disableBtn.hidden;
  const receiver = data.receiver;
  const flag = (value) => (value === 1 ? "on" : value === 0 ? "off" : value === null || value === undefined ? "" : String(value));
  const receiverOutdated = Boolean(receiver && survey && Date.parse(receiver.captured_at) < Date.parse(survey.started_at));
  setIfChanged(rtk.receiverFacts, [receiver, receiverOutdated], () => [receiver ? facts([
    ["Read at", fmtTime(receiver.captured_at) + (receiverOutdated ? " (before the current survey started; outdated)" : "")],
    ["Firmware", receiver.firmware],
    ["Mode", { 0: "0 (rover/idle)", 1: "1 (survey-in)", 2: "2 (fixed position)" }[receiver.mode] || String(receiver.mode)],
    ["MSM7 observations", flag(receiver.msm_mode)],
    ["1005 position message", flag(receiver.arp_1005)],
    ["Ephemeris messages", flag(receiver.ephemeris)],
  ]) : h("p", { class: "muted", text: "Not read yet." })]);

  // ---- positions
  setIfChanged(rtk.positions, [data.positions, data.distances], () => {
    if (!data.positions.length) return [h("p", { class: "muted", text: "No position known yet." })];
    const nodes = [];
    for (const p of data.positions) {
      nodes.push(h("h4", { text: p.label }), p.note || p.at ? h("p", { class: "help", text: [p.note, p.at ? fmtTime(p.at) : ""].filter(Boolean).join(" · ") }) : null,
        facts([
          ["Latitude", `${p.lat.toFixed(8)}°`],
          ["Longitude", `${p.lon.toFixed(8)}°`],
          ["Ellipsoidal height", `${p.height_m.toFixed(3)} m`],
          ["ECEF X / Y / Z", p.ecef_m.join(" / ") + " m"],
        ]));
    }
    if (data.distances.length) {
      nodes.push(h("h4", { text: "Distances" }), h("ul", { class: "rows" }, ...data.distances.map((d) => h("li", null,
        h("span", { class: "grow", text: `${d.from} ↔ ${d.to}` }),
        h("span", { class: "strong", text: d.m >= 1000 ? `${(d.m / 1000).toFixed(3)} km` : `${d.m.toFixed(3)} m` })))));
    }
    return nodes;
  });

  // ---- live
  const lv = data.live;
  const receiving = lv.connected && lv.data_age_s !== null && lv.data_age_s < 5;
  const liveState = !lv.listening ? ["no stream", ""] : receiving ? ["receiving", "ok"] : ["no data", "warn"];
  setIfChanged(rtk.liveBadge, liveState, () => [badge(...liveState)]);
  rtk.liveFacts.replaceChildren(lv.listening ? facts([
    ["Data age", lv.data_age_s === null ? "no data yet" : `${lv.data_age_s.toFixed(1)} s`],
    ["Throughput", `${lv.bytes_per_s} bytes/s`],
    ["Station ID", lv.station ? String(lv.station.station_id) : ""],
    ["Satellites", lv.constellations.length ? String(lv.satellites_total) : ""],
    ["CRC errors", lv.crc_errors ? String(lv.crc_errors) : ""],
    ["Monitor", lv.connected ? "" : lv.error || "connecting…"],
  ]) : h("p", { class: "muted", text: "Nothing is serving port 5017: the base service is not running." }));
  const constellations = lv.listening ? lv.constellations : [];
  setIfChanged(rtk.constellations, constellations.map((c) => [c.name, c.satellites, c.mean_cnr, c.sats]), () => {
    if (!constellations.length) return [h("p", { class: "muted", text: "No observations." })];
    return constellations.map((c) => h("div", { class: "constellation" },
      h("div", { class: "constellation-head" },
        h("span", null, h("span", { class: "strong", text: c.name }), " ",
          h("span", { class: "muted", text: `${c.satellites} sat${c.satellites === 1 ? "" : "s"}` })),
        bar((c.mean_cnr || 0) / CNR_MAX, cnrKind(c.mean_cnr)),
        h("span", { class: "cnr-value", text: c.mean_cnr === null ? "–" : `${c.mean_cnr.toFixed(1)} dB-Hz` })),
      c.sats.length ? h("div", { class: "sats" }, ...c.sats.map((sat) => {
        const fill = h("span", { class: "fill " + cnrKind(sat.cnr) });
        fill.style.height = `${Math.min(1, (sat.cnr || 0) / CNR_MAX) * 100}%`;
        return h("div", { class: "sat", title: `${c.name} ${sat.prn}: ${sat.cnr === null ? "no C/N0" : sat.cnr + " dB-Hz"}` },
          h("span", { class: "sat-bar" }, fill), h("span", { class: "sat-prn", text: String(sat.prn) }));
      })) : null));
  });
  setIfChanged(rtk.clients, data.clients, () => (data.clients.length
    ? [table(["Output", "Rover"], data.clients.map((client) => [client.output === "ntrip" ? `NTRIP :${client.port}` : `TCP :${client.port}`,
      client.local ? `${client.remote} (this board)` : client.remote]))]
    : [h("p", { class: "muted", text: "No rover connected." })]));
  const messages = lv.listening ? lv.messages : [];
  setIfChanged(rtk.rates, messages, () => (messages.length
    ? [table(["Type", "Content", "Rate", "Age"], messages.map((m) => [String(m.type), messageName(m.type),
      `${m.rate_hz.toFixed(1)} Hz`, `${m.age_s.toFixed(1)} s`]))]
    : [h("p", { class: "muted", text: "No messages." })]));

  // ---- stream settings
  setIfChanged(rtk.urls, data.urls, () => (data.urls.length
    ? [h("ul", { class: "rows" }, ...data.urls.map((u) => h("li", null,
      badge(u.kind === "ntrip" ? "NTRIP" : "TCP"), h("code", { class: "grow url", text: u.url }))))]
    : [h("p", { class: "muted", text: "No output enabled." })]));
  setIfChanged(rtk.outputs, data.outputs, () => [h("p", { class: "help" }, ...data.outputs.map((o) => [
    `${o.kind === "ntrip" ? "NTRIP caster" : "Raw TCP"} :${o.port} `,
    o.listening ? badge("listening", "ok") : badge(o.enabled === false ? "disabled" : "not running"), " ",
  ]).flat())]);
  const streamJobRunning = job && job.state === "running" && job.action === "stream";
  if (!rtk.streamDirty && !streamJobRunning && !rtk.streamForm.contains(document.activeElement)) fillStream();
  rtk.sSave.disabled = busy;

  // ---- service
  const serviceKind = service.state === "active" ? "ok" : service.state === "failed" ? "error" : service.state === "activating" ? "warn" : "";
  setIfChanged(rtk.serviceBadge, [service.state, serviceKind], () => [badge(service.state, serviceKind)]);
  setIfChanged(rtk.serviceFacts, [service.state, service.sub_state, service.since, service.restarts, service.result, service.enabled], () => [facts([
    ["Unit", service.unit],
    ["State", `${service.state}${service.sub_state ? ` (${service.sub_state})` : ""}`],
    ["Start at boot", !service.enabled ? "unknown" : service.enabled === "enabled" ? "yes" : "no"],
    ["Since", fmtTime(service.since)],
    ["Automatic restarts", service.restarts ? String(service.restarts) : ""],
    ["Last result", service.result && service.result !== "success" ? service.result : ""],
  ])]);
  rtk.log.textContent = service.log.length ? service.log.join("\n") : "(no recent log lines)";
}

// ---------------------------------------------------------------- services

async function loadServices() {
  if (servicesLoading) return;
  servicesLoading = true;
  try {
    state.services = await api("GET", "/api/services", null, 20000);
    setMsg($("services-error"), state.services.error, "error");
    safely(renderServices);
  } catch (err) {
    if (err.status !== 0 && err.status !== 401) setMsg($("services-error"), err.message, "error");
  } finally {
    servicesLoading = false;
  }
}

async function restartService(unit, confirm, button) {
  button.disabled = true;
  try {
    const result = await api("POST", "/api/services/restart", { unit, confirm });
    toast(result.message, "ok");
    servicesFastUntil = Date.now() + 30000;
    return true;
  } catch (err) {
    if (err.status !== 401) toast(err.message, "error");
    return false;
  } finally {
    button.disabled = false;
  }
}

function createServiceCard(service) {
  const card = h("div", { class: "card" });
  const s = card._s = {};
  const unit = service.unit;
  s.head = h("div", { class: "card-head" });
  s.reason = h("p", { class: "reason" });
  s.facts = h("div");
  s.log = h("pre", { class: "log" });
  s.actions = h("div");
  if (service.restart === "safe") {
    const button = h("button", { type: "button", text: "Restart", onclick: () => {
      if (window.confirm(`Restart ${unit}?\n\n${service.warning}`)) restartService(unit, true, button);
    } });
    s.actions.append(h("p", { class: "help", text: service.warning }), h("div", { class: "actions" }, button));
  } else if (service.restart === "danger") {
    const id = nextId();
    const typed = h("input", { type: "text", id, autocomplete: "off", autocapitalize: "none", spellcheck: "false" });
    const go = h("button", { type: "submit", class: "danger", text: `Restart ${unit}`, disabled: true });
    const reset = () => { form.hidden = true; typed.value = ""; go.disabled = true; };
    const form = h("form", { class: "danger-box", hidden: true },
      h("p", { class: "msg error", text: `Warning: ${service.warning}` }),
      field(`Type ${unit} to confirm`, typed, null, id),
      h("div", { class: "actions" }, go, h("button", { type: "button", text: "Cancel", onclick: reset })));
    typed.addEventListener("input", () => { go.disabled = typed.value.trim() !== unit; });
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      if (typed.value.trim() === unit && await restartService(unit, unit, go)) reset();
    });
    s.actions.append(h("div", { class: "actions" }, h("button", { type: "button", class: "danger", text: "Restart…",
      onclick: () => { form.hidden = false; typed.focus(); } })), form);
  } else {
    s.actions.append(h("p", { class: "help" }, `Restart is not offered here. ${service.warning} `,
      unit === "rtk-base.service" ? tabLink("rtk", "Open the Base station tab") : null));
  }
  card.append(s.head, h("p", { class: "muted", text: service.label }), s.reason, s.facts,
    h("details", null, h("summary", { text: "Recent log" }), s.log), s.actions);
  return card;
}

function updateServiceCard(card, service) {
  const s = card._s;
  const b = service.badge;
  setIfChanged(s.head, [service.unit, b], () => [h("h3", { text: service.unit }), statusBadge(b)]);
  s.reason.textContent = b.reason;
  s.reason.className = "reason " + b.kind;
  setIfChanged(s.facts, [service.state, service.sub_state, service.since, service.enabled, service.pid,
    service.restarts, service.result], () => [
    facts([
      ["State", `${service.state}${service.sub_state ? ` (${service.sub_state})` : ""}`],
      ["Since", fmtTime(service.since)],
      ["Enabled", service.enabled],
      ["Main PID", service.pid ? String(service.pid) : ""],
      ["Automatic restarts", service.restarts ? String(service.restarts) : ""],
      ["Last result", service.result && service.result !== "success" ? service.result : ""],
    ])]);
  s.log.textContent = service.log.length ? service.log.join("\n") : "(no recent log lines)";
}

function renderServices() {
  syncCards($("services"), state.services.services, (service) => service.unit, createServiceCard, updateServiceCard);
}

// ---------------------------------------------------------------- wiring

$("login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("login-submit").disabled = true;
  try {
    await api("POST", "/api/login", { password: $("login-password").value });
    $("login-password").value = "";
    setMsg($("login-error"), "");
    view = null;
    await refresh(true);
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

$("banner-revert").addEventListener("click", revertChange);
$("relay-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const server = $("relay-server").value.trim();
  setMsg($("relay-msg"), "Saving…", "progress");
  try {
    await api("POST", "/api/relay", { server });
    setMsg($("relay-msg"), "Saved. Relay restarted.", "ok");
    loadRelay();
  } catch (err) {
    if (err.status !== 401) setMsg($("relay-msg"), err.message, "error");
  }
});
$("tabs").addEventListener("click", (event) => {
  const button = event.target.closest("button[data-tab]");
  if (button) selectTab(button.dataset.tab);
});
window.addEventListener("hashchange", () => selectTab(location.hash.slice(1)));
document.addEventListener("visibilitychange", () => {
  if (!document.hidden && view === "app") refresh(true);
});
setInterval(() => {
  if (view !== "app" || document.hidden) return;
  ticks += 1;
  refresh(ticks % SLOW_EVERY === 0);
}, REFRESH_MS);

selectTab(location.hash.slice(1));
refresh(true);
})();
