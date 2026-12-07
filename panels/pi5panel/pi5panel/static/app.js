// The shell: sign-in and first-run setup, the header, the tab rail, the router and the
// polling loop. Each tab is a view (see view.js) that is built when it is opened and
// dropped when it is left.

import { ApiError, api, setToastHandler, setUnauthorizedHandler } from "./api.js";
import { clearFailed, h, icon, markFailed, markFresh } from "./dom.js";
import { devicesView } from "./view-devices.js";
import { halowView } from "./view-halow.js";
import { imuView } from "./view-imu.js";
import { linkView } from "./view-link.js";
import { mowerView } from "./view-mower.js";
import { networkView } from "./view-network.js";
import { overviewView } from "./view-overview.js";
import { rtkView } from "./view-rtk.js";
import { servicesView } from "./view-services.js";
import { systemView } from "./view-system.js";
import { visionView } from "./view-vision.js";

const TABS = [
  { id: "overview", label: "Overview", icon: "overview", path: "/api/overview", every: 4000, make: overviewView },
  { id: "network", label: "Network", icon: "network", path: "/api/network", every: 5000, make: networkView },
  { id: "halow", label: "HaLow", icon: "halow", path: "/api/halow", every: 3000, make: halowView },
  { id: "link", label: "Alta link", icon: "link", path: "/api/link", every: 2000, make: linkView },
  { id: "rtk", label: "GPS / RTK", icon: "rtk", path: "/api/rtk", every: 1000, make: rtkView },
  { id: "imu", label: "IMU", icon: "imu", path: "/api/imu", every: 250, make: imuView },
  { id: "vision", label: "Vision", icon: "vision", path: "/api/vision", every: 1500, make: visionView },
  { id: "mower", label: "Mower", icon: "mower", path: "/api/mower", every: 2000, make: mowerView },
  { id: "services", label: "Services", icon: "services", path: "/api/services", every: 5000, make: servicesView },
  { id: "devices", label: "Devices", icon: "devices", path: "/api/devices", every: 10000, make: devicesView },
  { id: "system", label: "System", icon: "system", path: "/api/system", every: 5000, make: systemView },
];
const LEVEL_ORDER = ["fault", "warn", "unknown", "absent", "ok"];
const THEME_KEY = "pi5panel-theme";

const root = document.getElementById("root");
let hostname = "";
let current = null;
let overviewTimer = null;
let lastOverview = null;
let railButtons = new Map();
let liveNode = null;
let toastBox = null;

// ---------------------------------------------------------------- theme

function applyTheme(theme) {
  if (theme) document.documentElement.dataset.theme = theme;
  else delete document.documentElement.dataset.theme;
}

function effectiveTheme() {
  return localStorage.getItem(THEME_KEY) || (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
}

applyTheme(localStorage.getItem(THEME_KEY));

// ---------------------------------------------------------------- toasts

function showToast(text, level) {
  if (!toastBox) return;
  const node = h("div", { class: "toast", "data-level": level || "ok", role: level === "fault" ? "alert" : "status" }, icon(level === "fault" ? "fault" : "ok"), h("span", { text }));
  node.addEventListener("click", () => node.remove());
  toastBox.append(node);
  setTimeout(() => node.remove(), level === "fault" ? 9000 : 4500);
}

setToastHandler(showToast);

// ---------------------------------------------------------------- gates (sign-in, setup)

function brand(sub) {
  return h(
    "div",
    { class: "brand" },
    h("img", { class: "brand-mark", src: "/static/favicon.svg", alt: "", width: "32", height: "32" }),
    h("div", { class: "brand-text" }, h("span", { class: "brand-name", text: "pi5panel" }), sub ? h("span", { class: "brand-host", text: sub }) : null),
  );
}

function showGate(session) {
  stop();
  const setup = Boolean(session && session.setup_required);
  const error = h("p", { class: "form-error", role: "alert", hidden: true });
  const submit = h("button", { type: "submit", class: "btn primary", text: setup ? "Set password and sign in" : "Sign in" });
  const password = h("input", { id: "g-pass", type: "password", autocomplete: (setup ? "new-" : "current-") + "password", required: true, minlength: setup ? "8" : null });
  const code = setup ? h("input", { id: "g-code", type: "text", autocomplete: "off", autocapitalize: "characters", spellcheck: "false", required: true, placeholder: "10 characters" }) : null;
  const confirm = setup ? h("input", { id: "g-confirm", type: "password", autocomplete: "new-" + "password", required: true }) : null;

  const form = h(
    "form",
    {
      class: "gate-card",
      onsubmit: async (event) => {
        event.preventDefault();
        error.hidden = true;
        if (setup && password.value !== confirm.value) {
          error.textContent = "The two passwords do not match.";
          error.hidden = false;
          return;
        }
        submit.disabled = true;
        try {
          await api(setup ? "/api/setup" : "/api/login", { method: "POST", body: setup ? { code: code.value, password: password.value } : { password: password.value } });
          await start();
        } catch (err) {
          error.textContent = err.message;
          error.hidden = false;
          submit.disabled = false;
          password.select();
        }
      },
    },
    brand(session && session.hostname),
    h("h1", { text: setup ? "Set the admin password" : "Sign in" }),
    setup
      ? h(
          "p",
          { class: "muted" },
          "No admin password is set on this Pi yet. Read the setup code on the Pi with ",
          h("code", { text: "sudo cat /etc/pi5panel/setup-code" }),
          ", then choose a password of at least 8 characters.",
        )
      : null,
    setup ? h("div", { class: "field" }, h("label", { for: "g-code", text: "Setup code" }), code) : null,
    h("div", { class: "field" }, h("label", { for: "g-pass", text: setup ? "New password" : "Admin password" }), password),
    setup ? h("div", { class: "field" }, h("label", { for: "g-confirm", text: "Repeat the password" }), confirm) : null,
    error,
    submit,
  );
  root.replaceChildren(h("div", { class: "gate" }, form));
  (setup ? code : password).focus();
}

// ---------------------------------------------------------------- shell

function worstLevel(levels) {
  for (const level of LEVEL_ORDER) if (levels.includes(level)) return level;
  return null;
}

function updateRail() {
  if (!lastOverview) return;
  for (const [id, button] of railButtons) {
    const levels = lastOverview.rows.filter((r) => r.tab === id).map((r) => r.level);
    const dot = button.querySelector(".tab-status");
    const level = worstLevel(levels);
    if (!dot) continue;
    if (level) {
      dot.dataset.level = level;
      dot.hidden = false;
      dot.title = { ok: "OK", warn: "Check", fault: "Fault", absent: "Not fitted", unknown: "No data" }[level];
    } else dot.hidden = true;
  }
}

function setLive(state) {
  if (!liveNode) return;
  liveNode.dataset.state = state;
  liveNode.querySelector(".live-text").textContent = state === "live" ? "Live" : state === "offline" ? "No connection" : "Connecting…";
  if (state === "live") {
    const dot = liveNode.querySelector(".live-dot");
    dot.classList.remove("tick");
    void dot.offsetWidth;
    dot.classList.add("tick");
  }
}

function buildShell() {
  const themeButton = h("button", { type: "button", class: "btn quiet", title: "Switch between the light and dark theme", "aria-label": "Switch theme" });
  const paintTheme = () => themeButton.replaceChildren(icon(effectiveTheme() === "dark" ? "sun" : "moon"));
  paintTheme();
  themeButton.addEventListener("click", () => {
    const next = effectiveTheme() === "dark" ? "light" : "dark";
    localStorage.setItem(THEME_KEY, next);
    applyTheme(next);
    paintTheme();
  });
  const signOut = h("button", { type: "button", class: "btn quiet", title: "Sign out", "aria-label": "Sign out" }, icon("logout"));
  signOut.addEventListener("click", async () => {
    try {
      await api("/api/logout", { method: "POST", body: {} });
    } catch (err) {
      // the session is gone either way
    }
    await start();
  });
  liveNode = h("span", { class: "live", "data-state": "connecting", role: "status" }, h("span", { class: "live-dot" }), h("span", { class: "live-text", text: "Connecting…" }));

  const top = h("div", { class: "topbar" }, brand(hostname), h("div", { class: "topbar-spacer" }), liveNode, themeButton, signOut);
  railButtons = new Map();
  const tabs = h(
    "nav",
    { class: "tabs", "aria-label": "Sections" },
    TABS.map((tab) => {
      const button = h("a", { class: "tab", href: `#/${tab.id}`, "data-tab": tab.id }, icon(tab.icon), h("span", { class: "tab-label", text: tab.label }), h("span", { class: "tab-status", hidden: true }));
      railButtons.set(tab.id, button);
      return button;
    }),
  );
  const main = h("main", { id: "main", tabindex: "-1" });
  toastBox = h("div", { class: "toasts", "aria-live": "polite" });
  root.replaceChildren(h("div", { class: "shell" }, top, h("div", { class: "rail" }, tabs), main), toastBox);
  return main;
}

// ---------------------------------------------------------------- tabs and polling

function route() {
  const id = (location.hash.match(/^#\/([a-z]+)/) || [])[1];
  return TABS.find((t) => t.id === id) || TABS[0];
}

function go(id) {
  location.hash = `#/${id}`;
}

function unmountTab() {
  if (!current) return;
  current.gone = true;
  clearTimeout(current.timer);
  if (current.view.destroy) current.view.destroy();
  current = null;
}

function stop() {
  window.onhashchange = null;
  document.onvisibilitychange = null;
  unmountTab();
  clearInterval(overviewTimer);
  overviewTimer = null;
  lastOverview = null;
}

function mountTab(main) {
  unmountTab();
  const tab = route();
  for (const [id, button] of railButtons) {
    if (id === tab.id) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  }
  document.title = `${tab.label} · ${hostname || "pi5panel"}`;
  const cur = { tab, gone: false, timer: null, inflight: false, again: false, view: null };
  current = cur;
  cur.view = tab.make({ navigate: go, refresh: () => poll(cur, true) });
  main.replaceChildren(cur.view.el);
  main.scrollTop = 0;
  window.scrollTo(0, 0);
  poll(cur, true);
}

async function poll(cur, immediate) {
  if (cur.gone) return;
  if (cur.inflight) {
    if (immediate) cur.again = true;
    return;
  }
  clearTimeout(cur.timer);
  if (document.hidden && !immediate) {
    cur.timer = setTimeout(() => poll(cur), 1000);
    return;
  }
  cur.inflight = true;
  try {
    const data = await api(cur.tab.path);
    if (cur.gone) return;
    cur.view.update(data);
    cur.view.setError("");
    clearFailed(cur.view.fresh);
    markFresh(cur.view.fresh, 0);
    setLive("live");
    if (cur.tab.id === "overview") {
      lastOverview = data;
      updateRail();
    }
  } catch (err) {
    if (cur.gone) return;
    if (!(err instanceof ApiError && err.status === 401)) {
      if (!(err instanceof ApiError)) console.error(err);
      markFailed(cur.view.fresh);
      cur.view.setError(err.message);
      setLive(err.status === 0 ? "offline" : "live");
    }
  } finally {
    cur.inflight = false;
    if (!cur.gone) {
      const wait = cur.again ? 0 : cur.view.interval ? cur.view.interval() : cur.tab.every;
      cur.again = false;
      cur.timer = setTimeout(() => poll(cur), wait);
    }
  }
}

// The rail's status dots come from the overview, read in the background while another tab is open.
async function backgroundOverview() {
  if (document.hidden || !current || current.tab.id === "overview") return;
  try {
    lastOverview = await api("/api/overview");
    updateRail();
  } catch (err) {
    // the open tab reports connection problems
  }
}

async function start() {
  stop();
  let session;
  try {
    session = await api("/api/session");
  } catch (err) {
    root.replaceChildren(h("div", { class: "gate" }, h("div", { class: "gate-card" }, brand(null), h("h1", { text: "The panel does not answer" }), h("p", { class: "muted", text: err.message }), h("button", { type: "button", class: "btn primary", text: "Try again", onclick: () => start() }))));
    return;
  }
  hostname = session.hostname || "";
  if (!session.authenticated) {
    showGate(session);
    return;
  }
  const main = buildShell();
  mountTab(main);
  overviewTimer = setInterval(backgroundOverview, 6000);
  setTimeout(backgroundOverview, 800);
  window.onhashchange = () => mountTab(main);
  document.onvisibilitychange = () => {
    if (!document.hidden && current) poll(current, true);
  };
}

setUnauthorizedHandler(async () => {
  stop();
  let session = null;
  try {
    session = await api("/api/session");
  } catch (err) {
    session = null;
  }
  showGate(session || { authenticated: false });
});

start();
