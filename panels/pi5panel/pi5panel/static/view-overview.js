// Overview: what needs attention first, then one row per subsystem, then the host.

import { age, bytes, duration, h, icon, int, levelIcon, meter, num, notice, panel, readout, readouts, setIfChanged, status, table } from "./dom.js";
import { viewShell } from "./view.js";

const KIND_TEXT = { ethernet: "Ethernet", wifi: "Wi-Fi", halow: "HaLow", loopback: "Loopback" };

export function overviewView({ navigate }) {
  const shell = viewShell({
    title: "Overview",
    lede: "The state of every link and sensor this Pi depends on. Select a row for its tab.",
    every: 4000,
  });
  const alerts = h("div");
  const rows = h("div");
  const host = h("div");
  const interfaces = h("div");
  shell.el.append(alerts, panel("Subsystems", null, null, rows), panel("This Pi", null, null, host), panel("Interfaces", null, null, interfaces));

  function update(data) {
    setIfChanged(alerts, data.alerts, () => [
      data.alerts.length
        ? h(
            "ul",
            { class: "alerts", "aria-label": "Open alerts" },
            data.alerts.map((a) =>
              h(
                "li",
                { class: "alert", "data-level": a.level },
                levelIcon(a.level),
                h("div", { class: "alert-text" }, h("span", { class: "alert-title", text: a.label }), h("span", { text: a.summary })),
              ),
            ),
          )
        : notice("ok", h("strong", { text: "No open alerts." }), " Every subsystem that is fitted reports what it should."),
    ]);

    setIfChanged(rows, data.rows, () => [
      h(
        "ul",
        { class: "status-list" },
        data.rows.map((r) =>
          h(
            "li",
            null,
            h(
              "button",
              { type: "button", class: "status-row", onclick: () => navigate(r.tab) },
              levelIcon(r.level),
              h("span", { class: "row-label", text: r.label }),
              h("span", { class: "row-summary", text: r.summary }),
              icon("chevron", "chevron"),
            ),
          ),
        ),
      ),
    ]);

    const s = data.system;
    const disk = (s.disks || [])[0];
    const memory = s.memory || {};
    const throttled = s.throttled;
    setIfChanged(host, { ...s, cpu_clusters: null }, () => [
      readouts(
        readout("SoC temperature", num(s.soc_celsius, 1), "°C", null, true),
        readout("CPU load", num(s.cpu_percent, 0), "%", s.load && s.load.length ? `load ${s.load.map((v) => v.toFixed(2)).join(" ")}` : null),
        readout("Memory", num(memory.used_percent, 0), "%", memory.total ? `${bytes(memory.total - memory.available)} of ${bytes(memory.total)}` : null),
        readout("Disk /", disk ? num(disk.used_percent, 0) : "–", "%", disk ? `${bytes(disk.free)} free` : null),
        readout("Uptime", duration(s.uptime_s)),
        readout(
          "Supply",
          throttled ? (throttled.under_voltage_now ? "Under-voltage" : throttled.throttled_now ? "Throttled" : "Stable") : "Not reported",
          null,
          throttled && (throttled.under_voltage_since_boot || throttled.throttled_since_boot)
            ? "dipped or throttled since boot"
            : throttled
              ? "no dips since boot"
              : null,
        ),
      ),
      h(
        "div",
        { class: "grid" },
        h("div", null, h("div", { class: "muted small", text: "Memory" }), meter(memory.used_percent, memory.used_percent >= 90 ? "warn" : "ok")),
        h("div", null, h("div", { class: "muted small", text: "Disk" }), meter(disk && disk.used_percent, disk && disk.used_percent >= 90 ? "warn" : "ok")),
      ),
      h("p", { class: "muted small", text: [s.model, s.os, `kernel ${s.kernel}`].filter(Boolean).join(" · ") }),
    ]);

    setIfChanged(interfaces, { i: data.interfaces, via: data.via }, () => [
      table(
        [
          { label: "Interface", cell: (i) => h("span", null, h("span", { class: "data", text: i.name }), i.name === data.via ? h("span", { class: "tag accent", text: " you are here" }) : null) },
          { label: "Kind", cell: (i) => KIND_TEXT[i.kind] || i.kind },
          { label: "State", cell: (i) => status(i.state === "up" || (i.state === "unknown" && i.up) ? "ok" : i.up ? "warn" : "absent", i.state) },
          { label: "IPv4", data: true, cell: (i) => (i.ipv4 || []).join(", ") },
        ],
        data.interfaces,
      ),
    ]);
  }

  return { ...shell, update };
}
