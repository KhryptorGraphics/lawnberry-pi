// GPS / RTK: the receiver's fix, the correction stream, and the correction source with the
// revert rule. The panel never shows or stores positions: fix quality, satellites and
// accuracy only.

import { act, actionButton, confirmDialog } from "./api.js";
import { age, bytes, duration, empty, h, icon, int, levelIcon, liveAge, meter, notice, num, panel, readout, readouts, setIfChanged, status, table } from "./dom.js";
import { viewShell } from "./view.js";

const QUALITY = {
  4: { name: "RTK fixed", level: "ok", color: "var(--ok)" },
  5: { name: "RTK float", level: "warn", color: "var(--accent)" },
  2: { name: "DGPS", level: "warn", color: "var(--warn)" },
  1: { name: "GPS", level: "warn", color: "var(--warn)" },
  0: { name: "No fix", level: "fault", color: "var(--fault)" },
};
const UNIT_LEVEL = { active: "ok", activating: "warn", failed: "fault", inactive: "absent" };
const STREAM_LEVEL = { connected: "ok", waiting: "warn", error: "fault", closed: "fault" };

function qualityOf(q) {
  return QUALITY[q] || { name: `Quality ${q}`, level: "warn", color: "var(--warn)" };
}

function trialNode(cutover, fetchedAt) {
  if (!cutover) return null;
  const level = { watching: "warn", confirmed: "ok", reverted: "warn", revert_failed: "fault" }[cutover.state] || "unknown";
  const left = cutover.state === "watching" ? Math.max(0, cutover.seconds_left - (performance.now() - fetchedAt) / 1000) : 0;
  return h(
    "div",
    { class: "notice job", "data-level": level, role: "status" },
    icon(level === "ok" ? "ok" : level === "fault" ? "fault" : "warn"),
    h(
      "div",
      { class: "progress-line" },
      h("strong", { text: cutover.state === "watching" ? `Trial of ${cutover.to.name}` : cutover.to.name }),
      h("div", { text: cutover.message }),
      cutover.state === "watching"
        ? h(
            "div",
            null,
            h("div", { class: "muted small", text: `${cutover.consecutive} of ${cutover.needed} consecutive RTK-fixed epochs (best run ${cutover.best}); reverts to ${cutover.previous.name} in ${duration(left)} unless it holds.` }),
            meter((100 * cutover.consecutive) / cutover.needed, "ok"),
          )
        : null,
    ),
  );
}

function testNode(result) {
  if (!result) return null;
  const out = [
    h("h4", { text: `${result.profile}: ${result.verdict === "ok" ? "usable" : result.verdict === "warn" ? "usable with warnings" : "not usable"}` }),
    h("ul", { class: "alerts" }, result.checks.map((c) => h("li", { class: "alert", "data-level": c.level === "ok" ? "ok" : c.level === "warn" ? "warn" : "fault" }, levelIcon(c.level === "ok" ? "ok" : c.level === "warn" ? "warn" : "fault"), h("div", { class: "alert-text" }, h("span", { text: c.text }))))),
    readouts(
      readout("Read", `${result.seconds}`, "s", `${bytes(result.bytes)}, ${int(result.frames)} messages`),
      readout("Base station", result.station_id === null ? "None heard" : `ID ${result.station_id}`, null, result.antenna || null),
      readout("Distance to the rover", result.baseline_km === null ? "–" : num(result.baseline_km, 2), result.baseline_km === null ? null : "km"),
      readout("Base receiver", result.receiver || "–"),
    ),
  ];
  const systems = Object.entries(result.systems || {});
  if (systems.length) {
    out.push(
      table(
        [
          { label: "Constellation", cell: (r) => r[0] },
          { label: "MSM", num: true, cell: (r) => String(r[1].msm) },
          { label: "Satellites", num: true, cell: (r) => String(r[1].sats) },
          { label: "Signals", data: true, cell: (r) => r[1].signals.join(" ") },
          { label: "Bands in common", cell: (r) => (r[1].common_bands.length ? r[1].common_bands.join(", ") : "none") },
        ],
        systems,
      ),
    );
  }
  return h("div", { class: "form" }, out);
}

export function rtkView({ refresh }) {
  const shell = viewShell({ title: "GPS / RTK", lede: "The receiver's fix and the corrections it is given. Positions are never shown or stored here.", every: 1000 });
  let fetchedAt = performance.now();
  let latest = null;

  const fix = h("div");
  const quality = h("div");
  const sats = h("div");
  const stream = h("div");
  const trial = h("div");
  const sources = h("div");
  const testOut = h("div");
  const units = h("div");

  // The profile form
  const profileId = { value: "" };
  const pName = h("input", { id: "p-name", type: "text", maxlength: "60", required: true, autocomplete: "off" });
  const pType = h("select", { id: "p-type" }, h("option", { value: "ntrip", text: "NTRIP caster" }), h("option", { value: "tcp", text: "Own base (raw RTCM over TCP)" }));
  const pHost = h("input", { id: "p-host", type: "text", required: true, autocomplete: "off", placeholder: "caster or base address" });
  const pPort = h("input", { id: "p-port", type: "number", min: "1", max: "65535", required: true });
  const pMount = h("input", { id: "p-mount", type: "text", autocomplete: "off", placeholder: "Mountpoint" });
  const pUser = h("input", { id: "p-user", type: "text", autocomplete: "off", placeholder: "Often your e-mail address" });
  const pPass = h("input", { id: "p-pass", type: "password", autocomplete: "new-password" });
  const ntripFields = h("div", { class: "form" }, h("div", { class: "form-row" }, h("div", { class: "field" }, h("label", { for: "p-mount", text: "Mountpoint" }), pMount), h("div", { class: "field" }, h("label", { for: "p-user", text: "User" }), pUser)), h("div", { class: "field" }, h("label", { for: "p-pass", text: "Password" }), pPass, h("span", { class: "hint", id: "p-pass-hint", text: "Written to /etc/default/rtk-ntrip (root only) when this source is used." })));
  const formTitle = h("h4", { text: "Add a source" });
  const cancelEdit = h("button", { type: "button", class: "btn", text: "Cancel", hidden: true });
  const pSubmit = h("button", { type: "submit", class: "btn primary" }, icon("plus"), "Save source");
  function syncType() {
    ntripFields.hidden = pType.value !== "ntrip";
    pMount.required = pType.value === "ntrip";
  }
  pType.addEventListener("change", syncType);
  syncType();
  function clearForm() {
    profileId.value = "";
    for (const input of [pName, pHost, pPort, pMount, pUser, pPass]) input.value = "";
    pType.value = "ntrip";
    pPass.placeholder = "";
    formTitle.textContent = "Add a source";
    cancelEdit.hidden = true;
    syncType();
  }
  cancelEdit.addEventListener("click", clearForm);
  function editProfile(p) {
    profileId.value = p.id;
    pName.value = p.name;
    pType.value = p.type;
    pHost.value = p.host;
    pPort.value = String(p.port);
    pMount.value = p.mount || "";
    pUser.value = p.user || "";
    pPass.value = "";
    pPass.placeholder = p.has_password ? "Unchanged unless you type one" : "";
    formTitle.textContent = `Edit ${p.name}`;
    cancelEdit.hidden = false;
    syncType();
    pName.scrollIntoView({ block: "center", behavior: "smooth" });
    pName.focus();
  }
  const profileForm = h(
    "form",
    {
      class: "form",
      onsubmit: async (event) => {
        event.preventDefault();
        const body = { type: pType.value, name: pName.value, host: pHost.value, port: Number(pPort.value) };
        if (profileId.value) body.id = profileId.value;
        if (pType.value === "ntrip") {
          body.mount = pMount.value;
          body.user = pUser.value;
          if (pPass.value || !profileId.value) body.password = pPass.value;
        }
        const reply = await act("/api/rtk/profile", body);
        if (reply) {
          clearForm();
          refresh();
        }
      },
    },
    formTitle,
    h("div", { class: "form-row" }, h("div", { class: "field" }, h("label", { for: "p-name", text: "Name" }), pName), h("div", { class: "field" }, h("label", { for: "p-type", text: "Type" }), pType)),
    h("div", { class: "form-row" }, h("div", { class: "field" }, h("label", { for: "p-host", text: "Host" }), pHost), h("div", { class: "field" }, h("label", { for: "p-port", text: "Port" }), pPort)),
    ntripFields,
    h("div", { class: "actions" }, pSubmit, cancelEdit),
  );

  shell.el.append(
    trial,
    h("div", { class: "grid wide" }, panel("Fix", "From the NMEA bridge on 127.0.0.1:5015", null, fix), panel("History", "The last 15 minutes of epochs", null, quality)),
    h("div", { class: "grid wide" }, panel("Satellites", null, null, sats), panel("Corrections stream", "str2str's own status line for rtk-corrections", null, stream)),
    panel("Correction source", "Switching rewrites /etc/default/rtk-ntrip and restarts rtk-corrections", null, sources, testOut, profileForm),
    panel("Units", null, null, units),
  );

  function profileRow(p, active) {
    return h(
      "li",
      null,
      h(
        "div",
        { class: "grow" },
        h("div", { class: "title" }, p.name, p.own_base ? h("span", { class: "tag accent", text: " own base" }) : null),
        h("div", { class: "meta data", text: `${p.type === "ntrip" ? "NTRIP" : "TCP"} · ${p.target}` }),
      ),
      p.id === active ? status("ok", "In use") : null,
      p.id === active
        ? null
        : actionButton("Switch", {
            iconName: "swap",
            kind: "small",
            onclick: async () => {
              const go = await confirmDialog({
                title: `Switch to ${p.name}?`,
                body: ["rtk-corrections restarts and the receiver loses RTK fixed until the new source delivers.", "The panel reverts to the previous source unless RTK fixed holds for 300 consecutive epochs with corrections under 5 s old, within 20 minutes."],
                confirmLabel: "Switch source",
              });
              if (!go) return;
              const reply = await act("/api/rtk/source", { id: p.id });
              if (reply) refresh();
            },
          }),
      actionButton("Test", {
        iconName: "flask",
        kind: "small",
        onclick: async () => {
          testOut.replaceChildren(h("p", { class: "muted", text: `Reading ${p.name} for 12 seconds…` }));
          const reply = await act("/api/rtk/test", { id: p.id }, { success: false });
          testOut.replaceChildren(...(reply ? [testNode(reply)] : []));
        },
      }),
      actionButton("Edit", { iconName: "edit", kind: "small", onclick: () => editProfile(p) }),
      p.id === active
        ? null
        : actionButton("Delete", {
            iconName: "trash",
            kind: "danger small",
            onclick: async () => {
              const go = await confirmDialog({ title: `Delete ${p.name}?`, body: ["The saved profile is removed. The running source is not touched."], confirmLabel: "Delete", danger: true });
              if (go) {
                const reply = await act("/api/rtk/profile/delete", { id: p.id });
                if (reply) refresh();
              }
            },
          }),
    );
  }

  function update(data) {
    latest = data;
    fetchedAt = performance.now();
    const r = data.receiver;

    // The countdown moves between polls, so the trial is redrawn each time (it holds no input).
    trial.replaceChildren(...(data.cutover ? [trialNode(data.cutover, fetchedAt)] : []));

    setIfChanged(fix, { f: data.fix, a: data.fix_age_s, r }, () => {
      if (!r.connected) return [notice("fault", h("strong", { text: "The NMEA bridge does not answer." }), ` ${r.error || ""}`)];
      const f = data.fix;
      if (!f) return [empty("No epoch yet", "The bridge is connected, but the receiver has not reported a fix epoch.")];
      const q = qualityOf(f.quality);
      const stale = data.fix_age_s !== null && data.fix_age_s > 5;
      return [
        stale ? notice("fault", `The receiver has been silent for ${age(data.fix_age_s)}.`) : null,
        readouts(
          readout("Quality", status(q.level, q.name), null, f.quality_since && !f.quality_since_start ? h("span", null, "for ", liveAge(data.read_at - f.quality_since, "")) : f.quality_since_start ? "since the panel started" : null, true),
          readout("Satellites used", f.sats_used === null ? "–" : String(f.sats_used)),
          readout("HDOP", num(f.hdop, 2), null, f.pdop ? `PDOP ${num(f.pdop, 2)}` : null),
          readout("Correction age", f.age === null ? "none" : num(f.age, 1), f.age === null ? null : "s", f.station ? `station ${f.station}` : null),
          readout("Accuracy (EPE)", f.epe && f.epe.h !== null ? num(f.epe.h, 3) : "–", f.epe && f.epe.h !== null ? "m" : null, f.epe ? "horizontal, from the receiver" : null),
          readout("Speed", f.speed === null ? "–" : num(f.speed, 2), f.speed === null ? null : "m/s"),
          readout("UTC", f.utc || "–", null, f.date || null),
        ),
      ];
    });

    const stats = data.stats;
    setIfChanged(quality, stats, () => {
      if (!stats.epochs) return [empty("No history yet", "Epochs appear here as the receiver reports them.")];
      const entries = Object.entries(stats.by_quality).map(([q, n]) => [Number(q), n]).sort((a, b) => b[0] - a[0]);
      const segments = h("div", { class: "segments", role: "img", "aria-label": entries.map(([q, n]) => `${qualityOf(q).name} ${Math.round((100 * n) / stats.epochs)} percent`).join(", ") });
      for (const [q, n] of entries) {
        const span = h("span", { title: `${qualityOf(q).name}: ${n} epochs` });
        span.style.width = `${(100 * n) / stats.epochs}%`;
        span.style.background = qualityOf(q).color;
        segments.append(span);
      }
      const s = stats.scatter;
      return [
        readouts(readout("RTK fixed", num(stats.fixed_pct, 0), "%", `${int(stats.epochs)} epochs`, true), readout("Scatter (DRMS)", s ? num(s.drms, 3) : "–", s ? "m" : null, s ? `of ${int(s.n)} fixed epochs` : "no fixed epochs")),
        segments,
        h(
          "div",
          { class: "legend" },
          entries.map(([q, n]) => {
            const swatch = h("span", { class: "swatch" });
            swatch.style.background = qualityOf(q).color;
            return h("span", null, swatch, `${qualityOf(q).name} ${int(n)}`);
          }),
        ),
      ];
    });

    setIfChanged(sats, data.satellites, () => {
      if (!data.satellites.length) return [empty("No satellites reported", "The receiver has not sent satellite data yet.")];
      const grouped = {};
      for (const s of data.satellites) (grouped[s.sys] ||= []).push(s);
      return Object.entries(grouped).map(([sys, list]) =>
        h(
          "div",
          { class: "sats" },
          h("div", { class: "muted small", text: `${sys}: ${list.filter((s) => s.used).length} used of ${list.length} in view` }),
          list.map((s) => {
            const values = Object.values(s.snr || {});
            const best = values.length ? Math.max(...values) : 0;
            return h("div", { class: "sat", "data-used": String(!!s.used) }, h("span", { class: "sat-name", text: `${sys.slice(0, 3)} ${s.prn}${s.el !== null ? ` · ${s.el}°` : ""}` }), meter((best / 55) * 100, "ok"), h("span", { class: "snr", text: best ? `${best} dB` : "–" }));
          }),
        ),
      );
    });

    const c = data.corrections || {};
    setIfChanged(stream, c, () => {
      if (!c.status) {
        return [notice(c.error ? "warn" : "fault", c.error || "str2str has reported nothing for 15 seconds: rtk-corrections is stopped, or its stream is stalled.")];
      }
      return [
        readouts(
          readout("Input", status(STREAM_LEVEL[c.status.input] || "unknown", c.status.input), null, "from the source", true),
          readout("Output", status(STREAM_LEVEL[c.status.output] || "unknown", c.status.output), null, "to the receiver", true),
          readout("Rate", int(c.status.bps), "bit/s"),
          readout("Received", bytes(c.status.bytes), null, `status ${age(c.status.age_s)} old`),
        ),
      ];
    });

    const src = data.source;
    setIfChanged(sources, src, () => [
      h("p", { class: "muted small", text: src.env_present ? `In use: ${src.running.name}${src.running.target ? ` (${src.running.target})` : ""}` : `${src.env_file} does not exist: no correction source is configured.` }),
      src.profiles.length ? h("ul", { class: "list" }, src.profiles.map((p) => profileRow(p, src.active))) : empty("No sources", "Add one below."),
    ]);

    setIfChanged(units, data.units, () => [
      table(
        [
          { label: "Unit", data: true, cell: (u) => u.unit },
          { label: "State", cell: (u) => (u.installed ? status(UNIT_LEVEL[u.state] || "warn", u.state) : status("absent", "Not installed")) },
          { label: "Restarts", num: true, cell: (u) => (u.restarts === null ? "–" : String(u.restarts)) },
          {
            label: "",
            cell: (u) =>
              u.restartable && u.installed
                ? actionButton("Restart", {
                    iconName: "restart",
                    kind: "small",
                    onclick: async () => {
                      const go = await confirmDialog({ title: `Restart ${u.unit}?`, body: ["The receiver may lose RTK fixed while it restarts."], confirmLabel: "Restart" });
                      if (go) await act("/api/services/restart", { unit: u.unit });
                    },
                  })
                : null,
          },
        ],
        data.units,
      ),
    ]);
  }

  return { ...shell, update, interval: () => 1000 };
}
