// System: the host, its clock and journal, and the two actions that end this panel's session
// with the Pi: reboot and shutdown, each behind a typed confirmation.

import { act, actionButton, confirmDialog } from "./api.js";
import { bytes, duration, empty, h, int, meter, notice, num, panel, readout, readouts, setIfChanged, status, table } from "./dom.js";
import { viewShell } from "./view.js";

export function systemView() {
  const shell = viewShell({ title: "System", lede: "The host, its clock and journal, and a safe way to reboot or shut it down.", every: 5000 });
  const host = h("div");
  const cpu = h("div");
  const time = h("div");

  const reboot = actionButton("Reboot…", {
    iconName: "restart",
    kind: "danger",
    onclick: async () => {
      const go = await confirmDialog({
        title: "Reboot the Pi?",
        body: ["Every service restarts and this panel is unreachable for about a minute.", "Nothing is commanded on the mower; it is dormant while the platform is disabled."],
        confirmLabel: "Reboot now",
        danger: true,
        typed: "reboot",
      });
      if (go) await act("/api/system/reboot", { confirm_text: "reboot" }, { success: "Rebooting." });
    },
  });
  const shutdown = actionButton("Shut down…", {
    iconName: "system",
    kind: "danger",
    onclick: async () => {
      const go = await confirmDialog({
        title: "Shut the Pi down?",
        body: ["The Pi powers off and stays off until someone cycles its power.", "The controller link to the Alta will report a lost peer."],
        confirmLabel: "Shut down",
        danger: true,
        typed: "shutdown",
      });
      if (go) await act("/api/system/shutdown", { confirm_text: "shutdown" }, { success: "Shutting down." });
    },
  });

  shell.el.append(
    panel("This Pi", null, null, host),
    panel("Processor and temperatures", null, null, cpu),
    panel("Time and journal", null, null, time),
    panel("Power", "Both actions ask for the action's name to be typed", [reboot, shutdown], h("p", { class: "muted small", text: "Reboot and shutdown go through systemd. The panel itself starts again at boot." })),
  );

  function update(s) {
    const memory = s.memory || {};
    const disk = (s.disks || [])[0];
    setIfChanged(host, { ...s, temperatures: null, cpu_percent: null, load: null, cpu_clusters: null }, () => [
      readouts(
        readout("Hostname", s.hostname, null, s.model || null, true),
        readout("Operating system", s.os || "–", null, `kernel ${s.kernel}`),
        readout("Python", s.python || "–"),
        readout("Uptime", duration(s.uptime_s)),
        readout("Memory", memory.total ? bytes(memory.total) : "–", null, memory.total ? `${num(memory.used_percent, 0)} % used${memory.swap_total ? `, swap ${bytes(memory.swap_used)} of ${bytes(memory.swap_total)}` : ", no swap"}` : null),
        readout("Disk /", disk ? bytes(disk.total) : "–", null, disk ? `${num(disk.used_percent, 0)} % used, ${bytes(disk.free)} free` : null),
      ),
      memory.used_percent !== null && memory.used_percent !== undefined ? h("div", null, h("div", { class: "muted small", text: "Memory" }), meter(memory.used_percent, memory.used_percent >= 90 ? "warn" : "ok")) : null,
    ]);

    setIfChanged(cpu, { c: s.cpu_percent, l: s.load, f: s.cpu_clusters, t: s.temperatures, th: s.throttled }, () => {
      const throttled = s.throttled;
      return [
        readouts(
          readout("CPU", num(s.cpu_percent, 0), "%", `${s.cpus} cores`, true),
          readout("Load", s.load && s.load.length ? s.load.map((v) => v.toFixed(2)).join(" · ") : "–", null, "1 · 5 · 15 min"),
          ...(s.cpu_clusters || []).map((c) => readout(`Clock, CPUs ${c.cpus.join(",")}`, int(c.mhz), "MHz", c.max_mhz ? `max ${int(c.max_mhz)}` : null)),
          ...(s.temperatures || []).map((t) => readout(`Temperature, ${t.name}`, num(t.celsius, 1), "°C")),
        ),
        throttled
          ? throttled.under_voltage_now || throttled.throttled_now
            ? notice("fault", h("strong", { text: throttled.under_voltage_now ? "Under-voltage now." : "Throttled now." }), " Check the 5 V supply and the cable.")
            : throttled.under_voltage_since_boot || throttled.throttled_since_boot
              ? notice("warn", "The supply dipped or the CPU throttled at some point since boot, and is fine now.")
              : notice("ok", "No under-voltage or throttling since boot.")
          : empty("Supply state not reported", "This kernel does not expose the Raspberry Pi firmware's throttling flags."),
      ];
    });

    const t = s.time || {};
    const j = s.journal || {};
    setIfChanged(time, { t, j }, () => [
      t.available
        ? readouts(
            readout("Clock", t.synchronized ? status("ok", "Synchronised") : status("warn", "Not synchronised"), null, t.local_time || null, true),
            readout("Time zone", t.timezone || "–"),
            readout("NTP", t.ntp_enabled ? "On" : "Off", null, t.daemon ? `via ${t.daemon}` : "no time daemon is active"),
            readout("Journal", j.bytes === null || j.bytes === undefined ? "–" : bytes(j.bytes), null, j.boots ? `${j.boots} boots kept` : null),
          )
        : notice("warn", t.error || "timedatectl is not available."),
      j.bytes && j.bytes > 2 * 1024 ** 3 ? notice("warn", `The journal is ${bytes(j.bytes)}. A large journal slows log reads and fills the disk.`) : null,
    ]);
  }

  return { ...shell, update };
}
