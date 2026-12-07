// Mower: read-only. What the backend reports about health, sensors, the safety latch and
// the gates that block driving. Nothing here commands anything; driving stays in the
// operator dashboard.

import { empty, h, icon, notice, panel, readout, readouts, setIfChanged, status, table } from "./dom.js";
import { ageTag, sectionNotice, viewShell } from "./view.js";

const SENSOR_LEVEL = { online: "ok", offline: "fault", not_fitted: "absent" };
const SENSOR_TEXT = { online: "Online", offline: "Offline", not_fitted: "Not fitted" };
const HEALTH_LEVEL = { healthy: "ok", healthy_degraded: "warn", degraded: "warn", critical: "fault", unknown: "unknown", not_fitted: "absent" };
const SENSOR_NAMES = { gps: "GNSS receiver", imu: "IMU (Alta Sense HAT)", tof: "Time-of-flight (left and right)", tof_left: "ToF, left", tof_right: "ToF, right", environmental: "Environmental (BME280)", power: "Power monitor (INA3221)", stereo_camera: "Stereo camera" };

function levelOf(map, key, fallback = "unknown") {
  return map[key] || fallback;
}

export function mowerView() {
  const shell = viewShell({ title: "Mower", lede: "A read-only view of the mower's backend. Driving, authorising and the emergency stop stay in the operator dashboard.", every: 2000 });
  const dashboard = h(
    "a",
    { class: "btn", href: `${location.protocol}//${location.hostname}:3000/`, target: "_blank", rel: "noopener" },
    icon("external"),
    "Operator dashboard",
  );
  const rollup = h("div");
  const safety = h("div");
  const sensors = h("div");
  const gates = h("div");
  shell.el.append(
    panel("Health", "The backend's own rollup", [dashboard], rollup),
    panel("Safety", "Emergency stop, controller failover and the platform", null, safety),
    panel("Sensors", "As the backend's sensor manager sees them", null, sensors),
    panel("Gates", "Every condition that must hold before the mower may move", null, gates),
  );

  function update(data) {
    const health = data.health;
    setIfChanged(rollup, { h: health.ok, e: health.error, d: health.data }, () => {
      const problem = sectionNotice(health, "Backend health");
      if (problem) return [problem];
      const d = health.data;
      const level = { healthy: "ok", degraded: "warn", critical: "fault" }[d.overall_status] || "unknown";
      return [
        h("div", { class: "actions" }, ageTag(health)),
        readouts(readout("Overall", status(level, d.overall_status || "unknown"), null, null, true), readout("Sensors", status(levelOf(HEALTH_LEVEL, d.sensor_health && d.sensor_health.status), (d.sensor_health && d.sensor_health.status) || "unknown"), null, d.sensor_health && d.sensor_health.detail)),
        table(
          [
            { label: "Subsystem", cell: (r) => r[0].replaceAll("_", " ") },
            { label: "Status", cell: (r) => status(levelOf(HEALTH_LEVEL, r[1].status), r[1].status || "unknown") },
            { label: "Detail", cell: (r) => r[1].detail },
          ],
          Object.entries(d.subsystems || {}),
        ),
      ];
    });

    const controllers = data.controllers;
    const tractor = data.tractor;
    setIfChanged(safety, { c: controllers, t: tractor }, () => {
      const out = [];
      const t = tractor.data;
      const c = controllers.data;
      const tp = sectionNotice(tractor, "Tractor state");
      const cp = sectionNotice(controllers, "Controller status");
      if (tp) out.push(tp);
      if (cp) out.push(cp);
      if (t) {
        out.push(
          readouts(
            readout("Platform", t.enabled ? status("ok", "Enabled") : status("absent", "Disabled"), null, t.enabled ? null : "config/tractor.yaml: enabled is false", true),
            readout("Emergency stop", t.emergency_stop_active ? status("fault", "Latched") : status("ok", "Clear"), null, null, true),
            readout("Authorised", t.authorized ? "Yes" : "No", null, t.interlock_reason || null),
            readout("Engine", t.engine_state || t.engine || "–", null, t.engine_running === undefined ? null : t.engine_running ? "running" : "not running"),
            readout("Blade", t.blade_engaged ? "Engaged" : "Off"),
            readout("Moving", t.moving ? "Yes" : "No", null, t.stop_unconfirmed ? "stop not confirmed" : null),
          ),
        );
      }
      if (c) {
        out.push(
          readouts(
            readout("Controller authority", c.authority || "–"),
            readout("Controller E-stop latch", c.estop_latched ? status("fault", "Latched") : status("ok", "Clear")),
            readout("Failover", (c.failover && c.failover.state) || "–"),
            readout("Alta", (c.peer && c.peer.status) || "–"),
          ),
        );
      }
      return [h("div", { class: "actions" }, ageTag(tractor)), ...out];
    });

    const sensorSection = data.sensors;
    setIfChanged(sensors, { h: health.data && health.data.sensor_health, s: sensorSection }, () => {
      const hc = health.data && health.data.sensor_health && health.data.sensor_health.components;
      const sc = sensorSection.data && sensorSection.data.components;
      const names = [...new Set([...Object.keys(hc || {}), ...Object.keys(sc || {})])];
      if (!names.length) return [sectionNotice(health, "Sensors") || empty("No sensor data", "The backend reported no sensors.")];
      const rows = names.map((name) => {
        const fromHealth = (hc && hc[name]) || {};
        const fromSensors = (sc && sc[name]) || {};
        return { name, status: fromHealth.status || fromSensors.status || "unknown", health: fromHealth.health || null };
      });
      return [
        table(
          [
            { label: "Sensor", cell: (r) => SENSOR_NAMES[r.name] || r.name },
            { label: "Status", cell: (r) => status(levelOf(SENSOR_LEVEL, r.status), SENSOR_TEXT[r.status] || r.status) },
            { label: "Health", cell: (r) => (r.health ? status(levelOf(HEALTH_LEVEL, r.health), r.health) : "–") },
            { label: "Note", cell: (r) => (r.status === "offline" ? "The backend cannot read it: not connected, or its bus is absent." : r.status === "not_fitted" ? "Not declared in config/hardware.yaml." : "") },
          ],
          rows,
          { dim: (r) => r.status === "not_fitted" },
        ),
      ];
    });

    setIfChanged(gates, { t: tractor.ok, g: tractor.data && tractor.data.interlocks }, () => {
      const list = tractor.data && tractor.data.interlocks;
      if (!list) return [sectionNotice(tractor, "Gates") || empty("No gates reported", "The backend reported no interlock list.")];
      const unmet = list.filter((g) => !g.met).length;
      return [
        notice(unmet ? "warn" : "ok", unmet ? `${unmet} of ${list.length} gates are not met: the mower cannot move.` : `All ${list.length} gates are met.`),
        table(
          [
            { label: "Gate", cell: (g) => h("span", { class: "title", text: g.label }) },
            { label: "State", cell: (g) => status(g.met ? "ok" : "warn", g.met ? "Met" : "Not met") },
            { label: "Blocks", cell: (g) => (g.blocks || []).map((b) => b.replaceAll("_", " ")).join(", ") },
            { label: "Why", cell: (g) => g.detail },
          ],
          list,
        ),
      ];
    });
  }

  return { ...shell, update };
}
