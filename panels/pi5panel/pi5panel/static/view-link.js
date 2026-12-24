// Alta link: the direct Ethernet cable to the Libre Alta and the controller heartbeat over it.

import { act, actionButton, confirmDialog } from "./api.js";
import { age, duration, empty, h, int, liveAge, notice, num, panel, readout, readouts, setIfChanged, status } from "./dom.js";
import { ageTag, sectionNotice, viewShell } from "./view.js";

const PEER_LEVEL = { ok: "ok", late: "warn", lost: "fault", not_configured: "absent" };

export function linkView({ refresh }) {
  const shell = viewShell({ title: "Alta link", lede: "The direct cable between the Pi 5 (eth0) and the Libre Alta, and the controller heartbeat that runs over it.", every: 2000 });
  const cable = h("div");
  const ping = h("div");
  const controllers = h("div");
  const rearm = actionButton("Re-arm…", {
    iconName: "refresh",
    kind: "danger",
    onclick: async () => {
      const go = await confirmDialog({
        title: "Re-arm the controller failover?",
        body: ["This clears the reported failover latch after a controller fault. It is accepted only while the Alta is answering and hears this Pi.", "It moves nothing; afterwards the mower can be authorised again."],
        confirmLabel: "Re-arm",
        danger: true,
      });
      if (!go) return;
      const reply = await act("/api/link/rearm", {});
      if (reply) refresh();
    },
  });
  rearm.disabled = true;

  shell.el.append(
    h("div", { class: "grid wide" }, panel("Cable", "eth0, no gateway and no DNS: this link carries the controller traffic only", null, cable), panel("Round trip to the Alta", "Five pings every ten seconds, bound to eth0", null, ping)),
    panel("Controller heartbeat", "Reported by the LawnBerry backend", [rearm], controllers),
  );

  function update(data) {
    setIfChanged(cable, { p: data.present, c: data.carrier, a: data.addresses, s: data.speed_mbps, o: data.operstate }, () => {
      if (!data.present) return [empty("Not fitted", "eth0 is not present on this Pi.")];
      const level = data.carrier ? "ok" : "fault";
      return [
        readouts(
          readout("Carrier", status(level, data.carrier ? "Cable connected" : data.carrier === false ? "No carrier" : "Unknown"), null, null, true),
          readout("Link speed", data.speed_mbps ? String(data.speed_mbps) : "–", data.speed_mbps ? "Mbit/s" : null),
          readout("This Pi", (data.addresses || []).join(", ") || "no address"),
          readout("The Alta", data.peer),
        ),
        data.carrier === false ? notice("fault", "The Ethernet cable to the Alta is not connected, or the Alta is off. The controller heartbeat cannot run without it.") : null,
      ];
    });

    const p = data.ping || {};
    setIfChanged(ping, p, () => {
      if (p.measuring && !("ok" in p)) return [empty("Measuring", "The first round trip is being measured.")];
      if (!p.ok) return [notice("fault", h("strong", { text: "The Alta does not answer." }), ` ${p.error || "No reply."}`)];
      return [
        readouts(
          readout("Round trip", num(p.rtt_ms, 2), "ms", `min ${num(p.rtt_min_ms, 2)}, max ${num(p.rtt_max_ms, 2)}`, true),
          readout("Loss", int(p.loss_pct), "%", `${p.received} of ${p.sent} replies`),
          readout("Measured", p.measured_at ? liveAge(data.read_at - p.measured_at) : "–"),
        ),
      ];
    });

    const section = data.controllers;
    const c = section && section.data;
    rearm.disabled = !(c && c.failover && c.failover.state === "fault_latched");
    rearm.title = rearm.disabled ? "Nothing is latched" : "";
    setIfChanged(controllers, { s: section, c }, () => {
      const problem = sectionNotice(section, "Controller status");
      if (problem) return [h("div", { class: "actions" }, ageTag(section)), problem];
      const peer = c.peer || {};
      const hb = c.heartbeat || {};
      const fo = c.failover || {};
      const out = [
        readouts(
          readout("Peer", status(PEER_LEVEL[peer.status] || "unknown", peer.status || "unknown"), null, peer.name, true),
          readout("Last heard", peer.last_seen_age_ms === null || peer.last_seen_age_ms === undefined ? "Not yet" : age(peer.last_seen_age_ms / 1000), null, peer.missed_heartbeats ? `${peer.missed_heartbeats} missed` : null),
          readout("Failover", fo.state || "–", null, fo.since_age_s !== undefined ? `for ${duration(fo.since_age_s)}` : null),
          readout("Authority", c.authority || "–", null, c.simulated ? "simulated" : "real hardware"),
          readout("E-stop latch", c.estop_latched ? "Latched" : "Clear"),
          readout("Heartbeat", `${hb.transport || "–"}`, null, hb.period_ms ? `every ${hb.period_ms} ms; late after ${hb.late_after_ms}, lost after ${hb.lost_after_ms}` : null),
          readout("Sent / received", `${int(hb.sent)} / ${int(peer.received)}`, null, peer.rejected ? `${int(peer.rejected)} rejected` : null),
          readout("Alta hears us", peer.hears_us === null || peer.hears_us === undefined ? "Unknown" : peer.hears_us ? "Yes" : "No"),
        ),
      ];
      if (peer.detail) out.push(notice(peer.status === "ok" ? "ok" : "warn", peer.detail));
      if (fo.detail) out.push(notice(fo.state === "fault_latched" ? "fault" : "info", fo.detail));
      if (hb.error) out.push(notice("fault", hb.error));
      return [h("div", { class: "actions" }, ageTag(section)), ...out];
    });
  }

  return { ...shell, update };
}
