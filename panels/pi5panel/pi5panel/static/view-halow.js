// HaLow: the Pi 5's station link to its access point. The Pi 5 is a station only.

import { act, actionButton, confirmDialog } from "./api.js";
import { duration, empty, h, int, liveAge, notice, num, panel, readout, readouts, setIfChanged, status, table } from "./dom.js";
import { jobNode, viewShell } from "./view.js";

const UNIT_LEVEL = { active: "ok", activating: "warn", reloading: "warn", failed: "fault", inactive: "absent" };

function mcsHistogram(radio) {
  const counts = radio.tx_mcs_recent || radio.tx_mcs;
  if (!counts || !counts.length) return null;
  const peak = Math.max(1, ...counts);
  const label = radio.tx_mcs_recent ? `Frames sent per MCS in the last ${radio.tx_mcs_recent_s} s` : "Frames sent per MCS since the radio started";
  const bars = counts.map((value, i) => {
    const bar = h("div", { class: "bar", title: `MCS ${i}: ${int(value)} frames` });
    bar.style.height = `${Math.max(1, Math.round((value / peak) * 100))}%`;
    return h("div", { class: "bin" }, bar, h("div", { class: "bin-label", text: String(i) }));
  });
  return h("div", null, h("div", { class: "muted small", text: label }), h("div", { class: "histogram", role: "img", "aria-label": label }, bars));
}

function channelText(channel) {
  if (!channel || channel.freq_mhz === null || channel.freq_mhz === undefined) return null;
  const s1g = channel.s1g;
  const parts = [];
  if (s1g) parts.push(`S1G channel ${s1g.channel}`);
  parts.push(`${channel.freq_mhz} MHz`);
  if (channel.bw_mhz) parts.push(`${channel.bw_mhz} MHz wide`);
  return parts.join(" · ");
}

const lede = (ap) => `The sub-GHz link to ${ap ? `the ${ap}` : "its"} access point. This Pi is a station only.`;

export function halowView({ refresh }) {
  const shell = viewShell({ title: "HaLow", lede: lede(), every: 3000 });
  let latest = null;
  let filled = false;

  const link = h("div");
  const radio = h("div");
  const job = h("div");
  const units = h("div");
  const scanResults = h("div");
  const log = h("pre", { class: "log", tabindex: "0" });

  // Station settings
  const stationSsid = h("input", { id: "hs-ssid", type: "text", maxlength: "32", autocomplete: "off" });
  const stationSecurity = h("select", { id: "hs-sec" }, h("option", { value: "sae", text: "WPA3 (SAE)" }), h("option", { value: "psk", text: "WPA2 (PSK)" }));
  const stationPass = h("input", { id: "hs-pass", type: "password", maxlength: "63", autocomplete: "new-password", placeholder: "Leave empty to keep the saved passphrase" });
  const expectedSsid = h("input", { id: "hs-exp-ssid", type: "text", maxlength: "32", autocomplete: "off", placeholder: "Not set: the backend's choice is used" });
  const expectedBssid = h("input", { id: "hs-exp-bssid", type: "text", maxlength: "17", autocomplete: "off", placeholder: "aa:bb:cc:dd:ee:ff (optional)" });
  const stationButton = h("button", { type: "submit", class: "btn primary" }, "Save settings");
  const stationNote = h("p", { class: "muted small" });
  const stationForm = h(
    "form",
    {
      class: "form",
      onsubmit: async (event) => {
        event.preventDefault();
        const body = { ssid: stationSsid.value, security: stationSecurity.value, expected_ssid: expectedSsid.value, expected_bssid: expectedBssid.value };
        if (stationPass.value) body.passphrase = stationPass.value;
        const changesStation = latest && (latest.settings.ssid !== stationSsid.value || latest.settings.security !== stationSecurity.value || stationPass.value);
        if (changesStation) {
          const go = await confirmDialog({
            title: "Change the HaLow station?",
            body: ["The station file is rewritten and wpa_supplicant reloads it.", "If halow0 does not associate within 45 seconds, the previous file is restored."],
            confirmLabel: "Apply",
          });
          if (!go) return;
        }
        const reply = await act("/api/halow/settings", body, { success: changesStation ? "Applying. This can take up to 45 seconds." : "Saved." });
        if (reply) {
          stationPass.value = "";
          filled = false;
          refresh();
        }
      },
    },
    h("div", { class: "form-row" }, h("div", { class: "field" }, h("label", { for: "hs-ssid", text: "Access point name" }), stationSsid), h("div", { class: "field" }, h("label", { for: "hs-sec", text: "Security" }), stationSecurity)),
    h("div", { class: "field" }, h("label", { for: "hs-pass", text: "Passphrase" }), stationPass, h("span", { class: "hint", text: "Written to /etc/wpa_supplicant/wpa_supplicant-halow0.conf (root only); never shown here." })),
    h("div", { class: "form-row" }, h("div", { class: "field" }, h("label", { for: "hs-exp-ssid", text: "Expected access point" }), expectedSsid), h("div", { class: "field" }, h("label", { for: "hs-exp-bssid", text: "Expected BSSID" }), expectedBssid)),
    h("p", { class: "hint muted small", text: "The expected access point only drives the “on the expected AP” check; it does not change what halow0 joins." }),
    h("div", { class: "actions" }, stationButton),
    stationNote,
  );

  // Transmit power
  const txLegal = h("input", { id: "tx-legal", type: "checkbox" });
  const txReduced = h("input", { id: "tx-reduced", type: "number", min: "1", max: "30", step: "1" });
  const txGain = h("input", { id: "tx-gain", type: "number", min: "0", max: "30", step: "0.1" });
  const txSummary = h("p", { class: "muted small" });
  const txForm = h(
    "form",
    {
      class: "form",
      onsubmit: async (event) => {
        event.preventDefault();
        const reply = await act("/api/halow/txpower", { max_legal: txLegal.checked, reduced_dbm: Number(txReduced.value), antenna_gain_dbi: Number(txGain.value) });
        if (reply) {
          filled = false;
          refresh();
        }
      },
    },
    h("div", { class: "form-row" }, h("div", { class: "field" }, h("label", { for: "tx-gain", text: "Antenna gain (dBi)" }), txGain), h("div", { class: "field" }, h("label", { for: "tx-reduced", text: "Reduced power (dBm)" }), txReduced)),
    h("label", { class: "choice" }, txLegal, "Transmit at the legal maximum for this antenna"),
    txSummary,
    h("div", { class: "actions" }, h("button", { type: "submit", class: "btn primary" }, "Apply power")),
  );

  const scanButton = actionButton("Scan", {
    iconName: "scan",
    onclick: async () => {
      const reply = await act("/api/halow/scan", {}, { success: false });
      if (reply) refresh();
    },
  });
  const reconnect = actionButton("Reassociate", { iconName: "refresh", onclick: () => act("/api/halow/reconnect", {}) });
  const restart = actionButton("Restart supplicant", {
    iconName: "restart",
    onclick: async () => {
      const go = await confirmDialog({ title: "Restart wpa_supplicant@halow0?", body: ["The link drops for a few seconds while the supplicant restarts and associates again."], confirmLabel: "Restart" });
      if (go) await act("/api/halow/restart", {});
    },
  });

  shell.el.append(
    panel("Link", null, [reconnect, restart], link, job),
    panel("Radio", "The Morse Micro MM6108's own counters; the driver's placeholder signal figures are not shown", null, radio),
    h("div", { class: "grid wide" }, panel("Station and expected access point", null, null, stationForm), panel("Transmit power", "US limits: 30 dBm conducted, 36 dBm EIRP", null, txForm)),
    panel("Nearby access points", "A scan briefly interrupts the link", [scanButton], scanResults),
    panel("Units", null, null, units),
    panel("Recent log", "halow-bringup, wpa_supplicant@halow0, txcap, failover and the timers", null, h("details", null, h("summary", { text: "Show the last 40 lines" }), log)),
  );

  function fillForms(data) {
    if (filled) return;
    filled = true;
    const s = data.settings;
    stationSsid.value = s.ssid || "";
    stationSecurity.value = s.security === "psk" ? "psk" : "sae";
    expectedSsid.value = s.expected_ssid || "";
    expectedBssid.value = s.expected_bssid || "";
    txLegal.checked = !!data.tx.max_legal;
    txReduced.value = String(data.tx.reduced_dbm);
    txGain.value = String(data.tx.antenna_gain_dbi);
  }

  function update(data) {
    latest = data;
    shell.lede.textContent = lede(data.access_point);
    fillForms(data);
    const busy = !!data.busy;
    stationButton.disabled = busy || !data.settings.file_present;
    stationNote.textContent = !data.settings.file_present ? "The station file does not exist: the HaLow station is not set up on this Pi." : busy ? "Another HaLow action is still running." : "";

    setIfChanged(link, { p: data.present, d: data.driver_loaded, st: data.station, ip: data.ipv4, e: data.expected, m: data.mac }, () => {
      if (!data.present) {
        return data.driver_loaded
          ? [notice("fault", h("strong", { text: "halow0 is missing." }), " The morse driver is loaded but the radio did not come up.")]
          : [empty("Not fitted", "No HaLow driver is loaded on this Pi.")];
      }
      const st = data.station || {};
      const out = [];
      if (!st.available) out.push(notice("fault", st.error || "wpa_supplicant does not answer."));
      const connected = st.state === "COMPLETED";
      out.push(
        readouts(
          readout("State", status(connected ? "ok" : "fault", connected ? "Associated" : st.state || "Unknown"), null, null, true),
          readout("Access point", st.ssid || "–", null, st.bssid || null, true),
          readout("Address", (data.ipv4 || []).join(", ") || "none"),
          readout("Security", st.key_mgmt || "–"),
          readout("MAC", data.mac || "–"),
        ),
      );
      const e = data.expected || {};
      out.push(
        e.match === null || e.match === undefined
          ? notice("info", e.detail || "No expected access point is configured.")
          : e.match
            ? notice("ok", e.detail, e.source ? ` (expected from the ${e.source})` : "")
            : notice("warn", e.detail, e.source ? ` (expected from the ${e.source})` : ""),
      );
      return out;
    });

    setIfChanged(job, data.job, () => [jobNode(data.job)]);

    const r = data.radio;
    setIfChanged(radio, { r, tx: data.tx, n: data.rssi_note, p: data.present }, () => {
      if (!data.present || !r) return [empty("No radio data", "halow0 is not present.")];
      if (r.available === false) return [notice("warn", r.error || "morse_cli is not available.")];
      const out = [];
      if (r.errors && r.errors.length) out.push(notice("warn", r.errors.join(" ")));
      const tx = data.tx;
      out.push(
        readouts(
          readout("Channel", channelText(r.channel) || "–", null, r.channel && r.channel.primary_bw_mhz ? `primary ${r.channel.primary_bw_mhz} MHz, index ${r.channel.primary_index}` : null),
          readout("Signal", "Not reported", null, data.rssi_note),
          readout("Noise", num(r.noise_dbm, 0), "dBm"),
          readout("SNR", r.snr_db === null || r.snr_db === undefined ? "No estimate" : num(r.snr_db, 0), r.snr_db === null || r.snr_db === undefined ? null : "dB"),
          readout("TX power", tx.applied_dbm !== null && tx.applied_dbm !== undefined ? num(tx.applied_dbm, 0) : "–", "dBm", tx.configured_dbm !== null ? `configured ${tx.configured_dbm} dBm, limit ${tx.max_legal_dbm}` : `limit ${tx.max_legal_dbm}`),
          readout("TX round trip", r.tx_success_pct === null ? "–" : num(r.tx_success_pct, 0), "%", r.tx_ack_timeout !== null ? `${int(r.tx_ack_timeout)} ACK timeouts` : null),
          readout("RX FCS errors", r.rx_fcs_fail_pct === null ? "–" : num(r.rx_fcs_fail_pct, 2), "%", r.rx_fcs_fail !== null ? `${int(r.rx_fcs_fail)} frames` : null),
          readout("Beacons", int(r.beacons_rx), null, r.beacon_loss ? `${int(r.beacon_loss)} lost` : "none lost"),
          readout("Interference", r.interference_dbm === null ? "–" : num(r.interference_dbm, 0), r.interference_dbm === null ? null : "dBm"),
          readout("Chip", num(r.chip_temp_c, 0), "°C", r.firmware ? `firmware ${r.firmware}` : null),
          readout("Radio uptime", duration(r.radio_uptime_s)),
        ),
      );
      const histogram = mcsHistogram(r);
      if (histogram) out.push(histogram);
      return out;
    });

    txSummary.textContent = `Legal maximum for ${data.tx.antenna_gain_dbi} dBi: ${data.tx.max_legal_dbm} dBm. Target now ${data.tx.target_dbm} dBm; the radio reports ${data.tx.applied_dbm === null ? "no value" : data.tx.applied_dbm + " dBm"}.${data.tx.country === "US" ? "" : ` The radio's country is ${data.tx.country || "unknown"}, so the US limit cannot be applied here.`}`;

    const scan = data.scan || {};
    setIfChanged(scanResults, scan, () => {
      if (!scan.scanned_at) return [empty("Not scanned yet", "Choose Scan to list the HaLow access points in range.")];
      if (!scan.results.length) return [empty("No access points heard", "The scan found none.")];
      return [
        h("p", { class: "muted small" }, "Scanned ", liveAge(data.read_at - scan.scanned_at)),
        table(
          [
            { label: "Access point", cell: (a) => h("span", null, h("span", { class: "title", text: a.ssid || "(hidden)" }), a.configured ? h("span", { class: "tag accent", text: " configured" }) : null) },
            { label: "BSSID", data: true, cell: (a) => a.bssid },
            { label: "Signal", cell: (a) => (a.signal_dbm === null ? "–" : `${a.signal_dbm} dBm (as scanned)`) },
            { label: "Channel", cell: (a) => (a.operating ? `S1G ${a.operating.channel} · ${a.operating.mhz} MHz · ${a.operating.bw_mhz} MHz` : a.primary ? `S1G ${a.primary.channel} · ${a.primary.mhz} MHz` : "–") },
            { label: "Security", data: true, cell: (a) => a.flags },
          ],
          scan.results,
        ),
      ];
    });

    setIfChanged(units, data.units, () => [
      table(
        [
          { label: "Unit", data: true, cell: (u) => u.unit },
          { label: "State", cell: (u) => (u.installed ? status(UNIT_LEVEL[u.state] || "warn", `${u.state}${u.sub_state && u.sub_state !== u.state ? ` (${u.sub_state})` : ""}`) : status("absent", "Not installed")) },
          { label: "Since", cell: (u) => (u.since ? liveAge(data.read_at - u.since, "") : "–") },
          { label: "Restarts", num: true, cell: (u) => (u.restarts === null ? "–" : String(u.restarts)) },
        ],
        data.units,
        { dim: (u) => !u.installed },
      ),
    ]);

    const text = (data.log || []).join("\n");
    if (log.textContent !== text) log.textContent = text || "No log lines.";
  }

  return { ...shell, update, interval: () => (latest && latest.busy ? 1500 : 3000) };
}
