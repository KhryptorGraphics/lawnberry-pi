// Network: the interfaces and default routes, and the Wi-Fi station on wlan0
// (saved networks, scan, join, forget). HaLow has its own tab.

import { act, actionButton, confirmDialog } from "./api.js";
import { empty, h, icon, liveAge, notice, panel, readout, readouts, setIfChanged, status, table } from "./dom.js";
import { jobNode, viewShell } from "./view.js";

const SECURITY_TEXT = {
  psk: "WPA2",
  sae: "WPA3",
  open: "Open",
  wpa2: "WPA2",
  wpa3: "WPA3",
  "wpa2/wpa3": "WPA2/WPA3",
  wpa: "WPA",
  wep: "WEP",
  enterprise: "Enterprise",
};
const KIND_TEXT = { ethernet: "Ethernet", wifi: "Wi-Fi", halow: "HaLow" };

function formSecurityFor(scanSecurity) {
  if (scanSecurity === "open") return "open";
  if (scanSecurity === "wpa3") return "sae";
  if (["wpa2", "wpa2/wpa3", "wpa"].includes(scanSecurity)) return "psk";
  return null;
}

function signalLevel(dbm) {
  if (typeof dbm !== "number") return "unknown";
  return dbm >= -67 ? "ok" : dbm >= -78 ? "warn" : "fault";
}

export function networkView({ refresh }) {
  const shell = viewShell({ title: "Network", lede: "Every interface and route, and the Wi-Fi station on wlan0. HaLow and the Alta cable have their own tabs.", every: 5000 });
  let latest = null;

  const interfaces = h("div");
  const routes = h("div");
  const link = h("div");
  const saved = h("div");
  const job = h("div");
  const scanResults = h("div");

  const ssid = h("input", { id: "join-ssid", type: "text", autocomplete: "off", maxlength: "32", required: true, placeholder: "Network name" });
  const security = h(
    "select",
    { id: "join-security" },
    h("option", { value: "psk", text: "WPA2 (PSK)" }),
    h("option", { value: "sae", text: "WPA3 (SAE)" }),
    h("option", { value: "open", text: "Open (no password)" }),
  );
  const passphrase = h("input", { id: "join-pass", type: "password", autocomplete: "new-password", maxlength: "64", placeholder: "8 to 63 characters" });
  const joinButton = h("button", { type: "submit", class: "btn primary" }, icon("network"), "Join");
  const joinNote = h("p", { class: "muted small" });
  security.addEventListener("change", () => {
    passphrase.disabled = security.value === "open";
    passphrase.required = security.value !== "open";
  });
  passphrase.required = true;

  const joinForm = h(
    "form",
    {
      class: "form",
      onsubmit: async (event) => {
        event.preventDefault();
        const name = ssid.value;
        const proceed = await confirmDialog({
          title: `Join ${name}?`,
          body: [
            "wlan0 will switch to this network and the Pi gets a new address on it.",
            "If it does not associate within 45 seconds, the previous configuration is restored.",
          ],
          confirmLabel: "Join",
        });
        if (!proceed) return;
        joinButton.disabled = true;
        const reply = await act("/api/wifi/join", { ssid: name, security: security.value, passphrase: security.value === "open" ? null : passphrase.value }, { success: "Joining. This can take up to 45 seconds." });
        if (reply) passphrase.value = "";
        joinButton.disabled = !!(latest && latest.wifi && latest.wifi.busy);
        refresh();
      },
    },
    h("div", { class: "form-row" }, h("div", { class: "field" }, h("label", { for: "join-ssid", text: "Network name" }), ssid), h("div", { class: "field" }, h("label", { for: "join-security", text: "Security" }), security)),
    h("div", { class: "field" }, h("label", { for: "join-pass", text: "Passphrase" }), passphrase, h("span", { class: "hint", text: "Stored in /etc/netplan/70-pi5panel-wifi.yaml (root only)." })),
    h("div", { class: "actions" }, joinButton),
    joinNote,
  );

  const scanButton = actionButton("Scan", {
    iconName: "scan",
    onclick: async () => {
      const reply = await act("/api/wifi/scan", {}, { success: false });
      if (reply) refresh();
    },
  });

  shell.el.append(
    panel("Wi-Fi (wlan0)", "The station that carries this panel's address on the LAN", null, link, job, saved),
    panel("Join a network", null, null, joinForm),
    panel("Nearby networks", "A scan briefly interrupts wlan0 traffic", [scanButton], scanResults),
    panel("Interfaces", null, null, interfaces),
    panel("Default routes", "The route with the lowest metric carries outgoing traffic", null, routes),
  );

  function pickNetwork(entry) {
    ssid.value = entry.ssid;
    const wanted = formSecurityFor(entry.security);
    if (wanted) {
      security.value = wanted;
      security.dispatchEvent(new Event("change"));
    }
    (security.value === "open" ? joinButton : passphrase).focus();
    ssid.scrollIntoView({ block: "center", behavior: "smooth" });
  }

  function update(data) {
    latest = data;
    const wifi = data.wifi;
    const busy = !!wifi.busy;

    setIfChanged(link, { l: wifi.link, s: wifi.supplicant, p: wifi.present, ip: wifi.ipv4 }, () => {
      if (!wifi.present) return [empty("Not fitted", "wlan0 is not present on this Pi.")];
      const l = wifi.link || {};
      if (!l.connected) {
        return [notice("fault", h("strong", { text: "Not associated." }), " wlan0 has no network.", wifi.supplicant && wifi.supplicant.error ? ` ${wifi.supplicant.error}` : "")];
      }
      return [
        readouts(
          readout("Network", l.ssid || "–", null, l.bssid, true),
          readout("Signal", typeof l.signal_dbm === "number" ? String(l.signal_dbm) : "–", "dBm", typeof l.signal_dbm === "number" ? { ok: "Strong", warn: "Fair", fault: "Weak" }[signalLevel(l.signal_dbm)] : null),
          readout("Frequency", typeof l.freq_mhz === "number" ? (l.freq_mhz / 1000).toFixed(3) : "–", "GHz"),
          readout("Rate", l.tx_bitrate ? l.tx_bitrate.split(" ").slice(0, 2).join(" ") : "–", null, l.rx_bitrate ? `receive ${l.rx_bitrate.split(" ").slice(0, 2).join(" ")}` : null),
          readout("Address", (wifi.ipv4 || []).join(", ") || "none"),
        ),
      ];
    });

    setIfChanged(job, wifi.job, () => [jobNode(wifi.job)]);

    setIfChanged(saved, { s: wifi.saved, e: wifi.saved_error, busy }, () => {
      const items = wifi.saved.length
        ? [
            h(
              "ul",
              { class: "list" },
              wifi.saved.map((n) =>
                h(
                  "li",
                  null,
                  h("div", { class: "grow" }, h("div", { class: "title", text: n.ssid }), h("div", { class: "meta", text: `${SECURITY_TEXT[n.security] || n.security} · ${n.file}` })),
                  n.current ? status("ok", "Connected") : null,
                  actionButton("Forget", {
                    iconName: "trash",
                    kind: "danger small",
                    onclick: async () => {
                      const go = await confirmDialog({
                        title: `Forget ${n.ssid}?`,
                        body: [`wlan0 restarts its supplicant without ${n.ssid}.`, "If wlan0 cannot associate to another saved network within 45 seconds, it is put back."],
                        confirmLabel: "Forget",
                        danger: true,
                      });
                      if (go) await act("/api/wifi/forget", { ssid: n.ssid }, { success: "Forgetting. This can take up to 45 seconds." });
                    },
                  }),
                ),
              ),
            ),
          ]
        : [empty("No saved networks", "Join one below.")];
      if (wifi.saved_error) items.unshift(notice("warn", wifi.saved_error));
      return [h("h4", { class: "visually-hidden", text: "Saved networks" }), ...items];
    });

    joinButton.disabled = busy;
    joinNote.textContent = busy ? "Another Wi-Fi change is still running." : "";

    const scan = wifi.scan || {};
    setIfChanged(scanResults, scan, () => {
      if (scan.error) return [notice("warn", scan.error)];
      if (!scan.scanned_at) return [empty("Not scanned yet", "Choose Scan to list the networks wlan0 can hear.")];
      if (!scan.results.length) return [empty("No networks heard", "The scan found nothing in range.")];
      return [
        h("p", { class: "muted small" }, "Scanned ", liveAge(data.read_at - scan.scanned_at)),
        table(
          [
            { label: "Network", cell: (n) => h("span", { class: "title", text: n.ssid }) },
            { label: "Signal", cell: (n) => status(signalLevel(n.signal_dbm), `${n.signal_dbm} dBm`) },
            { label: "Band", cell: (n) => (n.freq_mhz ? (n.freq_mhz < 3000 ? "2.4 GHz" : "5 GHz") : "–") },
            { label: "Security", cell: (n) => SECURITY_TEXT[n.security] || n.security },
            {
              label: "",
              cell: (n) =>
                n.associated
                  ? status("ok", "Connected")
                  : formSecurityFor(n.security)
                    ? h("button", { type: "button", class: "btn small", onclick: () => pickNetwork(n) }, "Use")
                    : h("span", { class: "muted small", text: "Not supported" }),
            },
          ],
          scan.results,
        ),
      ];
    });

    setIfChanged(interfaces, { i: data.interfaces, v: data.via }, () => [
      table(
        [
          { label: "Interface", cell: (i) => h("span", null, h("span", { class: "data", text: i.name }), i.name === data.via ? h("span", { class: "tag accent", text: " you are here" }) : null) },
          { label: "Kind", cell: (i) => KIND_TEXT[i.kind] || i.kind },
          { label: "State", cell: (i) => status(i.carrier === false ? "fault" : i.state === "up" || (i.state === "unknown" && i.up) ? "ok" : i.up ? "warn" : "absent", i.carrier === false ? "no carrier" : i.state) },
          { label: "IPv4", data: true, cell: (i) => (i.ipv4 || []).join(", ") },
          { label: "MAC", data: true, cell: (i) => i.mac },
          { label: "Driver", data: true, cell: (i) => i.driver },
          { label: "networkd", cell: (i) => (i.networkd ? `${i.networkd.operational}, ${i.networkd.setup}` : "unmanaged") },
        ],
        data.interfaces,
      ),
    ]);

    setIfChanged(routes, data.routes, () =>
      data.routes.length
        ? [
            table(
              [
                { label: "Interface", data: true, cell: (r) => r.device },
                { label: "Gateway", data: true, cell: (r) => r.gateway },
                { label: "Metric", num: true, data: true, cell: (r) => String(r.metric) },
                { label: "Source", data: true, cell: (r) => r.source },
                { label: "Protocol", cell: (r) => r.protocol },
              ],
              data.routes,
            ),
          ]
        : [notice("warn", h("strong", { text: "No default route." }), " This Pi cannot reach anything beyond its directly connected networks.")],
    );
  }

  return { ...shell, update, interval: () => (latest && latest.wifi && latest.wifi.busy ? 1500 : 5000) };
}
