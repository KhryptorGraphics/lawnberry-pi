# HaLow topology and the link monitor

How the HaLow (S1G, 902-928 MHz) radios are arranged today, and how the backend's link monitor
(`backend/src/services/halow_link_service.py`, `GET /api/v2/halow/link`) judges the link on that
arrangement. Measured on the boards on 2026-12-07.

## Topology

| Board | Role | HaLow interface and address |
|---|---|---|
| Raspberry Pi Zero 2 W (`pizero`, `192.168.1.16` on Wi-Fi) | Access point, being brought up (2026-12-07: the radio does not probe yet, see `hardware/halow/pi-zero/ap/README.md` "Status"): `hostapd_s1g`, SSID `orangepi4pro-halow0` (kept so the stations change nothing), S1G operating class 71, channel 28, SAE with management-frame protection. The Seeed WM1302 HAT moved here from the Orange Pi, and the Zero also carries the RTK base's LC29H(BS) | `halow0` bridged into `br-ap`; the bridge holds only `192.168.1.16/32`, `wlan0` stays the routed uplink |
| Raspberry Pi 5 (`192.168.1.60` on Wi-Fi) | Station | `halow0`, house-LAN lease `192.168.1.184/24` (route metric 700) |
| Libre Alta (`192.168.1.63` on Wi-Fi) | Station | `halow0`, house-LAN lease `192.168.1.93/24` (route metric 700) |

The Zero's NetPanel relay (`netpanel-relay.service`) relays DHCP from the house router and
answers ARP on both sides, so the stations get ordinary house-LAN addresses over the radio. The
Orange Pi 4 Pro (`192.168.1.61`) was the access point until 2026-12-07 and is powered off; its hats
moved to the Zero (files and the differences in `hardware/halow/pi-zero/ap/`, the Orange Pi's in
`hardware/halow/orange-pi/ap/`). The older OpenMANET Pi Zero access point (`giggahalow`, `10.41.254.1`)
is retired: nothing answers that address.

Both stations also have Wi-Fi on the same LAN with a lower route metric. That is deliberate (the
Wi-Fi is the faster uplink while it works) and it is why the routing table cannot be used to judge
the radio.

## Decision: the probe is bound to the radio, the route is information

With two uplinks to one LAN, "the route to the access point uses the HaLow interface" is false on
a healthy radio. Measured on the Pi 5 while the Orange Pi was the access point (the Zero's address is `192.168.1.16`; the
reasoning is the same):

| Command | Result |
|---|---|
| `ip route get 192.168.1.61` | `dev wlan0` (the Wi-Fi) |
| `ping -I halow0 -c 3 -W 3 192.168.1.61` | 3 of 3 answered, 4.0 / 4.5 / 4.9 ms |
| `ping -I halow0 -c 3 -W 1 192.0.2.1` (an address nobody holds) | 0 answered, exit 1 |

The old rule therefore reported `degraded` ("peer traffic not using halow0 (route dev=wlan0)")
for a radio that answered every probe. The monitor now:

- probes the access point with a ping bound to the HaLow interface (`ping -I <iface>`), so an
  answer can only have crossed the radio;
- reads the association from `iw dev <iface> link`: SSID and BSSID, and whether the SSID is the
  expected one;
- reports the routing table's outgoing interface as `route_dev`, for information only.

| State | Rule |
|---|---|
| `up` | Associated (to the expected SSID, when one is set) and the bound probe answered |
| `degraded` | Associated, but the bound probe went unanswered or the SSID is not the expected one |
| `down` | Not associated (nothing is probed) |
| `unknown` | No HaLow interface, no probe address configured, or `ping` cannot run on this host |

Hysteresis and recovery are unchanged: `failure_threshold` failed checks before `down`,
`recovery_threshold` before the ladder may act, and the backend stays observe-only unless
`HALOW_ENABLE_RECOVERY=1` (the privileged halow-link units own the repair). A check that could not
run (`unknown`) never counts as a failure and never starts recovery.

## Configuration (backend environment, `/apps/lawnberry-pi/.env`)

| Key | Default | Meaning |
|---|---|---|
| `HALOW_IFACE` | found by driver | HaLow interface; normally found by its Morse Micro driver |
| `HALOW_PEER_ADDR` | unset | Address to probe over the radio. Unset: nothing is probed and the link reads `unknown`, "peer not configured". The Pi 5 and the Alta use `192.168.1.16` (the Zero, the access point) |
| `HALOW_EXPECTED_SSID` | unset | The access point this station belongs on. Unset: the SSID is reported but not judged. Today `orangepi4pro-halow0` |
| `HALOW_LOCAL_ADDR` | unset | Address the recovery ladder re-applies; unset disables that step |
| `HALOW_CHECK_INTERVAL_S` | `10` | Seconds between checks |
| `HALOW_ENABLE_RECOVERY` | `0` | `1` lets this process run the recovery ladder |

`POST /api/v2/halow/link/check` runs one check at once and returns the fresh status. It never
recovers anything, even with recovery enabled. The dashboard's HaLow panel calls it from its
"Check now" button.

## The probe needs CAP_NET_RAW

`ping` opens a raw socket. The Pi 5's `net.ipv4.ping_group_range` is `1 0` (unprivileged ICMP
sockets off), and the backend runs with `NoNewPrivileges=yes`, which ignores the file capability on
`/usr/bin/ping`. Measured on the Pi 5:

| Sandbox | Result of `ping -I halow0 -c 3 -W 3 192.168.1.61` |
|---|---|
| `setpriv --no-new-privs`, no capability | `socket: Operation not permitted`, exit 2 |
| `NoNewPrivileges=yes` with `AmbientCapabilities=CAP_NET_RAW` | 3 of 3 answered, exit 0 |

`systemd/lawnberry-backend.service` grants `CAP_NET_RAW` (ambient and bounding set). A backend
unit without it reports the link `unknown` with the reason, never `down`.
