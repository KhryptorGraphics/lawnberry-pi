# HaLow topology and the link monitor

How the HaLow (S1G, 902-928 MHz) radios are arranged today, and how the backend's link monitor
(`backend/src/services/halow_link_service.py`, `GET /api/v2/halow/link`) judges the link on that
arrangement. The probe was measured on the boards on 2026-12-07; the topology is that of 2026-12-23.

## Topology

This table is the one place for the access points' addresses and names. Every copy in the repository
is compared with it (`tests/unit/test_halow_addresses.py`): change it here first, and the test names
the copies that are left behind.

It describes property A. Another property gives its own addresses and names in its site file,
`/etc/lawnberry/site.env` (`config/site.env.example`), which the panels and the Alta's
`halow-watchdog` read; without the file or a key they use the values here.

| Board | Role | HaLow interface and address |
|---|---|---|
| Orange Pi 4 Pro (`192.168.1.36`) | Access point, SSID `orangepi4pro-halow0`: serves the Pi 5, and the Alta while the Pi Zero is away | `halow0` bridged into `br-ap`; the bridge holds only `192.168.1.36/32` |
| Pi Zero 2 W (`192.168.1.16`) | Access point, SSID `pizero-halow`: serves the Alta; also the RTK base | `halow0` bridged into `br-ap`; the bridge holds only `192.168.1.16/32` |
| Raspberry Pi 5 (`192.168.1.60` on Wi-Fi) | Station of the Orange Pi | `halow0`, a house-LAN lease that changes (route metric 700); see "The Pi 5's HaLow address" |
| Libre Alta (`192.168.1.63` on Wi-Fi) | Station of the Pi Zero, with the Orange Pi as its fallback | `halow0`, a house-LAN lease that changes (route metric 700); see "The Alta's HaLow address" |

**One access point away.** `settings.json` on the Alta takes an optional
`"fallback": {"ssid", "passphrase"}`. `halow-client-apply` then writes both networks and ranks the main
one higher, so the Alta joins the Orange Pi whenever the Pi Zero is off the air. A connected supplicant
does not look for a better network, so on the fallback `halow-watchdog` asks for a scan every 5
minutes; the supplicant moves back once a scan hears the main network. The watchdog probes the
gateway and both access points (the site file's; `HALOW_PROBE_HOSTS` overrides them) and is content
with one answer. The Alta's panel names the fallback when it is in use.

Read on the Pi 5 on 2026-12-23, 13:23 CST: `halow0` on `orangepi4pro-halow0`; a ping bound to the
radio got 3 of 3 answers from the Orange Pi and none from the Pi Zero. So the Pi 5 probes the Orange
Pi, never the other access point. The Orange Pi was away from 2026-12-10 to 2026-12-11 and came back
at this address; before that it was `192.168.1.61`, where nothing answers now.

The access point's NetPanel relay (`netpanel-relay.service`) relays DHCP from the house router
and answers ARP on both sides, so the stations get ordinary house-LAN addresses over the radio.
Each access point runs its own. Retired, and answering nothing: the Pi Zero's earlier `giggahalow`
AP (`10.41.254.1`).

**The relay announces its stations.** Answering ARP was not enough: the Wi-Fi chips of both access
points (Orange Pi `aic8800`, Pi Zero `brcmfmac`) answer ARP for their own address in firmware and drop
the requests for any other, so the relay was never asked. Nobody in the house LAN reached a station,
and the stations reached neither the Thor nor the router over the radio (100 % loss), while the link
read `up`. Since 2026-12-23 the relay (`panels/netpanel/netpanel/ap.py`) announces every station it
heard within the last 15 s to the LAN every 2 s, by broadcast and to each neighbour. Measured
afterwards, 50 to 60 s each:

| Way | Answered |
|---|---|
| Thor to Pi 5, connections | 118 of 118 |
| Thor to Alta, connections | 100 of 100 |
| Pi 5 to Thor, pings | 299 of 300 |
| Alta to Thor, pings | 249 of 250 |

Both stations also have Wi-Fi on the same LAN with a lower route metric. That is deliberate (the
Wi-Fi is the faster uplink while it works) and it is why the routing table cannot be used to judge
the radio.

**Two access points close together desense each other.** Measured on 2026-12-11 (PR #75) with both
at 26 dBm a few metres apart and the Pi 5 on the Orange Pi: the serving link still passed 250 of
250 pings; under load it averaged 18.9 ms with 27.1 % receive checksum (FCS) errors while both
access points ran, and 25.2 ms with 19.9 % while the Pi Zero's was stopped. The loss did not move,
the error rate did. Put the two apart, or turn one down, before relying on both at range.

### The Pi 5's HaLow address

It is a lease from the house router, and it changes: `.184` on 2026-12-07, `.197` on 2026-12-10,
`.245` on 2026-12-22. The radio had a different MAC each time (`76:3a:08:7f:1d:22`,
`02:00:00:00:00:61`, `02:00:00:00:00:60`), so a reservation at the router would not hold either. No
file may name this address as fixed. Read it when it is needed:

- on the Pi 5: `ip -4 addr show halow0`;
- from another board: `addresses` in `GET /api/v2/halow/link`
  (`curl -s http://192.168.1.60:8081/api/v2/halow/link`, or `http://10.73.56.1:8081/...` from the Alta
  over the cable).

### The Alta's HaLow address

A lease as well: `.93` until 2026-12-24, `.94` on 2026-12-26, when `.93` already belonged to another
device. No file may name it as fixed. Read it on the Alta (`ip -4 addr show halow0`, or the Devices
card of its panel).

## Decision: the probe is bound to the radio, the route is information

With two uplinks to one LAN, "the route to the access point uses the HaLow interface" is false on
a healthy radio. Measured on the Pi 5 on 2026-12-07:

| Command | Result |
|---|---|
| `ip route get <access point>` | `dev wlan0` (the Wi-Fi) |
| `ping -I halow0 -c 3 -W 3 <access point>` | 3 of 3 answered, 4.0 / 4.5 / 4.9 ms |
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
| `up` | Associated (to the expected SSID, when one is set), the access point answered the bound probe, and something behind it did too or was not checked |
| `degraded` | Associated, but the bound probe went unanswered, or the SSID is not the expected one, or the access point answers and nothing behind it did for `failure_threshold` checks (3) |
| `down` | Not associated (nothing is probed) |
| `unknown` | No HaLow interface, no probe address configured, or `ping` cannot run on this host |

**Behind the access point.** An access point can answer for itself while it passes nothing on: on
2026-12-23 both stations were cut off that way while the link read `up`. So when the access point has
answered, a second ping, bound to the radio like the first, asks one address behind it: the gateway of
the HaLow interface's own default route (the house router; the same one
`scripts/halow_wifi_failover.sh` uses), or `HALOW_BEYOND_ADDR`. The status carries the address
(`beyond_addr`), the answer (`beyond_reachable`; null means "not checked") and the silent checks in a
row (`beyond_failures`). It is not checked when the interface has no default route, when the gateway is
the access point itself, or when the access point did not answer. The station is not at fault, and
restarting it does not help: these checks are counted apart from the station's own failures and never
start the recovery ladder. Look at the access point, its relay (above) and its cable or Wi-Fi.

`up` still does not say that others reach the station from the house LAN. From the Thor:
`ping -c 5 <the station's HaLow address>`.

Hysteresis and recovery of the radio itself: `failure_threshold` failed checks before `down`,
`recovery_threshold` before the ladder may act, and the backend stays observe-only unless
`HALOW_ENABLE_RECOVERY=1` (the privileged halow-link units own the repair). A check that could not
run (`unknown`) never counts as a failure and never starts recovery.

## Configuration (backend environment, `/apps/lawnberry-pi/.env`)

The backend's unit also loads `EnvironmentFile=-/etc/default/halow-routing`, the same file the
privileged `halow-*` scripts read (`systemd/halow-pi5/halow-routing.pi5`, installed once by
`scripts/install_halow_routing.sh`). It is read **after** `.env`, so a key set there wins: the
access point the monitor probes is the access point the routing ladder uses, and there is one
file to change when it moves. On a host without that file the keys below are the only source.

| Key | Default | Meaning |
|---|---|---|
| `HALOW_IFACE` | found by driver | HaLow interface; normally found by its Morse Micro driver |
| `HALOW_PEER_ADDR` | unset | Address to probe over the radio. Unset: nothing is probed and the link reads `unknown`, "peer not configured". The Pi 5 uses its access point, the Orange Pi |
| `HALOW_BEYOND_ADDR` | unset | Address behind the access point for the second probe. Unset: the gateway of the HaLow interface's default route; without one, nothing behind it is checked |
| `HALOW_EXPECTED_SSID` | unset | The access point this station belongs on. Unset: it is read from the station's own supplicant (`/etc/wpa_supplicant/wpa_supplicant-halow0.conf`), so it does not have to be written twice; with neither, the SSID is reported but not judged. On the Pi 5 the Orange Pi's |
| `HALOW_LOCAL_ADDR` | unset | Address the recovery ladder re-applies; unset disables that step |
| `HALOW_CHECK_INTERVAL_S` | `10` | Seconds between checks |
| `HALOW_ENABLE_RECOVERY` | `0` | `1` lets this process run the recovery ladder |

`POST /api/v2/halow/link/check` runs one check at once and returns the fresh status. It never
recovers anything, even with recovery enabled. The dashboard's HaLow panel calls it from its
"Check now" button.

## The panels' device cards

The Alta panel (`panels/altapanel`) pings each machine over HaLow and over the LAN, from the
interface that is on the house network (never `eth0`, the controller cable). The addresses, the
access point's name and the panel links come from the site file (`PI_ADDRESS`, `ALTA_ADDRESS`,
`ALTA_ACCESS_POINT`). The Alta's own HaLow address is what `halow0` holds at that moment; the Pi 5's
it asks for over the cable each time (`addresses`, above), and while the Pi does not tell, the card
says "not known", not "down". The access points' panel (`panels/netpanel`) looks for a machine among
its own stations and says the same of one that is not there.

## The probe needs CAP_NET_RAW

`ping` opens a raw socket. The Pi 5's `net.ipv4.ping_group_range` is `1 0` (unprivileged ICMP
sockets off), and the backend runs with `NoNewPrivileges=yes`, which ignores the file capability on
`/usr/bin/ping`. Measured on the Pi 5:

| Sandbox | Result of `ping -I halow0 -c 3 -W 3 <access point>` |
|---|---|
| `setpriv --no-new-privs`, no capability | `socket: Operation not permitted`, exit 2 |
| `NoNewPrivileges=yes` with `AmbientCapabilities=CAP_NET_RAW` | 3 of 3 answered, exit 0 |

`systemd/lawnberry-backend.service` grants `CAP_NET_RAW` (ambient and bounding set). A backend
unit without it reports the link `unknown` with the reason, never `down`.
