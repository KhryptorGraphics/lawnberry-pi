# netpanel — the access points' network and RTK-base panel

`netpanel` is the LAN administration panel of the two HaLow access points
(`docs/halow-topology.md`): the **Pi Zero 2 W**, which serves the Alta and hosts the RTK base
station's receiver, and the **Orange Pi 4 Pro**, which serves the Pi 5. It is
a standalone standard-library Python 3.10 package: `http.server` and a hand-written single-page
frontend, no framework, no build step, and no import from `backend/`.

The copy here is the source of record; it was taken from `/home/kp/netpanel` on the board.

## Tabs

| Tab | What it shows |
|---|---|
| Overview | CPU, memory, SoC temperature, disk and uptime; the uplink (the house Wi-Fi) and its route |
| Wi-Fi | NetworkManager profiles and scan; join and forget run inside a NetworkManager checkpoint that is rolled back unless it is confirmed |
| Interfaces | NICs, addresses, routes, and reachability of the Pi 5 and the Alta (cached). Their HaLow addresses are leases: they are looked up among this access point's stations, and a machine that is not there is "not known", not down |
| HaLow access point | `halow0` AP behind `netpanel-ap@halow0`: associated stations, per-station signal and traffic from `hostapd_cli_s1g all_sta`, Morse counters (the driver reports placeholder 5 GHz numbers through nl80211, so these come from the driver's own debugfs and `mmrc_table_csv`), relay health and association events |
| RTK base | The LC29H(BS) workflow — survey, lock, cold power cycle, verify, streaming — read from `/var/lib/rtk-base`, plus the live stream decoded from the service's local TCP output; editing what `rtk-base.service` publishes (`/etc/rtk-base/stream.json`, `str2str.env`, `lan.nft`) |
| Services | Status, recent log and restart for the units this box depends on; a "danger" unit requires its name typed on the page |

A NetworkManager change runs inside a checkpoint that is rolled back unless the operator confirms it
(`POST /api/confirm`; `POST /api/revert` rolls back at once), an access-point apply runs as one
background job at a time, and a restart of a dangerous unit needs its name typed on the page.

## The property's values

The panel reads the site file, `/etc/lawnberry/site.env` (the same file on every machine of a
property, `config/site.env.example`; `LAWNBERRY_SITE_FILE` names another one), when it starts. Every
key is optional; without one the panel uses property A's value
(`docs/halow-topology.md`). A line it cannot use is logged and ignored.

| Key | Used for |
|---|---|
| `PI_ADDRESS`, `ALTA_ADDRESS` | the Pi 5's and the Alta's house-LAN addresses: probes and panel links |
| `LAN_SSID` | the house Wi-Fi `wlan0` is expected to join. Without it the joined name is shown but not judged |
| `PI_ACCESS_POINT`, `ALTA_ACCESS_POINT` | `name,address,SSID`; the address this board holds is its expected uplink address |
| `SITE_NAME` | the default NTRIP mountpoint, `<SITE_NAME>-BASE` (a mountpoint saved on the RTK base tab wins) |

A machine on HaLow is looked for among this access point's stations by the host name its panel gives
(`pi5` and `ubuntu-22`, also with a suffix such as `pi5-b`); the first Alta also by its radio's MAC.

## Install

The panel lives at `/opt/netpanel` and keeps its state, including the admin password hash, in
`/etc/netpanel`:

```bash
sudo mkdir -p /opt/netpanel /etc/netpanel
sudo cp -a netpanel /opt/netpanel/            # this directory's netpanel/ package
sudo chmod 700 /etc/netpanel

# Set (or reset) the admin password; it is read from the terminal, never from argv:
cd /opt/netpanel && sudo python3 -m netpanel passwd --state-dir /etc/netpanel

# Run it: port 1337, all interfaces, state in /etc/netpanel
cd /opt/netpanel && sudo python3 -m netpanel serve --host 0.0.0.0 --port 1337 --state-dir /etc/netpanel
```

It runs as root because it drives NetworkManager, `systemctl`, `hostapd_cli_s1g` and the bridge.
`serve` refuses to start until a password exists, and says which command to run. On a board without an
RTK base add `--network-only`: the page then has no Base station tab, card or service.

## Units

Three units, from [`hardware/halow/orange-pi/ap/`](../../hardware/halow/orange-pi/ap/README.md). What an
empty board needs besides them: [`docs/netpanel.md`](../../docs/netpanel.md), "On an empty board".

| Unit | Purpose |
|---|---|
| `netpanel.service` | The panel itself, running `python3 -m netpanel serve` (with `--network-only` in that file: take the option out on the board that carries the RTK base) |
| `netpanel-ap@.service` | One instance per HaLow radio (`netpanel-ap@halow0`), running `python3 -m netpanel.ap run <radio>`: hostapd, the `br-ap` bridge, client bookkeeping |
| `netpanel-relay.service` | `python3 -m netpanel.ap relay`: DHCP relay, proxy ARP on the uplink and towards the clients, and an announcement of every client on the uplink every 2 s |

The panel also reports `morse-halow.service` and `intel5300-wifi.service` (safe to restart, after a
plain confirmation), `NetworkManager.service` (dangerous: the unit name must be typed on the page)
and `rtk-base.service` (not restarted from here — the RTK base tab manages it, because starting it
opens the receiver's port).

## Tests

Run from the repository root (this is the CI step):

```bash
python3 -m unittest discover -s panels/netpanel/tests -t panels/netpanel     # 162 tests
```

On the board, from inside the panel directory, the same suite runs as

```bash
python3 -m unittest discover -s tests
```

The tests substitute every external program and the backend through fakes in `tests/fakes.py`;
`tests/devserver.py` serves the real handlers over fixture data for browser work. `tests/fixtures/`
holds captures from the board (`hostapd_cli_s1g`, `iw station dump`, Morse statistics and counters,
the LC29H(BS) MSM7 stream).

## Lint

`panels/netpanel/ruff.toml` sets this directory's policy: Python 3.10, 120 columns, the repository's
rule set (`E`, `F`, `I`, `UP`, `B`), and no `ruff format` (the source is not formatter-normalised).

## What it does not do

It never controls the mower: no motion, blade or mission route exists in this panel. Driving stays in
the operator dashboard on the Pi 5.
