# netpanel — the access points' network and RTK-base panel

Each board of the mower has its own panel on port 1337. This page describes the one on the two HaLow
access points (addresses: `halow-topology.md`): the **Pi Zero 2 W**, which serves the Alta and
carries the RTK base station, and the **Orange Pi 4 Pro**, which serves the Pi 5.

| Board | Panel | Port | Source | Install path | State directory |
|---|---|---|---|---|---|
| Pi Zero 2 W (HaLow AP, RTK base), Orange Pi 4 Pro (HaLow AP) | `netpanel` | 1337 | `panels/netpanel/` | `/opt/netpanel` | `/etc/netpanel` |

## What it manages

- **NetworkManager links** (`netpanel/nm.py`): profiles and scan, join and forget. Every change runs
  inside a NetworkManager checkpoint, so a change that cuts off the browser rolls back on its own
  unless the operator confirms it on the page (`POST /api/confirm` / `POST /api/revert`).
- **The HaLow access point** (`netpanel/ap.py`, `netpanel/halow.py`): `halow0` runs under
  `netpanel-ap@halow0.service` and joins the `br-ap` bridge. `netpanel-relay.service` turns that
  bridge into an extension of the uplink's LAN — a DHCP relay plus proxy ARP, because a Wi-Fi
  station uplink cannot carry other devices' MAC addresses. It also announces each station on the
  LAN every 2 seconds: the Wi-Fi chips of both access points drop ARP requests for any address but
  their own, so with proxy ARP alone the stations reach nobody and nobody reaches them, while the
  link itself looks healthy. To check, open a connection to a station's HaLow address from a LAN
  machine; `ip neigh show <address>` must then say `REACHABLE`. The page shows the stations, their
  signal and traffic, Morse driver counters and association events; the Morse driver reports
  placeholder 5 GHz numbers through nl80211, so the link numbers come from `hostapd_cli_s1g` and the
  driver's debugfs instead.
- **The RTK base's stream and firewall** (`netpanel/rtkbase.py`, `netpanel/rtcm.py`): the
  LC29H(BS) workflow (survey, lock, cold power cycle, verify, streaming) is read from
  `/var/lib/rtk-base`; the receiver itself is only touched through `rtk-base-configure`, one action
  at a time. Editing what `rtk-base.service` publishes writes `/etc/rtk-base/stream.json` and
  renders `str2str.env` and `lan.nft`. The live corrections are decoded from the service's local TCP
  output, so the page reports message types and ages without opening the receiver's port.
- **Services and devices** (`netpanel/services.py`, `netpanel/devices.py`): status, recent log and
  restart for the units the box depends on — `netpanel.service`, `netpanel-ap@halow0`,
  `netpanel-relay`, `morse-halow`, `intel5300-wifi`, `rtk-base`, `NetworkManager` — where a restart
  that cuts a link other machines use requires the unit name typed, and reachability of the Pi 5
  and the Alta.

It never controls the mower: no motion, blade or mission route exists in this panel. Driving stays in
the operator dashboard on the Pi 5 (`:3000`).

## Install

`panels/netpanel/` is a standalone standard-library Python 3.10 package (no framework, no build
step, no import from `backend/`). See `panels/netpanel/README.md` for the full procedure; the short
form on the board is:

```bash
sudo mkdir -p /opt/netpanel /etc/netpanel
sudo cp -a panels/netpanel/netpanel /opt/netpanel/
cd /opt/netpanel && sudo python3 -m netpanel passwd --state-dir /etc/netpanel
sudo systemctl restart netpanel
```

The admin password is read from the terminal by the `passwd` command and stored as an scrypt hash in
`/etc/netpanel/auth.json` (mode 0600); `serve` refuses to start until that file exists. Sessions are
in memory, so a panel restart means signing in again.

A board without an RTK base runs `serve --network-only`: no Base station tab, card or service. The
unit in the repository is the Orange Pi's and has the option; on the board that carries the base, take
it out.

### On an empty board

The radio's driver, firmware, overlay and tools come from the public package
[`morse-halow-rpi`](https://github.com/wdonega/morse-halow-rpi) (GPL-2.0). The first property's Orange Pi
has run on its 0.2.4 since 2026-12-11. On the Pi Zero 2 W its page calls it untested; nobody here has
tried it there.

1. The system, a static address on the house Wi-Fi (`wlan0`: netpanel reads its uplink there) through
   NetworkManager, and the packages the panel uses. It starts its own `dhcp-helper`, so the system's
   service must not:

   ```bash
   sudo apt-get install -y network-manager iw nftables dhcp-helper
   sudo systemctl disable --now dhcp-helper
   ```

2. The radio. Install the package as its page says (an Orange Pi needs its kernel headers first) and
   answer its questions with the board and role `none`, because netpanel runs the access point. Then,
   for the Seeed card (the Heltec card is `hc01p`):

   ```bash
   sudo halow-setup board wm6108 US && sudo halow-setup off
   echo 'ACTION=="add", SUBSYSTEM=="net", DRIVERS=="morse_spi", NAME="halow0"' |
     sudo tee /etc/udev/rules.d/70-halow0.rules
   sudo ln -s /usr/sbin/hostapd_s1g /usr/sbin/hostapd_cli_s1g /usr/local/sbin/    # where netpanel looks
   sudo ln -s /usr/sbin/morse_cli /usr/local/bin/
   ```

3. The panel (the commands above, without the restart), then from the repository its units and the two
   NetworkManager files. The other files of that directory belong to the driver the board had before:

   ```bash
   cd hardware/halow/orange-pi/ap
   sudo cp -r netpanel.service netpanel-relay.service netpanel-ap@.service netpanel-ap@halow0.service.d /etc/systemd/system/
   sudo cp 90-netpanel-ap.conf 91-prefer-wifi-uplink.conf /etc/NetworkManager/conf.d/
   sudo systemctl daemon-reload && sudo systemctl enable netpanel
   ```

4. `sudo reboot`. `ip link show halow0` must find the radio; `sudo halow-check` says what is wrong
   when it does not. On the panel's Access points tab give the HaLow network its name and passphrase and
   enable it: that starts `netpanel-ap@halow0` now and at every boot.

## Tests

The suite is part of CI, run from the repository root:

```bash
python3 -m unittest discover -s panels/netpanel/tests -t panels/netpanel     # 166 tests
```

In `panels/netpanel/tests/`, `fakes.py` substitutes every external program and the backend,
`fixtures/` holds captures from the board (`hostapd_cli_s1g`, `iw station dump`, Morse statistics
and MMR counters, an LC29H(BS) MSM7 stream), and `devserver.py` serves the real handlers over them
for browser work.
