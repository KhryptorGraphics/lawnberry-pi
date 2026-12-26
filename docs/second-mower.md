# A mower at another property

The same code runs at every property. What differs lives in files a deploy does not replace: the
site file (one per property), local files over the tracked configuration (one per mower), and the
secrets and settings each board already keeps outside git. This page is the order to bring up a
mower of the same kit at a second property. The first property's values are what the programs have
built in, so nothing changes there.

| Each property and mower has its own | Both properties share |
|---|---|
| site file, house network, HaLow networks and passphrases, RTK source and own base | code (a tag) |
| link key, login secret, operator and panel passwords, Thor link key, receiver API key | models |
| calibrations, camera mount, mower size and antenna, map | datasets (joined for training, by mower) |

Never copy a secret, a calibration or a local file from the first mower.

## Before: the boards' systems

Part of what runs on the first property's boards is not in this repository: the drivers and tools of
the HaLow radios, the Pi 5's own kernel, and settings made by hand. So the short way to a second set
of the same boards is a copy of the first one's cards: with the board off, write an image of its card
to a card for the new board. (Not of the Orange Pi's: it also runs something else. Start that board
empty.) Then, on the copy and before anything else:

```bash
N=pi5-b                                              # the old name and a suffix: netpanel finds the boards by it
[ ! -d /etc/cloud ] || sudo touch /etc/cloud/cloud-init.disabled     # it would set up the first board again
sudo hostnamectl set-hostname $N && sudo sed -i "s/^127\.0\.1\.1.*/127.0.1.1 $N/" /etc/hosts
sudo rm -f /etc/ssh/ssh_host_* /etc/machine-id /var/lib/dbus/machine-id     # its own identity
sudo ssh-keygen -A && sudo systemd-machine-id-setup && sudo reboot
```

On the Pi 5 also everything the first mower has put beside the code: login, keys, certificates, map,
plans, recordings, settings and local files. This keeps the built environment, the camera library and
the Hailo models:

```bash
cd /apps/lawnberry-pi && sudo systemctl stop 'lawnberry-*'
git clean -ndx -e .venv -e .local-libcamera -e data/hailo -e node_modules -e dist     # shows the list
git clean -fdx -e .venv -e .local-libcamera -e data/hailo -e node_modules -e dist     # deletes it
```

Do this at the board, not over the first property's network: there the first board has the same
address. A copy still holds what belongs to the first mower. This list was read from the first boards
on 2026-12-26 (not from the Pi Zero 2 W, which refused the login):

| On the copy of | Of the first mower |
|---|---|
| every board | the house Wi-Fi (in `/etc/netplan`, `/etc/wpa_supplicant`, NetworkManager's connections), passwords, all of `~/.ssh` (the first board's own key is there too), and what earlier work left of all this: the `*.bak*` files beside the originals, every backup in `~` and `/root` |
| the Pi 5, its boot partition | the house Wi-Fi's password in `/boot/firmware/network-config`, the login's hash in `/boot/firmware/user-data`, copies of both in `/var/lib/cloud` |
| an access point | `/etc/netpanel` (HaLow network, panel password), `/etc/systemd/system/netpanel.service.d` (its address), `/etc/rtk-base`, and in `/var/lib/rtk-base` the base's surveyed **position** |
| the Alta | the house Wi-Fi of its USB stick, whose name is the first stick's hardware address: `*wlx*` in `/etc/systemd/network`, `/etc/wpa_supplicant`, `/etc/systemd/system` and its `multi-user.target.wants`; `/etc/lawnberry/link.env` (the link key) and `video-relay.json`, `/etc/halow-client`, `/etc/systemd/network/30-halow0.network.d` (routes to the first property's machines), `/etc/altapanel`, `/var/lib/lawnberry-imu/imu.json` |
| the Pi 5, outside `/apps/lawnberry-pi` | `/etc/default/rtk-ntrip*`, `/etc/default/halow-routing`, `/etc/systemd/network/60-halow0.network.d/50-thor.conf` (a route to the first GPU machine), `/etc/pi5panel`, `/etc/gps-admin` |
| the Pi 5, the operator's login | `/etc/lawnberry/operator-auth.env` **and** `/etc/systemd/system/lawnberry-backend.service.d/operator-credential.conf`: this login wins over the one in `.env`, and with the second file alone the backend does not start |

Delete these on the copy; the steps below write this property's. A base that keeps the first
position sends corrections for a place it is not at, a Pi that keeps the first map mows by it, and one
that keeps the login lets the first mower's operators in.

From an empty system instead, these do not come from the repository:

| What | Where it comes from |
|---|---|
| HaLow radio of an access point | the public package [`morse-halow-rpi`](https://github.com/wdonega/morse-halow-rpi), as on the first property's Orange Pi ([`netpanel.md`](netpanel.md), "On an empty board") |
| HaLow radio of the Alta | the sources on the first Alta ([`hardware/halow/alta-pi/README.md`](../hardware/halow/alta-pi/README.md), "On another Alta") |
| HaLow radio of the Pi 5 | the first Pi's kernel, driver and overlay. `morse-halow-rpi` names the same card on a Pi 5 as tested, on Raspberry Pi OS; nobody has tried it with this project |
| Hailo runtime of the Pi 5 | [`deployment-guide.md`](deployment-guide.md), "Hailo Installation" |
| Camera library of the Pi 5 | [`pi5-csi-camera-libcamera-status.md`](pi5-csi-camera-libcamera-status.md), "Build reproduction" |

## 1. The site file (every machine)

`/etc/lawnberry/site.env` goes on the Pi 5, the Alta, both access point boards and the GPU machine,
the same on all of them. Template: [`config/site.env.example`](../config/site.env.example).

```bash
sudo install -d -m 0755 /etc/lawnberry    # also when it exists: a closed folder hides the file from the services
sudo install -m 0644 config/site.env.example /etc/lawnberry/site.env
sudoedit /etc/lawnberry/site.env          # uncomment what differs from the first property
```

Set at least `MOWER_NAME` (the two mowers must not share it), `SITE_NAME`, the addresses,
`GPU_HOST_NAME` and both access points. A program reads the file when it starts: restart it after a
change.

| Key | Read by |
|---|---|
| `MOWER_NAME` | the backend (capture manifests, uploads), `scripts/capture_yard_frames.py` (session names) |
| `GPU_HOST_NAME` | the backend (the dashboard and its messages), `stereo_geometry.py` |
| `PI_ADDRESS` | altapanel, netpanel, `rtk_base_from_rover.py`, `stereo_geometry.py`, `stop_time_bench_on_the_pi.sh`, `install_thor_stereo.sh`, `pull_yard_frames.sh` |
| `ALTA_ADDRESS` | altapanel, netpanel, `stereo_calibrate.py`, `install_thor_stereo.sh` |
| `GPU_HOST_ADDRESS` | `scripts/install_stereo_relay_alta.sh`, `install_thor_receiver.sh` |
| `PI_ACCESS_POINT` | netpanel, pi5panel, halow-watchdog, `install_halow_routing.sh` |
| `ALTA_ACCESS_POINT` | altapanel, netpanel, pi5panel (the own RTK base), halow-watchdog, `rtk_base_from_rover.py` |
| `LAN_SSID` | netpanel (judged only when set) |
| `SITE_NAME` | netpanel (default NTRIP mountpoint `<SITE_NAME>-BASE`) |

## 2. The GPU machine

Set up the machine and its GPU environment as [`gpu-machines.md`](gpu-machines.md) says.
`python3 -m gpu_host track` says which kind of machine it is (`thor` or `v100`); the installers
find their track themselves. The services run as the account `kp`.

1. **Dataset receiver**, from a checkout: `./scripts/install_thor_receiver.sh`. The Pi sends to
   `http://<GPU_HOST_ADDRESS>:15454`. With `--api-key` (a new one for this property) set the same
   `THOR_API_KEY` on the Pi.
2. **Stereo depth**: `./scripts/install_thor_stereo.sh`. Without a calibration it only builds the
   environment the calibration runs in and stops with the command to run. Once the Alta's relay runs
   (step 4) and the camera is calibrated (step 6), run it again with `--tag` or `--model` for the
   detector ([`stereo-thor-perception.md`](stereo-thor-perception.md)).
   It takes the relay's address from `ALTA_ADDRESS` of the site file (no `--relay` needed) and the
   mount from that checkout's `config/stereo.yaml` with `stereo.local.yaml` over it.
3. **Thor link** (only if the link is used): a new `THOR_LINK_KEY`, and the Pi's
   `config/limits.local.yaml` copied into this checkout, so the planner keeps the Pi's distances
   ([`tractor-platform.md`](tractor-platform.md), "Enabling the Thor link"). It runs in the training
   environment (`python3 -m gpu_host install training`).

## 3. Access points and RTK base

The Pi 5's access point (`PI_ACCESS_POINT`) and the Alta's (`ALTA_ACCESS_POINT`), which also
carries the RTK base. Set up each board as [`netpanel.md`](netpanel.md) says ("On an empty board"; on a
copied card only its panel), the base's also as [`runbooks/rtk-base.md`](runbooks/rtk-base.md) says, and
set by hand:

- the site file, the board's static address on this house network, its house Wi-Fi uplink;
- the HaLow network name and a **new passphrase** (netpanel's HaLow access point tab);
- a **new panel password**: `cd /opt/netpanel && sudo python3 -m netpanel passwd --state-dir /etc/netpanel`;
- on the base: `sudo bash systemd/install_services.sh --role rtk-base` (it names the packages that
  are missing). It finds its one CP210x receiver; with a header UART or two receivers, name it in
  `/etc/rtk-base/receiver.env`
  (`RTK_BASE_RECEIVER=`). Survey and lock the base where it stands (`rtk-base.md`);
- if the base publishes to a caster, its own mountpoint (netpanel's default is
  `<SITE_NAME>-BASE`), never the first property's;
- without netpanel, this house network in `/etc/rtk-base/lan.nft`.

## 4. Libre Alta

1. The files of the tag ([`runbooks/deploy-alta.md`](runbooks/deploy-alta.md), step 1): the Alta has no
   checkout, and every file named here is then in `/tmp/lb-alta`. The site file, and the cable to the
   Pi as on every mower ([`runbooks/direct-link.md`](runbooks/direct-link.md)).
2. The house Wi-Fi, when the Alta has a USB stick for it. The interface is named after the stick's own
   hardware address:

   ```bash
   W=$(cd /sys/class/net && echo wlx*)
   printf '[Match]\nName=%s\n[Network]\nDHCP=ipv4\n[DHCPv4]\nRouteMetric=600\n[Link]\nRequiredForOnline=no\n' "$W" |
     sudo tee "/etc/systemd/network/25-wifi-$W.network"
   wpa_passphrase "NAME OF THE HOUSE WI-FI" | grep -v '^\s*#' |     # waits for you to type the passphrase
     sudo install -m 0600 /dev/stdin "/etc/wpa_supplicant/wpa_supplicant-$W.conf"
   sudo systemctl enable --now "wpa_supplicant@$W" && sudo networkctl reload
   ```

   Let the router give this interface the address in `ALTA_ADDRESS`: the GPU machine takes the stereo
   picture from there.
3. A **new link key** for this mower, generated once and written to the Alta's
   `/etc/lawnberry/link.env` and the Pi's `.env` ([`controller-link-setup.md`](controller-link-setup.md),
   "The shared key").
4. The programs: the same page, on an empty system its "The first time" and on a copied card the
   whole page, as for each later tag. The HaLow watchdog on a copied card knows only the first
   property's access points: that page's step 3 replaces it.
5. Calibrate this Sense HAT on altapanel's IMU tab (kept in `/var/lib/lawnberry-imu/imu.json`).
6. HaLow: this property's access point names and passphrases (the Alta's access point, the Pi's as
   `"fallback"`) in `/etc/halow-client/settings.json`. On an empty system the installation of the radio has
   made this file. On a copied card the folder was deleted above; make it from the example:

   ```bash
   sudo install -d -m 0755 /etc/halow-client
   sudo install -m 0600 /tmp/lb-alta/hardware/halow/alta-pi/halow-client/settings.example.json \
     /etc/halow-client/settings.json
   sudoedit /etc/halow-client/settings.json && sudo halow-client-apply
   ```

   [`hardware/halow/alta-pi/README.md`](../hardware/halow/alta-pi/README.md) also says how to keep the GPU
   machine's traffic on HaLow while the Alta has house Wi-Fi.
7. The stereo relay: `./scripts/install_stereo_relay_alta.sh` (the GPU machine's address comes from
   the site file).
8. A **new panel password**: `cd /opt/altapanel && sudo python3 -m altapanel passwd --state-dir /etc/altapanel`.

## 5. Pi 5

1. The system and the code at the same tag as the first mower
   ([`installation-setup-guide.md`](installation-setup-guide.md), [`runbooks/deploy.md`](runbooks/deploy.md)),
   then the site file.
2. `sudo bash systemd/install_services.sh --user kp --operator-credential-file FILE` with a **new
   operator credential**; it also generates this Pi's **login secret**. Never copy the first Pi's
   `.env`.
3. In `/apps/lawnberry-pi/.env`: the controller link variables and the new link key
   ([`controller-link-setup.md`](controller-link-setup.md), "Configure the Pi"), and
   `THOR_BASE_URL=http://<GPU_HOST_ADDRESS>:15454` with `THOR_UPLOAD_ENABLED=1` (the unit's
   built-in address is the first property's). `HALOW_PEER_ADDR` and `HALOW_EXPECTED_SSID` there are
   the first property's access point: set the address and HaLow name of `PI_ACCESS_POINT`.
4. HaLow station ([`systemd/halow-pi5/README.md`](../systemd/halow-pi5/README.md)): this property's
   access point name and passphrase in `/etc/wpa_supplicant/wpa_supplicant-halow0.conf`. Then
   `sudo ./scripts/install_halow_routing.sh`: it writes `/etc/default/halow-routing` with the address
   in `PI_ACCESS_POINT`. It keeps a file that is already there; set `HALOW_PEER_ADDR` in such a file
   by hand.
5. RTK ([`systemd/rtk-rover/README.md`](../systemd/rtk-rover/README.md)): this property's public
   station and login, and its own base's address, in `/etc/default/rtk-ntrip` (the example names
   the first property's station) and `RTK_BASE_ADDR` in `.env`; or choose the source on pi5panel's
   GPS/RTK tab.
6. pi5panel ([`panels/pi5panel/README.md`](../panels/pi5panel/README.md)) with a **new password**.

## 6. Measure this mower

Each measurement goes into its own file, which a deploy keeps.

| What | How | Where |
|---|---|---|
| Levers and throttle | [`runbooks/bench-bring-up.md`](runbooks/bench-bring-up.md), step 5 | `config/tractor.local.yaml` |
| Size and antenna | [`coverage-and-fence.md`](coverage-and-fence.md), "Measuring" | `config/limits.local.yaml` |
| Camera calibration | `/home/kp/mower/stereo_sense/.venv/bin/python scripts/stereo_calibrate.py --out config/stereo_calibration.yaml` on the GPU machine (the environment of step 2; it reads the Alta's relay at `ALTA_ADDRESS`) | `config/stereo_calibration.yaml`, copied to the Pi |
| Camera mount | `scripts/stereo_geometry.py` on the Pi and on the GPU machine, with the same numbers ([`stereo-thor-perception.md`](stereo-thor-perception.md)) | `config/stereo.local.yaml`, `config/thor_link.local.yaml` |
| Sense HAT mounting | [`imu-on-the-alta.md`](imu-on-the-alta.md) | `config/hardware.local.yaml` |
| Cut-line camera (only if used) | [`runbooks/cutline-data.md`](runbooks/cutline-data.md) | `config/cutline.yaml`: tracked, a deploy replaces it, so keep a copy |
| Map, boundary, no-go zones | the Maps page | `data/` |

`config/limits.local.yaml` holds only `mower_cutting_width_m`, `mower_width_m`, `mower_length_m`,
`mower_front_m`, `mower_track_m`, `antenna_ahead_m` and `antenna_right_m`. Any other key, or a value
that is no measurement, holds the mower platform off and says which file and why. For example:

```yaml
antenna_ahead_m: -0.20   # measure your own
antenna_right_m: 0.00
mower_front_m: 1.50
```

`config/thor_link.local.yaml` also holds this property's Thor link settings (`enabled`,
`thor_host`, `bind_host`, the `geofence`). The other limits measured on a mower
(`engine_running_voltage` and `engine_running_sustain_s`) have no local file: a deploy replaces what
is set in `config/limits.yaml`, so keep a note of them.

## 7. What both properties share

- **Code:** the same tag on every machine ([`runbooks/deploy.md`](runbooks/deploy.md),
  [`runbooks/deploy-alta.md`](runbooks/deploy-alta.md); the GPU machine installs from a checkout of
  it).
- **Models:** trained once; each property gets the same files. Pi: the HEF and its sidecar with
  `scripts/install_pi_hef.sh`. GPU machine: the ONNX export and its sidecar with
  `scripts/install_thor_stereo.sh --tag <tag>` (or `--model`). Alta: the TFLite model and
  `yard_classes.txt` into `/opt/lawnberry-npu/models/`
  ([`alta-npu-detections.md`](alta-npu-detections.md)).
- **Datasets:** each property's receiver files a named mower's uploads in
  `<dest>/<MOWER_NAME>/`; yard-frame sessions are named `<MOWER_NAME>-<UTC start>`; a capture
  session's `manifest.json` holds `"mower"`. On this property's GPU machine `scripts/pull_yard_frames.sh` fetches
  the yard frames from its Pi and checks them (`python3 -m gpu_host data` says where to). Join everything on the
  training machine, a folder per mower:

  ```bash
  mkdir -p incoming captures yard_frames
  rsync -a kp@<gpu machine>:/home/kp/mower/incoming/<mower>/ incoming/<mower>/
  rsync -a kp@<gpu machine>:<its data folder>/yard_frames/ yard_frames/
  rsync -a kp@<pi>:/apps/lawnberry-pi/data/captures/ captures/<mower>/
  ```
- **Detector approach tests:** the marked spots and the set-up lie beside the recordings on each Pi, so each mower has
  its own ([`runbooks/detector-approach-tests.md`](runbooks/detector-approach-tests.md)). What they show holds for the
  lawn they were made on.

## 8. Check: nothing of the first property left behind

On each machine of the second property. The first property's network is 192.168.1.0/24 and these
station and HaLow names are its own; with the second property on another network, any hit is a value
left behind. No output means none was found:

```bash
sudo grep -rnsE '192\.168\.1\.[0-9]+|WardFontaine|GiggaDev|pizero-halow|orangepi4pro-halow0' \
  /etc/lawnberry /etc/default /etc/rtk-base /etc/halow-client /etc/altapanel /etc/netpanel \
  /etc/pi5panel /etc/gps-admin /etc/wpa_supplicant /etc/netplan /etc/NetworkManager/system-connections \
  /etc/systemd/network /etc/systemd/system/*.d /apps/lawnberry-pi/.env \
  /apps/lawnberry-pi/config/*.local.yaml /home/kp/mower/*/config.yaml |
  grep -vE ':[0-9]+:[[:space:]]*#'
ps -eo args | grep -E '192\.168\.1\.[0-9]+|WardFontaine' | grep -v grep
# Pi only: what the backend actually runs with (the unit's built-in values included)
sudo sh -c 'tr "\0" "\n" </proc/$(systemctl show -p MainPID --value lawnberry-backend)/environ' |
  grep -E '192\.168\.1\.'
```

Then run this on a board and on its twin at the first property. No line may be the same on both:

```bash
cat /etc/machine-id; ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub
sudo grep -hsE '^(LAWNBERRY_CONTROLLER_LINK_KEY|LAWN_BERRY_AUTH_SECRET)=' \
  /etc/lawnberry/link.env /apps/lawnberry-pi/.env |
  while IFS= read -r l; do echo "${l%%=*} $(printf %s "$l" | sha256sum | cut -c1-12)"; done
```

At last confirm `MOWER_NAME` differs from the first mower's, and that the dashboard's AI page names the
GPU machine as `GPU_HOST_NAME` does.
