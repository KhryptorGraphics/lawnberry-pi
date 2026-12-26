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

## 1. The site file (every machine)

`/etc/lawnberry/site.env` goes on the Pi 5, the Alta, both access point boards and the GPU machine,
the same on all of them. Template: [`config/site.env.example`](../config/site.env.example).

```bash
sudo install -D -m 0644 config/site.env.example /etc/lawnberry/site.env
sudoedit /etc/lawnberry/site.env    # uncomment what differs from the first property
```

Set at least `MOWER_NAME` (the two mowers must not share it), `SITE_NAME`, the addresses,
`GPU_HOST_NAME` and both access points. A program reads the file when it starts: restart it after a
change.

| Key | Read by |
|---|---|
| `MOWER_NAME` | the backend (capture manifests, uploads), `scripts/capture_yard_frames.py` (session names) |
| `GPU_HOST_NAME` | the backend (the dashboard and its messages), `stereo_geometry.py` |
| `PI_ADDRESS` | altapanel, netpanel, `rtk_base_from_rover.py`, `stereo_geometry.py`, `stop_time_bench_on_the_pi.sh`, `install_thor_stereo.sh` |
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
2. **Stereo depth**, once the Alta's relay runs (step 4) and the camera is calibrated (step 6):
   `./scripts/install_thor_stereo.sh --calibration config/stereo_calibration.yaml`
   (with `--tag` or `--model` for the detector; [`stereo-thor-perception.md`](stereo-thor-perception.md)).
   It takes the relay's address from `ALTA_ADDRESS` of the site file (no `--relay` needed) and the
   mount from that checkout's `config/stereo.yaml` with `stereo.local.yaml` over it.
3. **Thor link** (only if the link is used): a new `THOR_LINK_KEY`, and the Pi's
   `config/limits.local.yaml` copied into this checkout, so the planner keeps the Pi's distances
   ([`tractor-platform.md`](tractor-platform.md), "Enabling the Thor link").

## 3. Access points and RTK base

The Pi 5's access point (`PI_ACCESS_POINT`) and the Alta's (`ALTA_ACCESS_POINT`), which also
carries the RTK base. Set up each board as the first property's
([`netpanel.md`](netpanel.md), [`hardware/halow/orange-pi/ap/README.md`](../hardware/halow/orange-pi/ap/README.md),
[`runbooks/rtk-base.md`](runbooks/rtk-base.md)) and set by hand:

- the site file, the board's static address on this house network, its house Wi-Fi uplink;
- the HaLow network name and a **new passphrase** (netpanel's HaLow access point tab);
- a **new panel password**: `cd /opt/netpanel && sudo python3 -m netpanel passwd --state-dir /etc/netpanel`;
- on the base: `sudo bash systemd/install_services.sh --role rtk-base`. It finds its one CP210x
  receiver; with a header UART or two receivers, name it in `/etc/rtk-base/receiver.env`
  (`RTK_BASE_RECEIVER=`). Survey and lock the base where it stands (`rtk-base.md`);
- if the base publishes to a caster, its own mountpoint (netpanel's default is
  `<SITE_NAME>-BASE`), never the first property's;
- without netpanel, this house network in `/etc/rtk-base/lan.nft`.

## 4. Libre Alta

1. The site file, and the cable to the Pi as on every mower ([`runbooks/direct-link.md`](runbooks/direct-link.md)).
2. A **new link key** for this mower, generated once and written to the Alta's
   `/etc/lawnberry/link.env` and the Pi's `.env` ([`controller-link-setup.md`](controller-link-setup.md),
   "The shared key").
3. The programs: [`controller-link-setup.md`](controller-link-setup.md) "Install on the Alta",
   [`imu-on-the-alta.md`](imu-on-the-alta.md) "Deploying", [`npu-detector.md`](npu-detector.md)
   "Install", then [`runbooks/deploy-alta.md`](runbooks/deploy-alta.md) for each later tag.
4. Calibrate this Sense HAT on altapanel's IMU tab (kept in `/var/lib/lawnberry-imu/imu.json`).
5. HaLow: this property's access point names and passphrases in
   `/etc/halow-client/settings.json` (the Alta's access point, the Pi's as `"fallback"`), then
   `halow-client-apply` ([`hardware/halow/alta-pi/README.md`](../hardware/halow/alta-pi/README.md)).
6. The stereo relay: `./scripts/install_stereo_relay_alta.sh` (the GPU machine's address comes from
   the site file).
7. A **new panel password**: `cd /opt/altapanel && sudo python3 -m altapanel passwd --state-dir /etc/altapanel`.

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
   built-in address is the first property's).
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
| Camera calibration | `scripts/stereo_calibrate.py` on the GPU machine (it reads the Alta's relay at `ALTA_ADDRESS`) | `config/stereo_calibration.yaml`, copied to the Pi |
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
  session's `manifest.json` holds `"mower"`. Join them on the training machine, a folder per mower:

  ```bash
  rsync -a kp@<gpu machine>:/home/kp/mower/incoming/<mower>/ incoming/<mower>/
  rsync -a kp@<pi>:/apps/lawnberry-pi/data/yard_frames/ yard_frames/
  rsync -a kp@<pi>:/apps/lawnberry-pi/data/captures/ captures/<mower>/
  ```

## 8. Check: nothing of the first property left behind

On each machine of the second property. The first property's network is 192.168.1.0/24 and these
station names are its own; with the second property on another network, any hit is a value left
behind. No output means none was found:

```bash
sudo grep -rnsE '192\.168\.1\.[0-9]+|WardFontaine|GiggaDev' \
  /etc/lawnberry /etc/default /etc/rtk-base /etc/halow-client /etc/altapanel /etc/netpanel \
  /etc/pi5panel /etc/wpa_supplicant /etc/netplan /etc/NetworkManager/system-connections \
  /etc/systemd/network /etc/systemd/system/*.d /apps/lawnberry-pi/.env \
  /apps/lawnberry-pi/config/*.local.yaml /home/kp/mower/*/config.yaml |
  grep -vE ':[0-9]+:[[:space:]]*#'
ps -eo args | grep -E '192\.168\.1\.[0-9]+|WardFontaine' | grep -v grep
# Pi only: what the backend actually runs with (the unit's built-in values included)
sudo sh -c 'tr "\0" "\n" </proc/$(systemctl show -p MainPID --value lawnberry-backend)/environ' |
  grep -E '192\.168\.1\.'
```

Then confirm `MOWER_NAME` differs from the first mower's, and that the dashboard's AI page names the
GPU machine as `GPU_HOST_NAME` does.
