# Deploying a build to the Pi 5

**What it touches.** `/apps/lawnberry-pi` (a git checkout, the only copy of the code the
services run), the frontend's built bundle (`frontend/dist`, not tracked: it is built on the
Pi), the `lawnberry-backend`, `lawnberry-frontend` and `lawnberry-camera` services, and the
admin panel under `/opt/pi5panel`.

**What a deploy replaces.** Everything git tracks, and that includes `config/hardware.yaml`,
`config/limits.yaml`, `config/tractor.yaml`, `config/controllers.yaml` and
`config/thor_link.yaml`. A `git checkout -f` overwrites a local edit to any of them. Only the
untracked files survive by themselves: `.env`, `config/secrets.json`, `data/`, `logs/`, the
`.env.bak-*` copies and `.local-libcamera/`.

The steps below are the ones run for `v3.0.0-rc1` on 2026-12-07 (previous commit `029a906e`).

## The rule

Deploy a **tag**, not a branch. The tag names exactly the commit that passed CI; a branch
head moves under you while the service is restarting.

```bash
git -C /apps/lawnberry-pi remote -v          # must be the repository, not a copy
git -C /apps/lawnberry-pi fetch --tags origin
```

## 1. Before: what is running, and what is local

```bash
cd /apps/lawnberry-pi
git rev-parse HEAD | tee /tmp/pi-prev-commit           # what "Undo" goes back to
git diff > /tmp/pi-local-$(date +%Y%m%d).patch; wc -l /tmp/pi-local-*.patch   # 0 lines: nothing local
git diff --stat -- config                              # a local config edit would be listed here
curl -s http://127.0.0.1:8081/api/v2/tractor/state | python3 -c \
  'import sys,json; d=json.load(sys.stdin); print({k: d.get(k) for k in ("enabled","authorized","engine","blade_engaged")})'
```

Do not deploy while the mower is authorised, the blade is engaged or the engine is running:
the restart drops the backend, and with it every command in force.

Read what the new tag changes in the tracked configuration **before** it is on the Pi, from any
clone:

```bash
git diff $(cat /tmp/pi-prev-commit) v3.0.0-rc1 -- config | grep -E '^[+-]' | grep -vE '^[+-]\s*#'
```

For rc1 that named I2C bus 3 for the PCA9685, the ToF pair, the INA3221 and the BME280 (the
Pi has neither bus 1 nor bus 3 until the overlay line of `docs/tractor-platform.md` is in
`config.txt` and the devices are wired to GPIO22/23), relay pins GPIO26 (blade PTO) and GPIO20
(engine kill), and `enabled: false` for the tractor platform, which is why nothing drives them.

## 2. Check out the tag

```bash
cd /apps/lawnberry-pi
git checkout -qf v3.0.0-rc1
git log --oneline -1
```

`pip install -e .` is not needed for a pure-Python change: the install is editable. Run it
after a dependency change (`git diff <previous> <tag> -- pyproject.toml uv.lock`), and
`npm ci` in `frontend/` after one in `frontend/package-lock.json`. rc1 changed neither.

## 3. Build the frontend bundle

```bash
cd /apps/lawnberry-pi/frontend
rm -rf /tmp/dist-prev && cp -a dist /tmp/dist-prev     # the bundle being served now
npm run build                                          # vue-tsc + vite: about 45 s on the Pi 5
```

A failed build leaves a broken `dist`: put the saved one back (`rm -rf dist && cp -a
/tmp/dist-prev dist`) and stop. The page is served from `dist` by `frontend/server.mjs`, so
without this step the Pi keeps showing the previous user interface over the new backend.

## 4. Units: compare, then install only what changed for this deploy

The installed units are compared with the ones the tag renders. Nothing is written by this:

```bash
cd /apps/lawnberry-pi
rm -rf /tmp/lb-units && mkdir /tmp/lb-units
bash systemd/install_services.sh --destdir /tmp/lb-units --user kp --root /apps/lawnberry-pi >/tmp/lb-units.log
(cd /tmp/lb-units && for f in $(find . -type f | sort); do t="/${f#./}";
   if [ ! -e "$t" ]; then echo "NEW      $t"; elif ! sudo cmp -s "$f" "$t"; then echo "CHANGED  $t"; fi; done)
bash systemd/install_services.sh --dry-run --user kp --root /apps/lawnberry-pi | grep 'would run'
```

A full `sudo bash systemd/install_services.sh` also **enables** every unit in its list
(`lawnberry-health`, `lawnberry-remote-access`, the backup and certificate timers, the HaLow
units). On this Pi several of those are off on purpose, so rc1 installed only the pair that
must change together, the backend and the user-interface server (the backend now trusts the
proxy address the interface server connects from):

```bash
sudo mkdir -p /root/lawnberry-units.bak-$(date +%Y%m%d)
for u in lawnberry-backend lawnberry-frontend; do
  sudo cp -an /etc/systemd/system/$u.service /root/lawnberry-units.bak-$(date +%Y%m%d)/
  sudo install -m 0644 /tmp/lb-units/etc/systemd/system/$u.service /etc/systemd/system/$u.service
done
sudo systemctl daemon-reload
```

The drop-ins in `/etc/systemd/system/lawnberry-backend.service.d/` (the GPS socket, the
operator credential file, the Thor upload switch) are not touched by either path.

Left as installed on 2026-12-07, each differing from the tag: `halow-lan-routes.service`,
`halow-txcap.service` and their scripts under `/usr/local/sbin`, `lawnberry-database.service`,
`lawnberry-health.service` (disabled), and the units the Pi has never had
(`lawnberry-backup.*`, `lawnberry-cert-renewal.*`, `lawnberry-remote-access.service`). The RTK
rover units belong to `--role rtk-rover` and are not part of an application deploy.

## 5. The admin panel

```bash
sudo tar -C /opt -czf /root/pi5panel.bak-$(date +%Y%m%d).tgz pi5panel
sudo rsync -a --delete --exclude __pycache__ /apps/lawnberry-pi/panels/pi5panel/pi5panel/ /opt/pi5panel/pi5panel/
sudo cmp /apps/lawnberry-pi/panels/pi5panel/deploy/pi5panel.service /etc/systemd/system/pi5panel.service
```

## 6. Restart and check

```bash
sudo systemctl restart lawnberry-camera lawnberry-backend lawnberry-frontend pi5panel
sleep 15
systemctl is-active lawnberry-backend lawnberry-frontend lawnberry-camera pi5panel
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8081/health                    # 200
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:3000/                          # 200
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:3000/api/v2/camera/stereo/status   # 200, through the UI server
curl -s http://127.0.0.1:8081/api/v2/sensors/imu/status | head -c 200                   # running, a small last_read_age_s
curl -s http://127.0.0.1:8081/api/v2/camera/stereo/status                                # state active, frame_count rising
curl -s -o /tmp/left.jpg -w '%{http_code} %{size_download}\n' 'http://127.0.0.1:8081/api/v2/camera/stereo/frame?eye=left'
curl -s http://127.0.0.1:8081/api/v2/ai/detectors | head -c 400                          # hailo online, frames named stereo_left_*
sudo journalctl -u lawnberry-backend -u lawnberry-camera -u lawnberry-frontend --since -2min -p warning --no-pager
```

`eye` is `left` or `right`; any other value is a 400. The camera service owns both cameras, so
it is restarted with the backend.

## Undo

```bash
cd /apps/lawnberry-pi && git checkout -qf "$(cat /tmp/pi-prev-commit)"
rm -rf frontend/dist && cp -a /tmp/dist-prev frontend/dist
for u in lawnberry-backend lawnberry-frontend; do sudo cp -a /root/lawnberry-units.bak-*/$u.service /etc/systemd/system/; done
sudo tar -C /opt -xzf /root/pi5panel.bak-*.tgz
sudo systemctl daemon-reload
sudo systemctl restart lawnberry-camera lawnberry-backend lawnberry-frontend pi5panel
```

A deploy that fails its health check is undone the same way; the unit's own logs
(`journalctl -u lawnberry-backend -n 50`) say why it did not come up.
