# Deploying a build to the Libre Alta

**What it touches.** `/opt/lawnberry` (the heartbeat agent, the tilt sender, the NPU detector and
the decoder they share), the panel in `/opt/altapanel`, and the units of these four. The settings in
`/etc/lawnberry` and `/etc/altapanel`, the calibration in `/var/lib/lawnberry-imu` and the models in
`/opt/lawnberry-npu/models` stay. The Alta has no checkout: it gets the files of a tag.

**Together with the Pi** ([`deploy.md`](deploy.md)): both ends of the heartbeat and of the detector
stream come from one tag. The Pi takes the restart for a loss of the Alta, and that stops the mower
(R36): do not deploy while it is authorised, and re-arm both sides afterwards.

## 1. Send the files of the tag

On a computer with the repository:

```bash
T=v3.1.0
git archive $T controller_agent alta_imu alta_npu yard_perception panels/altapanel systemd |
  ssh ubuntu@192.168.1.63 'rm -rf /tmp/lb-alta && mkdir /tmp/lb-alta && tar -xf - -C /tmp/lb-alta'
```

Everything below runs on the Alta.

## 2. Before: keep what runs now, and look for work done by hand

```bash
units="lawnberry-controller-agent lawnberry-imu lawnberry-npu lawnberry-npu-overlay altapanel"
B=/root/alta.bak-$(date +%Y%m%d-%H%M).tgz; echo "$B"      # write the name down: "Undo" needs it
sudo tar -C / --exclude=__pycache__ -czf "$B" opt/lawnberry opt/altapanel \
  etc/lawnberry $(for u in $units; do echo etc/systemd/system/$u.service; done)
cd /tmp/lb-alta
for p in controller_agent alta_imu alta_npu yard_perception; do diff -rq -x __pycache__ /opt/lawnberry/$p $p; done
diff -rq -x __pycache__ /opt/altapanel/altapanel panels/altapanel/altapanel
```

A file that differs is an older version, or somebody changed it here by hand. Compare it with the tag
that is installed now before it is overwritten: on 2026-12-23 the fix that lets the tilt sender wait
for the cable's address after a boot was on this board only.

## 3. Install

```bash
cd /tmp/lb-alta
for p in controller_agent alta_imu; do
  sudo rsync -rt --delete --exclude=__pycache__ $p/ /opt/lawnberry/$p/
done
sudo sh systemd/alta-npu/install.sh                    # alta_npu, yard_perception and the NPU's units
sudo rsync -rt --delete --exclude=__pycache__ panels/altapanel/altapanel/ /opt/altapanel/altapanel/
sudo install -m 0644 systemd/lawnberry-controller-agent.service systemd/lawnberry-imu.service \
  panels/altapanel/deploy/altapanel.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo sh -c 'cd /opt/lawnberry; set -a; . /etc/lawnberry/link.env; python3 -m controller_agent --check'
sudo systemctl restart lawnberry-controller-agent lawnberry-imu lawnberry-npu altapanel
```

`--check` must print one `OK:` line; anything else says what to repair before the restart.

**The cut line** is off while `cutline_model` in `/etc/lawnberry/npu.json` is `""` or missing. To
switch it on, put `cutline.tflite` and `cutline.json` into `/opt/lawnberry-npu/models/`
([`alta-cutline.md`](../alta-cutline.md)), write
`"cutline_model": "/opt/lawnberry-npu/models/cutline.tflite"` into that file and restart
`lawnberry-npu`.

## 4. Check, then re-arm both sides

The NPU compiles its model for about a minute after the start.

```bash
systemctl is-active lawnberry-controller-agent lawnberry-imu lawnberry-npu altapanel
cd /opt/lawnberry && python3 -m controller_agent --status | grep -E '"(status|hears_us|state)"'
sudo curl -s --unix-socket /run/lawnberry-imu/api.sock http://localhost/status | head -c 300; echo
cat /run/lawnberry-npu/status.json; echo                # delegate teflon, a rate near 5
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:1337/                              # 200
sudo journalctl -u lawnberry-controller-agent -u lawnberry-imu -u lawnberry-npu --since -3min -p warning --no-pager
```

The NPU's `last_error` keeps the last error since its start (a restart of the Pi leaves a feed
time-out there): what matters is that the counts in `errors` stop growing.

On the Pi: `curl -s http://127.0.0.1:8081/api/v2/controllers` (peer `ok`),
`.../api/v2/sensors/imu/status` (source `real`) and `.../api/v2/ai/detectors` (`alta_npu` with
`online: true`).

Then re-arm, in either order: `cd /opt/lawnberry && sudo python3 -m controller_agent --rearm` here,
and **Re-arm** on the Controllers page for the Pi
([`controller-link-setup.md`](../controller-link-setup.md)). Without it the Pi refuses to authorise
the mower.

## Undo

`/root` is closed to `ubuntu`, so no `*` finds the archive there; name it. Nothing is removed
unless the archive can be read:

```bash
sudo ls /root/                                      # take the one step 2 wrote before the first try
B=/root/alta.bak-YYYYMMDD-HHMM.tgz
sudo tar -tzf "$B" >/dev/null &&
  sudo rm -rf /opt/lawnberry/controller_agent /opt/lawnberry/alta_imu /opt/lawnberry/alta_npu \
    /opt/lawnberry/yard_perception &&
  sudo tar -C / -xzf "$B"
sudo systemctl daemon-reload
sudo systemctl restart lawnberry-controller-agent lawnberry-imu lawnberry-npu altapanel
```

Then re-arm both sides as in step 4.
