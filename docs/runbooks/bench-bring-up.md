# Bench bring-up: the three boards

The bench is the Pi 5 (rover), the Libre Alta (backup controller and IMU host) and the Pi 5's
HaLow access point. This page is the order that works, and what each step proves. The RTK base
and the Alta's access point are on the Pi Zero 2 W (`192.168.1.16`, [`rtk-base.md`](rtk-base.md)).

## 1. Power and reach

| Board | Address | Login |
|---|---|---|
| Pi 5 | `192.168.1.60` | `kp` |
| Libre Alta | `192.168.1.63` | `ubuntu` (ssh key, sudo) |
| Orange Pi 4 Pro (HaLow AP `orangepi4pro-halow0`) | `192.168.1.36` | `kp` |

`ssh <user>@<addr> hostname` for each. The Pi 5 takes about a minute after power-on before
`sshd` answers.

## 2. The direct link

`docs/runbooks/direct-link.md`. Both ends must show carrier `1` and their `10.73.56.x/30`
address before anything else is worth checking.

## 3. The Pi's services

```bash
systemctl is-active lawnberry-backend lawnberry-frontend pi5panel
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8081/health   # 200
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:1337/        # 200 (the panel)
```

Ports that belong to what: `1337` pi5panel (the Pi's admin panel), `3000` the Vue frontend,
`8081` the backend. `wifi-halow-admin` (`1337`), `wificommand` (`1377`) and `gps-admin`
(`8088`), which pi5panel replaced, stay disabled.

## 4. The IMU

`docs/runbooks/imu-stream.md`. On a healthy bench it ends with `source: real` and an age under
20 ms.

## 5. The levers and the throttle

For one person at the mower. Until this is done, "neutral" is 1500 µs, an
example value nobody has measured, and every stop commands it. The backend therefore keeps the
mower platform switched off and says `not calibrated`.

**Touches.** The two drive levers and the throttle lever, through their servos, and the file
`config/tractor.local.yaml` on the Pi. No relay, no blade, no engine.

**First:**

- The mounts and rods are fitted ([`mounts-and-prints.md`](mounts-and-prints.md)), and the levers
  return to neutral by hand **with the servos without power**
  ([`safety-acceptance.md`](safety-acceptance.md), section 10). If they do not, stop here.
- Engine off and key out, both drive wheels lifted on rated stands, blade disconnected.
- The switch or plug of the servo power is within reach. If the Pi dies or the program is killed,
  the servo board holds its last pulse and only cutting the servo power ends it.
- `sudo i2cdetect -y 3` shows the servo board at `41`.

**Measure:**

```bash
sudo systemctl stop lawnberry-backend
cd /apps/lawnberry-pi
.venv/bin/python -m backend.src.cli.lever_calibration
```

The program asks for these conditions and then leads through the left lever, the right lever and
the throttle. Only one servo has a pulse at a time, and it moves only while you press a key.

- **The first pulse turns the servo at once**, wherever it stands. The first time, take the rod off
  the lever before it, and put it back when the servo stands where the rod fits with the lever at
  neutral.
- **Full forward and full reverse are where the lever may go, not where it stops.** Stay short of
  the mechanical stop: a blocked servo pushes on with about 295 N at the adapter pin
  ([`mounts-and-prints.md`](mounts-and-prints.md)).
- "Forward begins" and "reverse begins" are the play of the lever and the rod. They are recorded;
  no command is corrected for them. Where the wheels begin to turn shows only with the engine
  running (stage 2 of `safety-acceptance.md`).
- On one lever forward is probably the *shorter* pulse, because the two servo mounts are mirror
  images. That is right.
- No pulse leaves `us_min`..`us_max` of `config/tractor.yaml` (levers 1000 to 2000 µs, throttle 1100
  to 1900 µs). If a lever reaches that limit first, set the adapter on the servo or the rod length
  anew (`hardware/mounts/INSTALL.md`, sections 2 and 4) instead of widening the limit.
- `q` or Ctrl-C ends it at any time. So do a closed terminal, a fault of the servo board and two
  minutes without a key. The servo then goes to its last known neutral and gets no more pulses, and
  nothing is stored. If the last line says `NOT CONFIRMED`, cut the servo power.

At the end it shows the old and the new values and stores them only after a yes. One actuator
alone: `… lever_calibration calibrate left_lever`.

**Check, then start the backend:**

```bash
.venv/bin/python -m backend.src.cli.lever_calibration verify
sudo systemctl start lawnberry-backend
```

`verify` moves each lever to its stored neutral and asks whether it stands there, then has you
switch the servo power off, push each lever and let go. One "NO" and the mower stays off.

**Write down** (all pulses in µs):

| | Full reverse / idle | Reverse begins | Neutral | Forward begins | Full forward / full | Forward is the longer or shorter pulse | Date, who |
|---|---|---|---|---|---|---|---|
| Left lever | | | | | | | |
| Right lever | | | | | | | |
| Throttle | | – | – | – | | | |

| `verify` | Stands at neutral | Returns from forward | Returns from backward | Date, who |
|---|---|---|---|---|
| Left lever | | | | |
| Right lever | | | | |

**Undo.** `.venv/bin/python -m backend.src.cli.lever_calibration undo` goes back to the values
before (the file `config/tractor.local.yaml.bak`); a second undo takes that back. A running
backend keeps the values it started with: `sudo systemctl restart lawnberry-backend`.

**Again** after any work on a rod, an adapter, a clamp, a servo or the servo board, and when a lever
no longer stands at neutral. A deploy keeps the values: the file is not in git. A file that is
broken or incomplete keeps the platform switched off and the backend names what is wrong with it.

## 6. What the bench cannot tell you

Whether a detector sees what it has to see ([`detector-approach-tests.md`](detector-approach-tests.md)).
The HaLow link is a short-range AP association here and not the field link, and no acceptance
criterion in `docs/tractor-acceptance-criteria.md` is met by bench work.
