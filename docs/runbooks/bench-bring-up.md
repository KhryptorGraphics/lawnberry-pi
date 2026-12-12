# Bench bring-up: the three boards

The bench is the Pi 5 (rover), the Libre Alta (backup controller and IMU host) and the RTK
base / HaLow AP. This page is the order that works, and what each step proves.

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
systemctl is-active lawnberry-backend lawnberry-frontend wifi-halow-admin
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8081/health   # 200
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:1337/        # 200 (the panel)
```

Ports that belong to what: `1337` wifi-halow-admin (the panel the operator sees), `1377`
wificommand, `3000` the Vue frontend, `8081` the backend, `8088` gps-admin.

## 4. The IMU

`docs/runbooks/imu-stream.md`. On a healthy bench it ends with `source: real` and an age under
20 ms.

## 5. What the bench cannot tell you

The NPU cannot run (no `rknpu` in this vendor kernel: `docs/npu-detector.md`), the HaLow link
is a short-range AP association here and not the field link, and no acceptance criterion in
`docs/tractor-acceptance-criteria.md` is met by bench work.
