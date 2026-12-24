# The IMU stream: Alta Sense HAT → Pi

**What it is.** The Sense HAT's LSM9DS1 sits on the Libre Alta's header. `lawnberry-imu` on
the Alta samples it, seals each frame (`LBIM`, HMAC-SHA256 with the link key) and sends it to
the Pi at 50 Hz over the direct link (builds before `v3.1.0` sent about 65 a second). The Pi's
`remote-udp` IMU transport reads it; nothing on the Pi touches the chip. `docs/imu-on-the-alta.md`
is the design.

**Check the Alta side.**

```bash
systemctl is-active lawnberry-imu
sudo curl -s --unix-socket /run/lawnberry-imu/api.sock http://localhost/status
#  state running, sensors all true, stream.sent rising, stream.error empty,
#  stream.peer 10.73.56.1:47801
#  (stream.dropped counts the turns with no fresh sample to send: a few, now and then, are normal)
```

**Check the wire** (on the Pi, read-only):

```bash
sudo tcpdump -ni eth0 -c 5 'udp port 47801'
# 10.73.56.2.xxxxx > 10.73.56.1.47801: UDP, length 80
```

**Check the Pi side.**

```bash
curl -s http://127.0.0.1:8081/api/v2/sensors/imu/status
# source "real"; in last_reading: age_s a few hundredths, heading_reference "alta_<boot>_<n>"
# stream.accepted rising, stream.rejected still
```

**Common failures, in the order they happen.**

| Symptom | Cause | Fix |
|---|---|---|
| `source: unavailable`, `detail` ends `(no datagram from the Alta IMU node)` | the Alta's unit is stopped, the link is down, or every frame is refused (last row: the message is the same) | start `lawnberry-imu`; check `docs/runbooks/direct-link.md`; then the last row |
| the Alta's unit restart-loops with `Permission denied: /etc/lawnberry/imu.json` | `/etc/lawnberry` lost its execute bit for others | `sudo chmod 0755 /etc/lawnberry` (the files inside keep their own modes) |
| `remote-udp needs the link key in LAWNBERRY_CONTROLLER_LINK_KEY` | the env line is missing | copy it from the other board over `ssh`; never type it into a shell |
| `stream.rejected` rising, `stream.accepted` staying 0 (ask a few times: the driver reopens every few seconds, the counts start again and `stream` is empty in between) | a key mismatch, or frames from another host | compare the key's **length** (64 hex) on both; the peer address must be the Alta |

**Undo the whole thing** (put the Sense HAT back on the Pi): set `imu.transport: lsm9ds1-i2c`
in `config/hardware.yaml`, restart `lawnberry-backend` (then re-arm both sides,
[`deploy.md`](deploy.md) step 6) and `sudo systemctl disable --now lawnberry-imu` on the Alta.
The Pi's driver reads its own bus again. A deploy overwrites `config/hardware.yaml`.
