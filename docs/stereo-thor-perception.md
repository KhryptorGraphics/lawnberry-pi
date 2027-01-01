# Stereo depth and the Thor's third perception layer

The mower has three perception tiers (`docs/three-tier-perception-hardware-plan.md`): the Pi 5's
Hailo on the stereo camera's left eye, the Alta's NPU on the Pi Camera v2, and the Thor. The
first two produce boxes with no metric depth. This page documents the third: stereo depth on the
Thor, its path to the mower, and the one thing it is allowed to do. At the second property the
same service runs on the V100 server: "the Thor" below, and the `thor` in the names, means the
property's GPU machine. Its addresses there are those of the site file (`/etc/lawnberry/site.env`).

**Not running yet (2026-12-27).** The relay runs on the Alta since today. The Thor service is not
installed, there is no calibration and the front edge is not measured, so the guard gives no verdict.

## The path

```
ELP stereo pair (2560x960, ~60 mm baseline)
  └─ lawnberry-camera.service            captures the pair
     └─ GET http://10.73.56.1:8081/api/v2/camera/stereo/stream.mjpeg?eye=both&fps=5&quality=45
        │                                the backend composes one 1280x480 JPEG (left | right)
        └─ stereo_relay on the Alta     pulls over the cable, serves over Wi-Fi, copies bytes
           └─ GET http://192.168.1.63:8090/stereo.mjpeg                     (Thor, .64)
              └─ thor/stereo_sense      rectify -> SGBM -> depth (mower out) -> grid + obstacles
                 └─ POST http://192.168.1.63:8090/detections                (plain JSON)
                    └─ stereo_relay     signs the exact bytes with the link key
                       └─ POST http://10.73.56.1:8081/api/v2/ai/thor/stereo  (cable, from .2)
                          └─ ThorStereoService  verify -> age -> store
                             ├─ GET /api/v2/ai/detectors  ("thor_stereo")
                             ├─ telemetry.detections      (5 Hz, with the Alta NPU's entry)
                             ├─ Hailo uplink              (a box's range from the grid)
                             └─ VisionObstacleGuard       (speed cap / hold, autonomy only)
```

Every frame carries the Pi's own stamps: `X-Frame-Id` (the camera service's pair id) and
`X-Frame-Mono-Ms` (the Pi's monotonic clock when the pair was captured). The Thor echoes both
back, so the Pi ages a result on its own clock and no clock sync is needed anywhere. The Thor
drops a part that does not carry the capture stamp.

## Addresses and ports

| Host | Address | What it runs |
|---|---|---|
| Pi 5 | `10.73.56.1` (cable) | the camera stream and the result endpoint (`:8081`) |
| Alta | `10.73.56.2` (cable), `192.168.1.63` (Wi-Fi) | `stereo-relay` (`:8090`) |
| Thor | `192.168.1.64` (Wi-Fi) | `thor-stereo-sense`, not installed yet |

Between the Pi and the Alta everything crosses the direct cable (owner ruling R20,
`systemd/controller-link/`): the two addresses are fixed, so no file depends on a radio lease
and no route is needed. The Alta passes the video on to the Thor, and takes its results, over
Wi-Fi.

- The Pi's backend listens on all addresses, so `:8081` answers on the cable. The result path
  has its own rate limit (12/s).
- The relay listens on `:8090` on all of the Alta's addresses. It takes a result from the
  Thor's address only, and speaks to the Pi from `10.73.56.2` only.
- With the cable down the relay answers 502 and the Thor retries; nothing falls back to the
  radio.

## The detector on the GPU machine

The depth and the obstacles are computed on the processors. The semantic detector, a yard model's
ONNX export, runs on the machine's card when `semantic.device` (`auto` by default) lets it and
`gpu_mib` (1500 MiB) of it are free, else on the processors, with 4 threads on the Thor and 12 on
the V100 server. `cpu` never touches the card; `gpu` uses only it and is `down` without it.

Both cards are shared; on the V100 server with language models that come and go and can fill it.
The detector never pushes anybody out:

- it starts on the card only with room, takes at most `gpu_mib` of it, and looks again at most
  once a minute when it had none;
- any error of the card (out of memory above all) sends the same picture to the processors;
- without a picture for `idle_release_s` (10 s) it gives the card back;
- the card's session runs in a process of its own, so that loading it does not stop the depth and
  giving it back frees everything it held.

On the V100, whose card has memory of its own and whose models size themselves by what is free,
it also asks after every picture how much is free, and leaves for the processors as soon as
somebody else takes more than 200 MiB. It takes the card only when two looks a minute apart found
at least `gpu_mib` free and the same amount within 200 MiB, so never while a model is loading:
after a start, or after a pause in the pictures, it moves to the card after a minute. The Thor's
card shares the system's memory; there the first picture takes it.

While it is on the processors although it should be on the card, the result's `detector.reason`
says why. `thor/stereo_sense/README.md` has the settings.

Measured on 2026-12-26: `yolo26s` at 640 px over 60 photos, 28 ms a picture on the Thor's card and
189 ms on 4 processor threads of the loaded Thor. `yolo26m` at 640 px: 26 ms and 620 MiB on the
Thor's card (ONNX Runtime 1.32.0, beside a running training), 600 ms on its processors (4
threads), and on the V100 server's processors 702 ms on 4 threads, 315 on 12, 295 on 24 and 274 on
48.

On the V100's card `yolo26s` took 97 ms a picture (the slowest 119) and 500 MiB beside a language
model that kept the card fully busy, against 190 ms on 12 of that server's processor threads, with
the same boxes on all 60 photos. While a model was being loaded it took 38 ms, and it left the card
at the next picture that found less room: the model got all of it.

## Bandwidth

The stereo stream is budgeted at **1.5 Mbit/s**: 5 Hz at quality 45 is roughly 1.2 Mbit/s. The
cable does not feel it; the budget keeps the Alta's Wi-Fi to the Thor from filling up. The
relay averages over a rolling 10 s and, over budget, reopens the upstream once at quality 35
and keeps streaming. A `/health` reading above 1.5 means the fallback did not take; check the
relay's log.

## Security

The Thor never holds the link key. The Alta signs each result with
`LAWNBERRY_CONTROLLER_LINK_KEY` (`/etc/lawnberry/link.env`), HMAC-SHA256 over the exact body, and
sends it from `10.73.56.2`. The Pi accepts a result only from that address (`result.peer`), only
with a matching tag, only within 2 s of the stamp, and only with a sequence that follows the last
one of the same Thor session (a new boot id starts a session; a superseded boot id cannot come
back).

`guard.enabled: false` in `config/stereo.yaml` removes the vision verdict without touching the
ToF guard.

## What the layer may do

The vision guard turns the nearest obstacle into a speed cap with the same stopping-distance
model the ToF guard uses, and a hold below the hold distance. The distance that counts is past
the mower's **front edge**: the camera stands behind and above it. It applies to autonomous
sources only (`guard.apply_to_manual: false`), and it **fails open**: no result, a stale result,
or no usable depth means no verdict, and the ToF guard alone decides. It also gives no verdict,
and says why in `guard.reasons`, while:

- the front edge is not measured (`mount.front_edge_m` empty), or
- the mount numbers in the Thor's result are not the Pi's, or the result names none.

It is not the safety chain. The ToF obstacle guard, the interlock, the watchdog and the E-stop
are independent of it and remain authoritative; the composite limiter takes the stricter of the
two verdicts, so a vision "clear" can never raise a cap.

## Calibration and mount geometry

Depth needs a calibration and a measured mount; both are inputs, not code.

1. `scripts/stereo_calibrate.py` reads the `both` stream with a 9x6/25 mm chessboard and writes
   `config/stereo_calibration.yaml` (RMS <= 0.5 px, baseline 0.05-0.08 m and the focal length certain
   to 1 %, or it refuses; a board that has not moved is not counted). Tilt the board about 30 degrees,
   both ways: with less than 15 degrees most sweeps are refused. It beeps and counts at every pair it
   takes, 15 are needed, and says every few seconds why the board does not count. Ctrl-C ends it. It
   runs on the GPU machine, in the
   stereo service's environment: on a new machine `scripts/install_thor_stereo.sh` without a
   calibration builds that environment and stops with the command to run.
2. `scripts/stereo_geometry.py` writes the measured height, pitch, yaw, offsets and front edge
   into every file that holds them on the host it runs on: `config/stereo.yaml`, the
   `detections` block of `config/thor_link.yaml`, and the installed Thor service's settings.
   Run it on the Thor and on the Pi with the same numbers; it lists what is left and exits 1
   until nothing is. `--show` prints what each side will use, and with `--pi-url` what the
   running Pi and Thor use now; it exits 1 when they differ.

```bash
python3 scripts/stereo_geometry.py --height-m 1.50 --pitch-down-deg 25 --yaw-deg 0 \
    --forward-offset-m -0.40 --right-offset-m 0.0 --front-edge-m 2.10
python3 scripts/stereo_geometry.py --show --pi-url http://192.168.1.60:8081
```

(The numbers above show the form; measure your own.) **Every mount value is UNVALIDATED until
measured.** A wrong height moves every obstacle; a wrong pitch tilts the ground plane into the
corridor and invents them. Until the calibration and the measurements exist the `detections`
block stays commented out, the front edge stays empty and the guard gives no verdict.

The approach tests keep their own camera-to-front distance
(`docs/runbooks/detector-approach-tests.md`); it is the same front edge.

## Limits

Against the stopping distances in `config/limits.yaml` (all UNVALIDATED), past the front edge:

| Result age | Hold at or below | Full speed (0.8 m/s) only beyond |
|---|---|---|
| 0.1 s | 0.70 m | 1.96 m |
| 0.5 s (oldest used) | 0.74 m | 2.28 m |

- **The seat hides ground.** The camera looks over the seat back, and what lies below that
  sightline ahead of the mower is not seen at all, low things most. How far that reaches depends
  on the mount alone: with the lens 1.6 m up and a seat top 1.15 m high 0.9 m ahead of it, the
  ground stays hidden to about 1.1 m past a 2.1 m front edge, further than the hold distance; at
  1.7 m, to about 0.7 m. The ToF sensors (not fitted yet) are the layer for what is low and close.
- **Range is coarse far out** (6 cm between the lenses, 640 px an eye). In rendered pairs a
  person read 0.05-0.2 m short up to 2.5 m past the front edge and up to 0.6 m off beyond 3 m.
  The model's `sensor_uncertainty_m` (0.10 m) was set for the ToF sensors; measure the stereo
  range on the mower.
- **Reach**: obstacles up to `obstacles.max_range_m` (8 m) from the antenna.

## Install and verify

```bash
# GPU machine, Thor or V100 server (calibration first; --tag or --model: a yard model's ONNX
# export, thor/stereo_sense/README.md. The yard model (`docs/models/yard-detector.md`) runs on the
# Pi's Hailo-8L as an advisory detector; without its ONNX the depth
# layer runs and the boxes stay off). It finds its track and runs the detector once.
./scripts/install_thor_stereo.sh --calibration config/stereo_calibration.yaml --tag <run tag>

# Alta (with the cable up; it has no checkout: copy stereo_relay/, scripts/ and systemd/ over)
./scripts/install_stereo_relay_alta.sh

# Pi: copy the backend files, restart, and check
sudo systemctl restart lawnberry-backend
curl -sS http://192.168.1.60:8081/api/v2/ai/detectors | jq '.detectors[]|select(.id=="thor_stereo")'
```

`guard.mount` and `guard.thor_mount` must be the same numbers, with no reason about them. With
nothing ahead, `obstacles` is empty (an obstacle then is the mower itself: check the front
edge). Put a box 2 m past the front edge: the guard's reason should name it within 1.7-2.3 m,
with `guard.hold: false`; at 0.5 m, `guard.hold: true`. Then stand something 0.3 m high in the
middle, just past the front edge: a guard that stays quiet means the seat hides it. Remove it
or stop the Thor: within 2 s `online: false` and `guard.hold: false` (fail-open), while the ToF
guard keeps working.

## Failure modes

| Symptom | Where to look |
|---|---|
| `online: false`, `error` mentions the link key | `LAWNBERRY_CONTROLLER_LINK_KEY` missing on the Pi, or the relay's `link.env` |
| `last_rejection` says "results come from" | the relay speaks from another address than `result.peer` (`10.73.56.2`) |
| `last_rejection` says "does not follow" | two Thors, or a relay replaying an old body |
| `last_rejection` says "ms old" | the stream is slower than 2 s/frame; check the relay's `/health` |
| `guard.reasons` says the front edge is not measured | `scripts/stereo_geometry.py --front-edge-m` on the Pi, restart the backend |
| `guard.reasons` says the mount numbers differ or are not named | run `scripts/stereo_geometry.py` on the host named and restart its service; an old Thor service: reinstall it |
| `depth_valid: false` | the pair is out of calibration, the scene has no texture, or the baseline is wrong |
| `detector.state` not `live` | `detector.reason`: `off`, the model is disabled, missing or refused (`--check-model` on the Thor); `down`, it fails, has seen nothing yet, or (`semantic.device: gpu`) has no card; `stale`, it is slower than `semantic.max_age_s`. Its boxes are only shown; the obstacles and the guard do not depend on it |
| `detector.reason` says `on the processor` | the card is full (`nvidia-smi` names who holds it), or the card failed: `journalctl -u thor-stereo-sense` has the error; it looks again every minute |
| `guard.hold` never true | `guard.enabled`, `guard.reasons`, `depth_valid`, or the obstacle's score below `guard.min_score` |
| relay `/health` `error` "Cannot assign requested address" | the Alta does not hold `10.73.56.2`: the cable or its netplan file |
| relay `/health` `error` "upstream: ..." or 502 on the stream | the cable is down, or the Pi's camera service is (`lawnberry-camera`) |
