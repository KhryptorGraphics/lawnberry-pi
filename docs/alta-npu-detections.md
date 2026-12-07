# Alta NPU detections on the Pi (advisory)

The Pi 5's half of the Alta's object detector (plan WP4, item 4): the camera frame the Alta
analyses, the receiver for the detections it sends back, and where the operator sees them. The
Alta's half is `alta_npu/` (the detector process and its LBDT v1 sender, PR #36). It runs
`ssdlite_mobiledet_coco_qat_postprocess.tflite` through Mesa's Teflon delegate on the NPU, 27-32 ms
per inference as measured on the Alta on 2026-12-07. A `class_id` is a line number of that
model's `coco_labels.txt` (one label per line, 90 lines, unused ids read `n/a`); the Pi reports
the id only and holds no label table.

**Advisory only: nothing in `backend/src/safety/obstacle_stop.py`, `backend/src/services/tractor_gates.py`
or the navigation code reads these detections.** They are shown to the operator and nothing else;
they are not a stop source and they gate nothing. Making a detector a stop source is an owner
decision that has not been taken.

```
Pi 5 camera service --IPC--> backend GET /api/v2/camera/npu-frame --HTTP over eth0--> Alta NPU detector
                                                                                         |
backend PeerDetectorService <--UDP 10.73.56.2 -> 10.73.56.1:47802, LBDT v1, HMAC---------+
        |
        +--> GET /api/v2/ai/detectors (entry "alta_npu")
        +--> WebSocket topic telemetry.detections (5 Hz)
```

## The frame: `GET /api/v2/camera/npu-frame?size=320`

| | |
|---|---|
| Body | The camera service's latest frame (IPC `get_frame`), stretched to `size` x `size` and re-encoded as JPEG at quality 70. Stretched, not letterboxed: a box given as fractions of the square is the same fractions of the full camera frame. |
| `size` | Clamped to 64..1280; default 320 (the Alta model's input). |
| `X-Frame-Mono-Ms` | This host's `time.monotonic()` in whole milliseconds when the frame was fetched from the camera service. The Alta echoes it in its datagram, so the Pi ages the detections on its own clock: no clock synchronisation between the boards is needed. |
| `Cache-Control` | `no-store` |
| 403 | Any client but the configured controller peer and this host. The peer is `LAWNBERRY_DETECT_PEER` (default `10.73.56.2`) or the controller link's peer address (`config/controllers.yaml`, `LAWNBERRY_CONTROLLER_PEER_ADDRESS`). A loopback request that a local forwarder (the UI server, nginx) relays for another machine, named in `X-Forwarded-For`, is refused too. |
| 503 | Plain text reason: the camera service is not running, has no frame yet, or sent a frame that cannot be decoded. |
| Rate limit | Its own allowance in the global limiter (12/s, burst 36), so the Alta's 5 Hz is never refused. |
| Cost | Measured on the Pi 5 on 2026-12-07 with the same Pillow calls on 20 frames from its running camera service (1920 x 1080 JPEG): 15 ms per frame to 320 x 320 (median; slowest 61 ms), about 2 KB out. At 5 Hz that is under a tenth of one core. The route itself was not deployed for this measurement. |

## The datagram: LBDT version 1

UDP from the Alta (`10.73.56.2`) to `10.73.56.1:47802`, one per analysed frame, network byte order.

| Bytes | Type | Field | Meaning |
|---|---|---|---|
| 0-3 | `4s` | magic | `LBDT` |
| 4 | `B` | version | 1 |
| 5 | `B` | flags | bit 0 set: inferred on the NPU; clear: on the CPU. Other bits are not read. |
| 6-7 | `H` | count | detections that follow, 0-16 |
| 8-11 | `I` | boot_id | random per detector process start, never 0 |
| 12-15 | `I` | seq | send count mod 2^32; the first datagram is 1 |
| 16-23 | `Q` | frame_mono_ms | the `X-Frame-Mono-Ms` of the frame the detections came from |
| 24-25 | `H` | infer_ms | inference time |
| 26-27 | `H` | reserved | sent as 0, not read |
| then 10 per detection | `B` `B` `4H` | class_id, score, ymin, xmin, ymax, xmax | score in percent (0-100); box corners as 0-65535 of the frame side |
| last 32 | `32s` | mac | HMAC-SHA256 of every byte before it, key `bytes.fromhex(LAWNBERRY_CONTROLLER_LINK_KEY)` |

Length is exactly `28 + 10 * count + 32` bytes: 60 for an empty set, 220 for sixteen detections.

A datagram is accepted only when all of these hold, the rules of the controller heartbeat and the
IMU stream:

- it comes from the configured peer address (`LAWNBERRY_DETECT_PEER`);
- its length is exactly the one its count gives, and the count is at most 16;
- magic `LBDT` and version 1;
- the MAC matches (`hmac.compare_digest`);
- the boot id is not 0, every score is at most 100 and every box has its corners in order;
- the frame time is not ahead of this host's clock (an echo from before a Pi reboot is refused);
- a new boot id starts a session and retires the old one: the old process's late datagrams stay
  refused whatever their sequence;
- within a session the sequence is newer than the last accepted one by RFC 1982 serial
  arithmetic (`controller_peer.sequence_newer`), so a repeat, a replay or a reordered datagram is
  refused and the counter may wrap from 2^32 - 1 to 0.

Everything else is counted in `rejected`, its reason kept in `last_rejection`; nothing a datagram
contains can stop the receiver.

## Freshness

The age of the latest accepted set is `now - frame_mono_ms` on the Pi's monotonic clock: the
frame's fetch, the Alta's inference, the datagram's flight and the time since it arrived. A set
older than 2.0 s is reported `online: false` with no detections.

## Configuration

Set in `/apps/lawnberry-pi/.env` on the Pi (the backend reads it at start-up):

| Variable | Default | |
|---|---|---|
| `LAWNBERRY_DETECT_LISTEN` | `10.73.56.1` | the Pi's address on the controller cable |
| `LAWNBERRY_DETECT_PORT` | `47802` | |
| `LAWNBERRY_DETECT_PEER` | `10.73.56.2` | the Alta's address on the cable |
| `LAWNBERRY_CONTROLLER_LINK_KEY` | none | `<64 hex characters>`, the same key as the IMU stream's |

The receiver opens no socket, and says why in its `detail`, under `SIM_MODE` and while the key
(it must decode to 32 bytes), an address or the port is missing or malformed. When the cable is
out at boot, the Pi's address does not exist yet: the bind is retried in the background (1 s,
doubling to 10 s) and the `detail` says so until it succeeds.

## Where the operator sees it

`GET /api/v2/ai/detectors` lists every detector, each saying when it is offline and why:

```json
{
  "detectors": [
    {
      "id": "hailo",
      "online": false,
      "state": "unloaded",
      "model": null,
      "hardware_available": false,
      "error": null,
      "frame": null,
      "detections": [],
      "detections_error": "No analysed frame yet"
    },
    {
      "id": "alta_npu",
      "online": true,
      "delegate": "npu",
      "age_ms": 143,
      "detections": [{"class_id": 0, "score": 75, "box": [0.0, 0.25, 0.50001, 1.0]}],
      "accepted": 1204,
      "rejected": 0,
      "boot_id": 168496141,
      "infer_ms": 42,
      "last_rejection": null,
      "detail": "1 detection on the NPU, frame 143 ms old."
    }
  ]
}
```

The `hailo` entry is the camera service's detector on the Pi's Hailo and the boxes it found in the
newest frame it analysed (`services/hailo_detections.py`): `frame` carries that frame's id, time,
age and size, `detections` its boxes in that frame's pixels as `class`, `confidence`, `bbox`, and
`detections_error` says why there are none yet. In the `alta_npu` entry, `delegate` is `npu` or
`cpu` (flag bit 0 of the latest set), `score` is in percent and `box` is
`[ymin, xmin, ymax, xmax]` as fractions of the frame. The `telemetry.detections` WebSocket topic
carries the same `alta_npu` entry at 5 Hz.

## Checking it on the Pi

```bash
curl -s http://127.0.0.1:8081/api/v2/ai/detectors | python3 -m json.tool
curl -s -D - -o /tmp/npu-frame.jpg 'http://127.0.0.1:8081/api/v2/camera/npu-frame?size=320'
sudo tcpdump -ni eth0 -c 10 udp port 47802
```

A climbing `rejected` count with `last_rejection` "MAC does not match" means the two boards hold
different keys; "from ..., not the peer ..." means a wrong address on one side.

Code: `backend/src/services/peer_detector_service.py` (receiver), `backend/src/api/routers/camera.py`
(frame), `backend/src/api/routers/ai_control.py` (`/detectors`), `backend/src/services/websocket_topics.py`
(topic). Tests: `tests/unit/test_peer_detector_service.py`, `tests/unit/test_alta_npu_routes.py`.
