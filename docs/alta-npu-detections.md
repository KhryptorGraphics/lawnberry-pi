# Alta NPU detections on the Pi (advisory)

The Pi 5's half of the Alta's object detector (plan WP4, item 4): the camera frame the Alta
analyses, the receiver for the detections it sends back, and where the operator sees them. The
Alta's half is `alta_npu/` (the detector process and its LBDT v1 sender, PR #36). It runs
`ssdlite_mobiledet_coco_qat_postprocess.tflite` through Mesa's Teflon delegate on the NPU, 27-32 ms
per inference as measured on the Alta on 2026-12-07. A `class_id` is an index into the model's
list of names; the datagram says which list that is, and only from that list does the Pi name
the box ([Names](#names)).

**The yard detector is not on the Alta.** The 61-class yard model (`docs/models/yard-detector.md`) runs on
the Pi's Hailo-8L, not here. A small candidate of its own for this NPU (`lb_alta_md_v1`,
`docs/models/alta-candidate.md`: person and child as one class, and pet; it does not detect hoses or the other
yard classes) passed its export check (98 and 99 of 100 photos against the trained model) and waits for its
board test after the Alta's quiet week (2 January 2027, 13:07 CST); the stock SSDLite MobileDet runs here until
then. It is a quantised graph (93 of 99 operations on the NPU) and decodes through the same `one2one` head
path (`yard_perception/yolo26.py`). Separately, the 61-class yard model, made of a network without quantised
convolutions, would run on the processor: `alta_npu/detector.py` recognises it by its six `one2one` head tensors.
In the training environment of a GPU machine (`docs/gpu-machines.md`), `python -m workshop.export_detector
tflite --tag <run tag>` writes `best_640.tflite` and `yard_classes.txt` beside the run's weights: copy both to
`/opt/lawnberry-npu/models/` and name them as `model` and `labels` in `/etc/lawnberry/npu.json`. Until then
that file, the shipped `systemd/alta-npu/npu.json` and the code's defaults name the COCO model, which
`build-rootfs.sh` installs. A configured file that is not there is reported as `detector_problem` in the status
file, and no detections reach the Pi (`docs/npu-detector.md`).

**It will be slow there.** The NPU computes quantised convolutions, and this model has none, so the Alta's
processor does the work. From the COCO model's times on the Alta and on the Thor, yolo26m, the size in
training, needs about 5 s a picture and yolo26s 1.7 s (1.2 s and 0.4 s with `--imgsz 320`, which sees small things
worse); the Pi takes a set older than 2 s for offline. On the Thor, with the Alta's package versions, the
exported yolo26s gave the boxes of its ONNX in 60 of 60 photos. Nobody has run it on the Alta yet. For the
NPU itself the yard's classes would need a small network of their own, as the cut line has.

The same Alta process also segments each frame into cut grass, uncut grass and not grass and
sends that grid on its own port, 47803 (LBCL v1): `docs/alta-cutline.md`.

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
| `X-Frame-Mono-Ms` | This host's `time.monotonic()` in whole milliseconds when the frame was captured. The Alta echoes it in its datagram, so the Pi ages the detections on its own clock, from the capture: no clock synchronisation between the boards is needed. |
| `X-Frame-Age-S` | The frame's age in seconds as it was sent. |
| `Cache-Control` | `no-store` |
| 403 | Any client but the configured controller peer and this host. The peer is `LAWNBERRY_DETECT_PEER` (default `10.73.56.2`) or the controller link's peer address (`config/controllers.yaml`, `LAWNBERRY_CONTROLLER_PEER_ADDRESS`). A loopback request that a local forwarder (the UI server, nginx) relays for another machine, named in `X-Forwarded-For`, is refused too. |
| 503 | Plain text reason: the camera service is not running, has no frame yet, its newest frame is older than 0.5 s or of unknown age (the text says how old), or it sent a frame that cannot be decoded. |
| Rate limit | Its own allowance in the global limiter (12/s, burst 36), so the Alta's 5 Hz is never refused. |
| Cost | Measured on the Pi 5 on 2026-12-07 with the same Pillow calls on 20 frames from its running camera service (1920 x 1080 JPEG): 15 ms per frame to 320 x 320 (median; slowest 61 ms), about 2 KB out. At 5 Hz that is under a tenth of one core. The route itself was not deployed for this measurement. |

## The datagram: LBDT version 1

UDP from the Alta (`10.73.56.2`) to `10.73.56.1:47802`, one per analysed frame, network byte order.

| Bytes | Type | Field | Meaning |
|---|---|---|---|
| 0-3 | `4s` | magic | `LBDT` |
| 4 | `B` | version | 1 |
| 5 | `B` | flags | bit 0 set: inferred on the NPU; clear: on the CPU. Bits 1-3: the name list the class ids index (see [Names](#names)). Other bits are not read. |
| 6-7 | `H` | count | detections that follow, 0-16 |
| 8-11 | `I` | boot_id | random per detector process start, never 0 |
| 12-15 | `I` | seq | send count mod 2^32; the first datagram is 1 |
| 16-23 | `Q` | frame_mono_ms | the `X-Frame-Mono-Ms` of the frame the detections came from |
| 24-25 | `H` | infer_ms | inference time |
| 26-27 | `H` | model_id | the first two bytes of the model file's SHA-256, big-endian; not read with list 0 |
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

## Names

| List (flags bits 1-3) | The Pi names `class_id` from |
|---|---|
| 0 | nothing: the detector does not say which list or model it uses ("unknown model") |
| 1 | the yard list, `yard_perception/classes.py` `NAMES` (a copy of `workshop/classes.py`, 61 names) |
| 2 | the COCO model's `coco_labels.txt`, `yard_perception/classes.py` `COCO_NAMES` |
| 7, or a code this Pi does not know | nothing |

An id without a name keeps its bare number: a name from another model's list would be wrong (the
yard's id 2 is `wildlife`, COCO's is `car`). The Alta takes the names the model file carries
(Ultralytics exports do), else the `labels` file, and only when they can be that model's: a
YOLO26 head needs exactly as many names as it has classes, and the SSD model is refused the yard
list. Otherwise it sends list 7 and its status file says why (`names_problem`).

The two ends are updated apart, so every mix works:

- **A detector from before these fields** sends 0 in both: the Pi shows its boxes as
  "unknown model" with class ids.
- **A Pi from before them** checks the same length, version and MAC, reads flags bit 0 and not
  the last header field, so it accepts the new datagram and shows the boxes by id. The Pi 5
  panel from before them names ids from a table of its own, whatever model made them: install
  the panel together with the backend.

## Freshness

The age of the latest accepted set is `now - frame_mono_ms` on the Pi's monotonic clock: it
counts from the frame's capture, through the Alta's fetch and inference and the datagram's
flight, to the time since it arrived. A set older than 2.0 s is reported `online: false` with
no detections.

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
      "detector": {"state": "down", "age_s": null},
      "frame": null,
      "detections": [],
      "detections_error": "No analysed frame yet"
    },
    {
      "id": "alta_npu",
      "online": true,
      "delegate": "npu",
      "age_ms": 143,
      "model_id": "32c4",
      "class_list": "coco",
      "detections": [{"class_id": 0, "class": "person", "score": 75, "box": [0.0, 0.25, 0.50001, 1.0]}],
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

A third entry, `thor_stereo`, is the Thor's stereo layer (`docs/stereo-thor-perception.md`), left
out above. The `hailo` entry is the camera service's detector on the Pi's Hailo and the boxes it
found in the newest frame it analysed (`services/hailo_detections.py`): `frame` carries that
frame's id, time, age, size and source, `detections` its boxes in that frame's pixels as `class`,
`confidence`, `bbox`, `detector` whether it is `live`, `stale`, `down` or `off`, and
`detections_error` says why there are none yet. In the `alta_npu` entry, `delegate` is `npu` or
`cpu` (flag bit 0 of the latest set), `model_id` and `class_list` (`yard`, `coco` or null) are
the datagram's ([Names](#names); both null for a detector that does not say), `class` is the
box's name or null, `score` is in percent and `box` is `[ymin, xmin, ymax, xmax]` as fractions
of the frame. The `telemetry.detections` WebSocket topic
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
