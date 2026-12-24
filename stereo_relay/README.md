# Stereo relay (Alta)

The Alta sits between the Pi 5 and the Thor: it has the direct cable to the Pi (owner ruling
R20) and the controller link key, so it relays the Pi's stereo video out over Wi-Fi and signs the
Thor's results back over the cable. **The Thor never holds the link key.**

```
Pi 5 (cable 10.73.56.1)       Alta (cable .2 / Wi-Fi 192.168.1.63)      Thor (192.168.1.64)
  /api/v2/camera/stereo   -->   GET /stereo.mjpeg  --(copied bytes)-->  pulls 5 Hz, computes depth
  /api/v2/ai/thor/stereo  <--   POST /detections  <--(plain JSON)-----  posts obstacles/detections
        (HMAC-verified)           (HMAC-signed)
```

## Routes

| Path | What it does |
|---|---|
| `GET /stereo.mjpeg` | The Pi's stream, copied byte for byte. One upstream connection per downstream client. The Pi's part headers (`X-Frame-Id`, `X-Frame-Mono-Ms`) pass through untouched. |
| `GET /stream.mjpeg` | The Pi Camera's stream, copied the same way. It is outside the stereo budget and not in `/health`. This was `lawnberry-video-relay`, a relay of its own on the same port, installed by hand on 2026-12-11; the installer switches that one off. |
| `GET /health` | The stereo stream: `{ok, upstream_connected, bitrate_mbps, last_result_at, error}`. |
| `POST /detections` | The Thor's result. 403 from any address but `thor_address`, 413 over 64 KiB, 502 when the Pi refuses it, 200 when the Pi answered 202. |

The video budget is 1.5 Mbit/s (rolling 10 s average), for the Alta's Wi-Fi to the Thor. Over
budget, the relay reopens the upstream once at `fallback_quality` (35) and keeps streaming on the
same response.

## Configuration

`/etc/lawnberry/stereo-relay.json` (installed by `scripts/install_stereo_relay_alta.sh`):

```json
{
  "upstream_url": "http://10.73.56.1:8081/api/v2/camera/stereo/stream.mjpeg?eye=both&fps=5&quality=45",
  "camera_url": "http://10.73.56.1:8081/api/v2/camera/stream.mjpeg",
  "fallback_quality": 35,
  "listen_host": "0.0.0.0",
  "listen_port": 8090,
  "pi_result_url": "http://10.73.56.1:8081/api/v2/ai/thor/stereo",
  "source_address": "10.73.56.2",
  "thor_address": "192.168.1.64",
  "key_file": "/etc/lawnberry/link.env",
  "max_bitrate_mbps": 1.5,
  "upstream_timeout_s": 10,
  "result_timeout_s": 3
}
```

`source_address` is the Alta's end of the cable: both the video pull and the signed result leave
from it, and it is the only address the Pi takes a result from (`config/stereo.yaml`
`result.peer`). With the cable down the relay answers 502; nothing falls back to the radio.

## Run

```bash
sudo python3 -m stereo_relay --config /etc/lawnberry/stereo-relay.json
systemctl status stereo-relay
journalctl -u stereo-relay -f
curl -sS http://127.0.0.1:8090/health
curl -N http://127.0.0.1:8090/stereo.mjpeg | head -c 2000 | strings
```

The relay exits with status 2 and a clear log line when the config cannot be read, the key is
missing or malformed, or the port cannot be bound. It does not run without the key: an unsigned
result would only be refused by the Pi, and passing bytes through unsigned is what the key
exists to prevent.

Standard library only (Python 3.10): no venv on the Alta.
