# Stereo depth view

The bottom camera card on the Tractor page (`StereoCameraCard`) opens on **Depth**: a colour map of
how far apart the two eyes of the USB stereo camera see each spot. Left, Right and Both are the raw
eyes, one click away.

**What it is not.** It is a *view of relative depth*, not a range finder. There is no calibration in
this repository (no intrinsics, no distortion model, no measured baseline), so the eyes are matched
exactly as the camera delivers them, **unrectified**, and the result is in pixels of disparity,
never metres. Do not read a distance off it.

## Reading the picture

| Colour | Meaning |
|---|---|
| red, orange | the two eyes see the spot far apart: it is **close** |
| yellow, green | in between |
| blue | the eyes see it nearly in the same place: it is **far** |
| black | **no match**: dark, blank (a plain wall or ceiling), clipped, or nearer than the search range |

The colour scale is fixed (0 to 48 px of disparity at the working width), so one colour means the
same disparity in every frame and the picture does not flicker as the scene changes. Black is never
blue: a spot the matcher cannot judge is reported as unknown, not as "far". The card shows what share
of the picture matched (`Depth matched`) and a key under the picture.

A textureless scene (a blank ceiling, a dark room) is mostly black. That is the camera telling the
truth: depth from two pictures needs texture. Point it at the lawn.

## How it is computed

Everything runs inside `camera-stream.service`, the camera's single owner. The backend and the
browser never open the device.

1. The service already holds the newest stereo pair (`left`, `right`: 1280x960 BGR each).
2. **On request only**, `get_stereo_depth` (IPC) matches that pair in `services/stereo_depth.py`:
   - both eyes are shrunk to **480 px wide** (480x360) with `INTER_AREA` and turned to grey. The
     shrink is what keeps the CPU bounded; it also averages the camera's sensor grain away before
     matching;
   - OpenCV `StereoSGBM` (`MODE_SGBM_3WAY`), left eye as the reference, **48 disparities**, 5x5
     window, uniqueness ratio 10, speckle filter (60 px, range 2), left-right check 1 px;
   - spots with almost no horizontal texture (mean Sobel response under 6 over one window) are
     blanked: the matcher would otherwise report a flat patch as zero disparity, "far";
   - the disparity is painted through a fixed far-to-near ramp (blue to red), unmatched spots black,
     and JPEG-encoded (quality 70 by default).
3. The map is cached with the pair it was made from. A request for the same pair, or any request
   within 0.2 s of the last map, is answered with the map already made, so any number of viewers
   cost one computation.

### CPU bounds

| Bound | Value | Where |
|---|---|---|
| Computed only while a viewer asks | no viewer, no matching | `CameraStreamService._get_stereo_depth` |
| Frame cap | **5 maps/s** however many viewers | `CameraStreamService.STEREO_DEPTH_MAX_FPS`; the route clamps a depth stream to the same 5 (`STEREO_DEPTH_MAX_FPS` in `routers/camera.py`) |
| Working size | 480x360, one quarter of the pixels of a 1280 px eye | `DepthSettings.work_width` |
| Worker | one thread of its own, so a match never delays a camera read | `_depth_executor` |
| Hidden tab | the page closes the stream, so matching stops | `useStereoFeed.ts` (`visibilitychange`) |
| Streams | at most 4 stereo streams at once (existing limit) | `_StreamSlots` |

Measured on this repository's Thor host (aarch64, 14 cores, loaded) with a real pair captured from
the Pi: 15 ms per map with 4 OpenCV threads, 38 ms with 1 thread, plus about 2.4 ms for the JPEG.
**The Pi 5's own cost was not measured** (the Pi was inspected read-only); the 5 maps/s cap is what
bounds it.

### Interfaces

| Interface | What |
|---|---|
| IPC `get_stereo_depth` (`quality` 10-95) | `{frame_id, source_frame_id, timestamp, age_s, depth (base64 JPEG), width, height, num_disparities, valid_fraction, compute_ms, rectified: false}`. Refuses what `get_stereo_frame` refuses (no pair yet, camera not delivering, pair older than 2 s). `camera_ipc_client.get_stereo_depth()` is the client. |
| IPC `stereo_status.depth` | `{available, error, max_fps, width, height, num_disparities, rectified, valid_fraction}`. `valid_fraction` is null unless a map was made in the last 5 s. `available` is false without OpenCV. |
| `GET /api/v2/camera/stereo/frame?eye=depth&quality=` | one JPEG of the map. Headers `X-Frame-Age-S`, `X-Frame-Id` (changes only when a new map is made), `X-Depth-Valid-Fraction`. |
| `GET /api/v2/camera/stereo/stream.mjpeg?eye=depth&fps=&quality=` | the map as MJPEG; `fps` defaults to 5 and is clamped to 1-5. Never sends the same map twice. |

The dashboard asks for the depth stream only while the camera service says `active` with a fresh
frame, the depth view is available, and the tab is visible. When the service predates depth (no
`depth` block) or lacks OpenCV, the card says **Depth view unavailable** with the reason and offers
**Show the two eyes**; it never shows a broken picture.

## Simulation

With `SIM_MODE=1` the driver generates a synthetic pair with real parallax: textured ground that
sits 0.9 % of the eye width further left in the right eye, and a box that drifts about and sits
2.8 % (nearer, so it reads warmer). At the working width that is 4.5 px and 13.5 px; the matcher
returns a ground median of 4.5 px and a box of 13.4-13.9 px. No hardware, no `cv2.VideoCapture`.
OpenCV and `fcntl` are imported inside the functions that use them, so the modules import on a
machine without them.

## Why the picture used to look grainy and black and white

It is not a pixel-format or decode defect. `v4l2-ctl --list-formats-ext` on the camera lists a
single format, `MJPG`, which OpenCV decodes to BGR as it is; nothing on the stereo path converts to
grey; the eyes are split at the exact middle (`frame[:, :mid]`, `frame[:, mid:]`). The sensor is a
colour sensor: frames captured from the Pi contain strongly red pixels (BGR 26, 25, 135).

The cause is the camera's own **picture controls**. A UVC camera keeps gain, gamma, sharpness and
the rest until it loses power, and the driver never wrote any of them, so the picture was whatever
the last session left. On 2026-12-12 the Pi's camera read gain 8 (its maximum, default 1), gamma 300
(maximum, default 100), sharpness 50 (default 2), contrast 48 (default 0) and manual exposure: the
maximum analogue gain is the grain, and gamma at its maximum with that gain washes mid-tones to
near-grey. `camera.stereo.controls` in `config/hardware.yaml` is now the baseline
(`StereoCameraDriver.apply_controls`): the camera's own declared defaults with automatic exposure,
written with `VIDIOC_S_CTRL` every time the service opens the camera, each read back, and the result
reported in `stereo_status.controls` (`applied` / `failed`). A control the camera refuses is
reported and never stops the camera opening.

The write uses a second file descriptor on the device inside the owner process, for control ioctls
only; it never streams from it, so the single-owner rule holds. Nothing else may write these
controls after the open, or it wins (a tool that applies saved picture values to the same camera
must not save the extremes).

## Getting metres (not done)

A depth in metres needs, in this order: a measured baseline (the mount CAD carries a 60 mm
placeholder; the real distance between the lenses is unmeasured), a checkerboard calibration of both eyes
(`cv2.stereoCalibrate`), rectification maps (`cv2.stereoRectify`, applied before matching), and then
`Z = f * B / d`. None of that exists here, so none of it is invented.
