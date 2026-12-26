# Detector approach tests

Does the detector see a person, a pet and an extension cord in time, through the mower's own
camera? A yard detector goes live only after this page is done (owner's approval, 2026-12-22). The
camera is pushed on a cart toward subjects on marked spots. Every picture is kept with its RTK
position, so each later model is scored on the same recordings and nobody has to walk again.

**On hold.** Asked on 2026-12-23 whether the tests can be done on a hand-pushed cart, the owner said
"not yet". Do not start before he does (R34 in `plan/2026-11-22-alignment/00-decisions.md`).

**Why a cart, not somebody driving the mower.** The camera stands behind the seat and looks over it. A driver would fill the picture and be the first
"person" the detector sees, which the empty seat of an autonomous run is not. And no running mower
comes near the person or the pet.

**What it touches.** It reads the stereo camera's left eye and the position, and writes
`/apps/lawnberry-pi/data/yard_frames` (about 2 to 4 GB per hour; the recorder stops before the disk
is full). It sends no motion, blade or camera command. Undo: delete that folder.

**What it needs, over at least five days with different light:**

| Subject | Approaches | Per day at most | Seen in time |
|---|---|---|---|
| adult person | 150 | 30 | 98 % |
| pet | 150 | 30 | 98 % |
| extension cord (`wire`) | 150 | 30 | 98 % |
| any other class, if you like (`hose`, `rock`, `toy`, ...) | 30 | 6 | 85, 80 or 70 %, by its tier |
| the empty lawn | 30 minutes | | at most one false stop in 10 minutes |

Every subject stands on at least three spots and is approached from both sides. With three subjects
out at once a day takes about an hour.

## Rules

- **The mower stays parked and off.** Nothing here needs it.
- **Nobody but the subject is in the picture.** Whoever pushes walks behind the camera. The tool counts a
  sighting only in the direction of the spot, so a bystander is not taken for the subject, but on the
  empty lawn anybody in view is a false stop.
- **Never a child, never a wild animal.** They are measured on photos, and the tool refuses them.

## Once

1. The cart carries the stereo camera, the Pi 5 with a battery, and the GNSS antenna with a clear
   view of the sky. The camera has the **height and the tilt it will have on the mower** and looks straight
   ahead. The lens covers are off; the tool refuses to record through a covered lens.
2. Both scripts are on the Pi: `/apps/lawnberry-pi/scripts/approach_passes.py` and
   `capture_yard_frames.py`. The dashboard shows an RTK fix (quality 4).
3. Measure two distances along the ground, in metres: on the **mower**, from where the stereo camera
   will be to the mower's foremost point (casters or foot plate, not the deck; the same number as
   `mount.front_edge_m` in `config/stereo.local.yaml`); on the **cart**, how far the antenna is ahead of the
   camera (negative when it is behind). The cart cannot show what the mower's seat hides from the camera.

   ```bash
   cd /apps/lawnberry-pi && alias ap='.venv/bin/python scripts/approach_passes.py'
   ap setup 2.10 0.25
   ```

   All distances below are those of the mower's front edge, 2.10 m ahead of the camera in this example.
4. Mark at least three spots, 15 m or more apart. Push a peg in flush with the ground, put the antenna
   right above it, hold it still, and:

   ```bash
   ap mark A
   ```

   It refuses without a steady RTK fix. Then `B` and `C`.

## Every day

1. Put one subject on each spot, not on the same one as last time: a person on A, the pet on C, the cord
   on B with its middle on the peg. Person and pet may move on the spot, sit or lie.
2. Start the round, naming what stands where:

   ```bash
   ap record A=person B=wire C=pet
   ```

3. Start each approach about 10 m away and walk at mowing speed. Go straight at the subject half of
   the time, until the camera is about 3 m from it; pass it 1 to 2 m to the side the other half. Come from
   both directions.
4. Ctrl-C ends the round. The tool then says what counted, why something did not, and what is still
   needed. The same at any time: `ap count`.
5. Clear the lawn and walk over the empty grass for 6 minutes: `ap record --clean`.
6. Whenever a subject changes its spot, end the round and start a new one.

An approach counts when the front edge comes from more than 5 m to 2 m or less. It is seen in time
when the model reports the right class in the direction of the spot, in a picture taken from 3 m down
to 1 m, at the confidence it runs with on the mower.

## Scoring a model

On the chip. The live detector is off meanwhile, so the mower stays parked:

```bash
.venv/bin/python scripts/pi_detector_ctl.py release
ap score --backend hef --model /path/to/model.hef --out ~/approach-report.json
.venv/bin/python scripts/pi_detector_ctl.py reload
```

Exit 0: everything passed. 1: something failed; the report names the missed approaches with their
first picture. 3: nothing failed, but more approaches are needed. **Only exit 0 lets a model go live.**

If many approaches are "reported only away from the spot", the camera does not look straight ahead,
or its picture is not the 90 degrees wide its listing says (`HFOV_DEG` in the script).

The unconverted model, elsewhere: copy the folder there and add
`--backend onnx --model best.onnx --spec sidecar.json --folder COPY`.

What a cart does not show is the shake of the running mower. Look at the pictures of the first
autonomous run with the blade disconnected ([field trials](field-trials.md) 7.3) for blur.
