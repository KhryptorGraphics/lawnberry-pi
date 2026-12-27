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
| extension cord (`wire`), pulled straight between two spots | 150 | 30 | 98 % |
| any other class, if you like (`hose`, `rock`, `toy`, ...) | 30 | 6 | 85, 80 or 70 %, by its tier |
| the empty lawn | 30 minutes | 6 | at most one false stop in 10 minutes |

Every subject stands on at least three spots and is approached from both sides. With three subjects
out at once a day takes about an hour.

## Rules

- **The mower stays parked and off.** Nothing here needs it.
- **Nobody but the subject is in the picture.** Whoever pushes walks behind the camera. The tool counts a
  sighting only where the subject is, so a bystander is not taken for it, but on the empty lawn anybody in
  view is a false stop.
- **Never a child, never a wild animal.** They are measured on photos, and the tool refuses them.

## Once

1. The cart carries the stereo camera, the Pi 5 with a battery, and the GNSS antenna with a clear
   view of the sky. The camera has the **height and the tilt it will have on the mower** and looks straight
   ahead. The lens covers are off; the tool refuses to record through a covered lens.
2. Both scripts are on the Pi: `/apps/lawnberry-pi/scripts/approach_passes.py` and
   `capture_yard_frames.py`. The dashboard shows `RTK_FIXED`.
3. Measure two distances along the ground, in metres: on the **mower**, from where the stereo camera
   will be to the mower's foremost point (casters or foot plate, not the deck; the same number as
   `mount.front_edge_m` in `config/stereo.local.yaml`); on the **cart**, how far the antenna is ahead of the
   camera (negative when it is behind). The cart cannot show what the mower's seat hides from the camera.
   Then the height of the lens above the ground, in metres, and how many degrees it looks down (a phone's
   level, held to the camera). **The first line is needed after every login**, on every day and for every part of
   this page:

   ```bash
   cd /apps/lawnberry-pi && alias ap='.venv/bin/python scripts/approach_passes.py'
   ap setup 2.10 0.25 1.50 25
   ```

   All distances below are those of the mower's front edge, 2.10 m ahead of the camera in this example. When the
   camera on the mower is moved, move the one on the cart as well and set this up again.
4. Mark at least three spots, 15 m or more apart. Push a peg in flush with the ground, put the antenna
   right above it, hold it still, and:

   ```bash
   ap mark A
   ```

   It refuses without a steady RTK fix, and a second name for a place that has one. Then `C` and so on.
5. A cord needs two pegs each time, one at each end, 5 m or more apart: `ap mark B1`, `ap mark B2`. Three such
   pairs count as three spots; `B2-B1` is the same one as `B1-B2`.

## Every day

1. Put one subject on each spot, not on the same one as last time: a person on A, the pet on C, the cord
   pulled straight from peg B1 to peg B2. Person and pet may move on the spot, sit or lie.
2. Start the round, naming what stands where:

   ```bash
   ap record A=person B1-B2=wire C=pet
   ```

3. Start each approach about 10 m away and walk at mowing speed. Go straight at the subject half of
   the time, until the mower's front edge would be 1 m from it (here: until the camera is 3.1 m from it); pass
   it 1 to 2 m to the side the other half. Come from both directions.
4. Ctrl-C ends the round. The tool then says what counted, why something did not, and what is still
   needed. The same at any time: `ap count`.
5. Clear the lawn and walk over the empty grass for 7 minutes: `ap record --clean`. Of one day 6 minutes count,
   and the time standing still does not.
6. Whenever a subject changes its spot, end the round and start a new one. When the login breaks off, the round
   ends there and is kept: log in again and start the next.

An approach counts when the front edge comes from more than 5 m to 2 m or less. It is seen in time
when the model reports the right class where the subject is, in a picture taken from 3 m down to 1 m, at
the confidence it runs with on the mower. The middle of the box has to be in the direction of the spot; of a
cord the box has to hold a piece. The distance to a cord is that of its nearest point, wherever the cart
crosses it.

## Pictures to learn from

The same cart and the same pegs give the detector what it has never seen: this lawn, and cords on grass
(on 26 December 2026 its training photos held 80 cords, none of them on a lawn, and it found none in 400
photos with one). **Nobody draws boxes.** The program knows where the thing lies, and leaves out every
picture in which it cannot make it out. These rounds never count for the tests: a model must not be examined
on what it has learned from.

```bash
ap record --training B1-B2=wire          # Ctrl-C ends it; then it says how many pictures it got
ap record --training A=toy C=person
ap record --training --clean             # the empty lawn: what is no obstacle
```

**Before anything else, one round of 3 minutes:** an orange, yellow, red or blue cord, straight between two pegs, in the
**longest grass you mow**. Walk toward it from both sides. A few seconds after Ctrl-C the tool says in how many of the
pictures that count the cord can be made out (those that look along it are left out: there is too little of it in them):

```
wire B1-B2: can be made out in 18 of 20 pictures taken 1 to 3 m before it
```

It knows where such a cord lies, so a detector will hardly see it more often. **When it is less than half, stop there:**
check the height and the tilt you gave, the pegs and that the cord is straight, and do the round again. If it stays that
low, the grass or the camera's place hides the cord, and more recordings will not help. The tool says this after every
round with a cord, also in the tests.

- **Cords first:** every coloured cord you use (also a hose or a rope: `B1-B2=hose`), pulled straight, in several
  places, in sun and shade. 3 minutes a round, walking over it and along it from all sides. About 20 rounds.
  - **Orange, yellow, red or blue:** found in 138 of 146 test pictures. Green, brown and white ones in 52 of 124. A
    **black** one never: it cannot be told from a shadow, and its pictures are thrown away.
  - **One line at a time:** no other cord, hose or rope within 1 m of it. The program cannot know which is which.
- **Then what lies around in your yard**, one thing on each spot: `person`, `pet`, `ball`, `bicycle`, `bin`,
  `bucket`, `droppings`, `furniture`, `glass`, `hose` (coiled), `pole`, `sign`, `tool`, `toy`, `trash`,
  `umbrella`, `wheelbarrow`. The program refuses what cannot be labelled reliably (a rock, a planter).
- **Whatever else lies on the lawn in front has to go, or be named.** A rock, a planter or a hedge cannot be named: do
  not record where one stands in view.
- **Walk toward the things.** A picture counts while what you named is within 8 m in front. With it behind the camera
  or half at the side the picture is thrown away, so do not pull the cart back; turn round.
- A few minutes of the empty lawn at every spot, before and after.
- **The lawn changes.** Pictures of brown winter grass teach little about green grass. Record again when it is
  green, and do the tests on it, before the mower drives by this detector.

On the GPU machine (`docs/gpu-machines.md`), the first line only once:

```bash
ssh-copy-id kp@<the Pi>
scripts/pull_yard_frames.sh
DATA="$(python3 -m gpu_host data)"
python3 -m gpu_host run recording-labels --wait 60 -- \
    "$(python3 -m gpu_host env training)/bin/python" -m workshop.label_recordings \
    --recordings "$DATA/yard_frames" --out "$DATA/datasets/recordings_1"
```

The result goes into the next training **next to the photos**: `docs/ai-training-pipeline.md`, "The next training", has the
commands. Every picture is in it twice: whole, and its middle as the detector sees it in its second look (below).
`manifest.json` in it says how many pictures were left out and why. If most say
"cannot be made out", the camera's height or tilt is wrong, the cord was not straight, another line or a shadow lay
beside it, or its colour is too close to that of the grass.

## Scoring a model

On the chip. The live detector is off meanwhile, so the mower stays parked:

```bash
.venv/bin/python scripts/pi_detector_ctl.py release
ap score --backend hef --model /path/to/model.hef --out ~/approach-report.json
.venv/bin/python scripts/pi_detector_ctl.py reload
```

Exit 0: everything passed. 1: something failed; the report names the missed approaches with their
first picture. 3: nothing failed, but more approaches are needed. **Only exit 0 lets a model go live.**

The model is scored as its sidecar says it will run, with its limits and with or without the second look at the middle
of the picture (`"middle_look": true`, `docs/ai-architecture.md`). Score it with the second look: small things are seen
much better. A sidecar that is changed afterwards has not been tested.

If many approaches are "reported only away from the spot", the camera does not look straight ahead,
or its picture is not the 90 degrees wide its listing says (`HFOV_DEG` in the script).

The unconverted model, elsewhere: copy the folder there and add
`--backend onnx --model best.onnx --spec sidecar.json --folder COPY`.

What a cart does not show is the shake of the running mower. Look at the pictures of the first
autonomous run with the blade disconnected ([field trials](field-trials.md) 7.3) for blur.
