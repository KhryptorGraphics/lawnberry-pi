# Model card: the ground-type model (`ground_v1`)

Written 1 January 2027 from `experiments/ground_v1/result/REPORT.md` and `experiments/ground_hef/REPORT.md`.
Every number is one a tool printed; the file that holds it is named in the data folder.

## What it is

- `ground_v1` labels each pixel with one of 13 ground classes (`yard_perception/ground.py`): lawn, path, driveway
  and the like as drivable; bed, water, drop-off, hole, hard obstacle and the rest as no-go ground.
- Trained on the Thor: 100 rounds, 17.5 hours, best mean IoU 0.72 at round 98 on pictures shrunk to 640 px
  (`thor-ground-v1.service`). Exported to ONNX (scores per 8 x 8 cell of a 640 x 640 letterboxed picture).
- Compiled for the Pi's Hailo-8L under the rules written before any number (`ground_hef/REPORT.md`, 29 December):
  level 1, then level 2 for the classes that lose. **Not in service**: the camera service holds one model today,
  so running it needs a repository change with its own review; no install or rollback is written for it.
  Nothing steers or stops by its mask.

## Scores on held-out pictures (processors)

5,519 held-out pictures of 9 public sources, each at its own size: of the ground a mower must not drive on,
5.6 % was called drivable; counting only what does damage (bed, water, drop-off, hole, hard obstacle, other),
3.0 %. Of the drivable ground, 5.4 % was called not drivable. Mean IoU of the 13 classes: 0.74. Worst at being
called drivable: soil (23 %), drop-off (21 %), hole (16 %; learned and tested mostly on road potholes), bed
(11 %). The same pictures chose the checkpoint, and none comes from this mower's camera.

## On the Pi's chip (1 January 2027, passes 2 and 3 of the day; `ground_hef/REPORT.md`)

- **Scores accepted** (502-picture sample; ONNX against the chip, same pixels): no-go ground called drivable
  5.77 % against 6.11 % (-0.34 points); hazards called drivable 3.33 % against 3.30 %; drivable called no-go
  5.26 % against 5.62 %; mean IoU 0.734 against 0.735. The emulation had given no such gain (6.10 % against
  6.11 % on the same sample; 5.72 % against 5.56 % on all 5,519): the chip's 0.34 points lower is measured, not
  predicted.
- **Speed alone: 22.0 ms a picture** (median; 45.6 a second).
- **Beside the detector in service** (rc2, one look) on one scheduled VDevice: alone 19.3 pictures a second; one
  thread, the two in turn **12.6 / 12.6**; ground twice a second 18.2 detector / 2.0 ground; ground once a second
  18.8 / 1.0. Both stay above 5 a second in the deciding phase (d). The stock YOLO26s beside it: 18.4 / 18.4 in
  turn.
- What these times leave out: reading the camera, shrinking the picture and decoding on the Pi's processor, and
  the camera service itself (it holds one model today).

## Verdict

**The verdict of the ground plan's rule 4.3 only** (`ground_hef/REPORT.md`): scores accepted on the chip, P1
alone met (22.0 ms a picture), the sharing rule met with the detector in service. **Not the goal's advisory
grade**, which also asks P3 (nothing runs today to compare with) and P5 (no install or rollback is written for
the ground model). Not in service anywhere.

## What is not good, and what waits

- Soil, drop-off, hole and bed are the worst classes at being called drivable, on public photos, not on the
  owner's ground.
- Of the two sources at mower height, one marks no ground that is forbidden; the other (733 pictures of 2
  recordings) gives 2.3 %.
- Running it in service: a change in `backend/src/services/camera_stream_service.py` with its own review, plus an
  install and rollback runbook. Not started.
