# Model card: the yard detector (`real_v3_full_r21_final`, release candidate 2)

Written 1 January 2027 from the release folder `experiments/release/rc2_real_v3_r21/` and its chips reports.
Every number is one a tool printed; the file that holds it is named in the data folder. Scope, by the owner's word
of 30 December 2026: people, children, dogs and cats, and yard things a mower must not run over or into. Wild
animals are counted in no number below.

## What it is

- Yard detector, 61 classes, YOLO26m (the training folder's name says "yolo26s"; the model is the medium one,
  begun from the maker's Objects365 weights), 640 px, for the Pi 5's Hailo-8L. **Advisory only: nothing on the
  mower stops for it** (`docs/ai-architecture.md`).
- Round 21 of 60 of the training `real_v3_full` on corpus `real_v3n_86f3ee6a3b3d` (`epoch20.pt`). Kept under the
  candidate rule; it replaced round 6 on Y1. The full run stopped after round 40 by its stop rule (three kept
  rounds in a row not better than round 21: 26, 31, 36; `last.pt` round 40 and `best.pt` round 39 scored worse
  too). **Round 21 is the run's choice** and the installed model.
- Converted on the V100 server's processors with the Hailo compiler 3.34.0 (model zoo 2.19.1).
- **Installed on the Pi 5 on 1 January 2027 at 00:17 CST** as the advisory stereo detector, on the owner's word
  of 29 December 2026: `data/hailo/detector.hef` and its `detector.json` sidecar. Before that, the zoo YOLO26s
  (COCO) ran there. Rollback in five minutes: `experiments/release/INSTALL.md`.

| File | SHA-256 |
|---|---|
| `best.pt` (round 21) | `2135a9dfe5485468dca27cbfc589f9a582e9c9465e7471c7e9f894a2cfdd9c6a` |
| `best.onnx` | `ed91b4f7180d09176bea9b0a911739813fba35f91f9b65659bc92e345538673e` |
| `cand.hef` (what the chip runs) | `9c5bf5d945d065474eb949506176de1f31ead9bc68e3b1be1a65b50115613786` |

## On the Pi's chip

- **Conversion, in the compiler's emulation** (not on the chip): mean AP50 of the 19 classes with at least 20
  boxes: float 0.5474, converted 0.5092 (93 of 100). Sidecar `logit_offset` 0.39, measured on the chip.
- **Speed:** 51.0 ms a picture with one look (what ships), 102.3 ms with two; stock model 22.7 ms. Live: 14.4
  analysed pictures a second at the install (stock 25.4); the rate floor is 5.
- **What ships (setting C)**: offset 0.39, every class at 0.25, one look. Against the stock model, same photos,
  same chip (found of 100):

| | stock (0.25, one look) | this model (setting C) |
|---|---|---|
| person, 898 boxes in 1,164 photos | 76.6 | 80.5 |
| child, 512 | 93.9 | 94.7 |
| pet, 415 | 81.4 | 79.0 (p = 0.110: not behind) |
| small people at the mower's camera size, 266 | 39.8 | 61.3 |
| small pets, 414 | 59.7 | 79.7 |
| empty lawn frames with a stop box, of 690 | 2 | 1 |

- **Small people and pets at equal false stops** (Y4s, chip): found of 100 when 8 of the 690 lawn photos give a
  false stop: one look 83.7 against the stock model's 61.2. When 3 do: 79.1 against 55.2.

## Verdict

**Advisory grade** (rule in `experiments/release/RULE.md`, written before this model had a number on the chip):
P1 met (51 ms a picture, one look), P2 met (every deciding number is from the chip), P3 met (setting C passes
every check against the stock model), P5 met (this card; install and rollback rehearsed without a board). **P4,
the gate of `scripts/eval_detector.py` on the chip, has no verdict**: a hard-stop class needs 150 labelled boxes
and E holds 4 of `wire`. So by the goal's P4: person, pet and child are **below gate** (chip recall at
confidence 0.05: 0.906, 0.841, 0.873 against 0.98), `wire` is **not measurable**, wildlife is out of scope since
30 December 2026.

## What is not good, and what is not measured

- **No stop class reaches its gate.** From confidence 0.05 it finds 0.906 of the labelled people, 0.841 of the
  pets, 0.873 of the children. The gate is 0.98; the distance forecast (`size_forecast.txt`) reaches it at no
  distance (at 3 m an adult 89 of 100 with one look, a child 84; at 8 m an adult 74, a child 71).
- **Loose things without a name are mostly not seen.** Of 23 real held-out hoses: 0 as a hose at 0.25, 2 as
  anything. On the labelled photos, found as anything: people, children and pets 88 of 100 (stock 85), loose
  things 57 (stock 46), fixed things 46 (stock 11).
- **Pets on the labelled photos**: 79.0 against 81.4 (p = 0.110; the rule judges all of E). On the fair set of
  pets of ordinary size that neither model learned from: 94.5 against 88.9.
- **Wire: a first test set exists now** (`research/wire_test/README.md`, 1 January): 231 wire boxes on E (4) -
  77 real cords from Visual Genome (mostly indoors) and 150 drawn lawn cords. The original model at confidence
  0.05 finds **1 of 77 real** and 73 of 150 drawn (the drawn cords favour the model: training used related
  drawings). The formal chip gate on that set is a pass of 2 January 2027.
- Nothing here was measured on the mower, in motion, or in the owner's yard.

## Install and rollback

`experiments/release/INSTALL.md`: `bash experiments/release/install_on_pi.sh rc2_real_v3_r21` (dry), `--go`;
back with `bash experiments/release/install_on_pi.sh rollback --go`. Rehearsed off the board for these very
files; installed and confirmed by the API on 1 January 2027 at 00:17 CST.
