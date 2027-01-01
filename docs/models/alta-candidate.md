# Model card: the Alta's small detector (`lb_alta_md_v1`, candidate, not installed)

Written 1 January 2027 from `research/alta_small/REPORT.md` and `RULES.md`. Every number is one a tool printed;
the file that holds it is named in the data folder. **Nothing is installed on the Alta**: the stock SSDLite
MobileDet (COCO) runs there today.

## What it is

- A small detector for the Alta's NPU that detects **person and child as one class, and pet**, only: class order
  `person` (person and child as one), `pet`, `wildlife`, `hose`, `sprinkler_head` - the first names of the yard
  list, so board and Pi name a box as they are. Outputs 2 (`wildlife`), 3 (`hose`) and 4 (`sprinkler_head`) were
  never taught and are not counted (`research/alta_small/RULES.md`, 31 December 01:36). uint8 input 416 x 416,
  stretched as the Alta's camera does it, 2,945 M multiply-adds a frame.
- Trained on the V100 server (60 epochs, then 5 with 8-bit rounding: QAT), on corpus `real_v3n_86f3ee6a3b3d`
  (labels person = person and child, pet = pet and wildlife-as-ignore; the view `research/alta_small/view/`,
  digest `00405944bb2d2a3d...`). On its own validation mAP50-95: 0.588 before QAT, 0.586 after.
- Exported both ways; the `--correct 0` file is taken (`research/alta_small/out/v1_nocorr/lb_alta_md_416_uint8.tflite`,
  weights `runs_v100/lb_alta_md_v1_q/weights/best.pt`). Rule 4 (the exported file against the trained model, 100
  photos): **98 of 100 agree at 0.40 and 99 of 100 at 0.25** (bar: 95 at both). The default (bias-corrected) file
  95 / 96 also passes; the rule takes the higher total. Same boxes with tflite-runtime 2.14.0 (the Alta's) as
  with TensorFlow 2.21: 100 of 100.
- NPU check: 99 operations, **93 on the NPU**; the 6 DEQUANTIZE at the outputs run on the processor.

## Against the stock model it would replace (small people and pets, 680; lawn photos, 690)

Counted as the stock model was, in scope (a wildlife box is neither a find nor a false stop):

| | stock SSDLite | lb_alta_md_v1 |
|---|---|---|
| found of 100 at 8 lawn photos with a false alarm | 10.3 | 13.1 |
| at floor 0.40: found of 100 / lawn photos with a false alarm | 31.5 / 79 | 19.1 / 10 |
| at floor 0.25: the same | 47.8 / 352 | 32.6 / 17 |

At equal false alarms the new model is better; at the stock model's floor 0.40 it is more cautious. The owner
approved a board test at a score floor of **0.25** (1 January 2027), to run after the Alta's quiet week (2
January 13:07 CST).

## What waits, and what is not measured

- **Speed and what the delegate takes are only known on the board** (rule 6). The board test: one pass on the
  Alta, 100 photos; pass = only the 6 DEQUANTIZE steps on the processor, NPU and processor give the same boxes on
  95 of 100 at 0.40 and 0.25, 95th-percentile time under 150 ms (`research/alta_small/board/run_test.sh`).
  Installing it is a separate ask after the test, with a rehearsed install and rollback (`board/install_model.sh`).
- The Alta's NPU computes quantised convolutions and takes the 93 operations; on the board the delegate is
  required to report the same coverage or the install script refuses it.
- Nothing was measured on the Alta in service; the stock model runs there today.
