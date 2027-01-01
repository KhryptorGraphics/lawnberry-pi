# Real training data: what is available, what it may be used for, what is here

The yard model needs real pixels. This page records every source that was checked, its licence as
read from the source itself, and what is actually on this host. It exists so nobody re-derives it
and nobody ships on a licence that was assumed rather than read.

Rules this page encodes:

- **A source is listed only if it was fetched.** Numbers quoted from a search snippet are marked.
- **`val` is never trained on.** COCO `val2017` is the standard evaluation split; a flat directory
  handed to `workshop.train_detector` is md5-split 90/10 into training, so it is converted with
  `workshop.coco_to_yard --split val` and the trainer's `has_splits` path keeps it out of train.
- **Unmapped is dropped, never relabelled.** `workshop/coco_to_yard.py`'s map is pinned by
  `tests/unit/test_coco_to_yard.py`; a COCO category that is not the yard thing is omitted.

## Detection data (boxes) - what actually exists

| source | licence (as read) | covers | usable |
|---|---|---|---|
| **COCO 2017** | annotations **CC BY 4.0**; images are Flickr-hosted under Flickr terms, **not** a blanket CC licence | person, pet, wildlife (bird/deer), ball, bicycle, furniture, planter, umbrella, toy | **research yes; commercial needs a per-image look** |
| **LVIS v1.0** (1203 classes) | not stated on the reachable page | hose, bucket, wheelbarrow, lawn_mower, trampoline, mailbox, pole, signboard, statue, trash can, barrel, basket, cart, flowerpot, log, balls | **confirm the licence before use** |
| Open Images v7 | annotations CC BY 4.0, images CC BY 2.0 | people/animals, pool, stairs, bin, sign - **none** of fence, wall, bucket, hose, sprinkler, wheelbarrow, trampoline, swing, mailbox, gate, hedge, shed, greenhouse, deck, driveway, gravel, mulch, ditch, stump, rock | partial |
| Objects365 | **academic use only**, images not redistributable | - | **no** |
| ADE20K, Mapillary Vistas | **images non-commercial** | path, fence, rock, water, stairs, pool, pole, sign, streetlight, trash can | research only |
| GOOSE (off-road) | **CC BY-SA 4.0** | grass, vegetation, terrain, poles, fences | yes, with attribution |

**The lawn-robot dataset that would have solved this is not released.** The Bremen *unstructured
lawn* set (7,500 images, 7 segmentation classes, Appl. Sci. 14(11):4884) states in its
data-availability note that the data is not included - "inquiries to the corresponding author".
`Lawnbot` could not be found in arXiv, DataCite or Zenodo.

## Cut vs tall grass - the honest position

There is **no purpose-built, pixel-labelled cut-vs-uncut dataset** at useful scale.

| source | licence | state |
|---|---|---|
| **Bremen grassseg** (Gruhlke 2018) - 7,500 robot-perspective images, binary `mowable`/`non-mowable` | not stated on the page; treat as research use | **downloadable**, 29.4 GB; the full download here is incomplete; `real/ground_v1` took 942 of its frames by HTTP range requests |
| **YCOR** (Yamaha-CMU Off-Road) - 1,076 images, `traversable grass` / `high vegetation` / `non-traversable low vegetation` | **CC BY 4.0** | on this host (`real/cutline_v1/ycor`), and the cut-line network was pretrained on it; its Box share (`cmu.box.com/s/3fngoljhcwhqf2z5cbepufh331qtesxt`) returned 404 |
| Roboflow `detect grass height` - 1,287 images, `ShortGrass`/`Long_Grass` boxes | Roboflow community terms | needs an account; not fetched |
| Roboflow "Cut vs Uncut" - 28 images | unknown | seed only |

The real answer is **self-labelling**: RTK position plus the planner's coverage mask gives
cut/uncut per captured frame for free. Robot-supervised crop-row segmentation is published
precedent for exactly this.

## Synthetic sources and their licences

| source | may train? | note |
|---|---|---|
| **Poly Haven** | **yes, explicitly** | their FAQ answers "Can I train an AI with your content? Yes."; CC0 |
| **ABO** | yes | CC BY 4.0 (it moved from NC to BY in 2023; use current S3) |
| **Objaverse 1.0** | per object | CC0/BY only; ~77k objects are NC |
| **ShapeNet** | **no** | terms: non-commercial research, binds a for-profit employer |
| BlenderKit | unclear | royalty-free forbids asset redistribution and says nothing about ML |
| **Isaac Sim assets** | yes, and outputs may be sold | the licence FAQ says simulation outputs need no licence; never ship the USD/meshes |

## What is on this host

`data/real` is `~/lawnberry-data/real` on the Thor.

| path | contents | state |
|---|---|---|
| `data/real/coco/val2017` | 5,000 images | complete |
| `data/real/coco/annotations` | `instances_val2017.json` etc. | complete |
| `data/real/coco_yard/images/val`, `labels/val` | **3,549 images / labels** converted from val2017 | complete |
| `data/real/coco/train2017.zip` | 19 GB | complete |
| `data/real/coco_yard/images/train`, `labels/train` | **84,019 images / labels** converted from train2017 | complete |
| `data/real/bremen/grassseghb.zip` | 29.4 GB | incomplete; no download running |

The yard detector (`datasets/real_v2_8c9b4e7e80b0`: 155,102 training photos, none synthetic; its successor
`real_v3n_86f3ee6a3b3d`: 208,562 training photos, 3,908 of them drawn cords) also draws on sets this page does not
list (Open Images, Visual Genome, ADE20K, camera-trap and litter photos); their licences are not recorded here.

Converted instance counts (val2017, after dropping the 66 unmapped categories):

```
person 10777  furniture 3138  wildlife 427  pet 420  umbrella 407
planter 342   bicycle 314     toy 305      ball 260
```

**Precondition for real-data training:** `data/real/coco_yard/images/train` must exist (converted
from train2017 with `--split train`; it does) before `--real data/real/coco_yard` is passed to
`workshop.train_detector`. Without it `has_splits` is false and the val images are md5-split into
training.

## Reproducing the conversion

```bash
python -m workshop.coco_to_yard \
  --images data/real/coco/train2017 \
  --ann data/real/coco/annotations/instances_train2017.json \
  --out data/real/coco_yard --split train

python -m workshop.coco_to_yard \
  --images data/real/coco/val2017 \
  --ann data/real/coco/annotations/instances_val2017.json \
  --out data/real/coco_yard --split val
```

## Coverage measured 2026-12-10 (COCO + LVIS, real boxes only)

`workshop.coco_to_yard` converts both; LVIS v1 shares COCO's images, so its annotations cost no
extra image download. Counts come from the per-split `manifest_{train,val}.json`.

```
REAL instances: 486,695 across 21 of 60 classes
person 268,029 · furniture 92,983 · sign 21,200 · umbrella 17,127 · pole 14,801
planter 12,680 · wildlife 10,969 · pet 10,686 · root 8,505 · toy 7,459 · bicycle 7,370
bin 6,559 · bucket 1,346 · ornament 3,192 · mailbox 240 · wheelbarrow 234 · tool 110
hose 50 · mower 12 · trampoline 7
```

**Open Images was checked against the remaining classes** (`oidv7-class-descriptions-boxable.csv`,
602 boxable): it has only **House, Stairs, Tree, Swimming pool, Porch, Bench** from the zero list.
It has **no** fence, gate, shed, wall, path, driveway, gravel, greenhouse, post or rock.

**Still at zero (39 classes)** - and no public box dataset has them:
sprinkler_head, rock, house, fence, shed, wall, bed, edging, path, driveway, mulch, water, dropoff,
unknown_obstacle, stump, droppings, post, gate, greenhouse, stairs, clothesline, gravel,
stepping_stone, hole, ditch.

Those were planned as synthetic renders: every class then had a render source (asset or generator,
pinned by `tests/unit/test_sdg_class_coverage.py`). Since then the list has 61 classes (`limbs`, real
photos only), and the owner has ruled synthetic data out (2026-12-13). Do not report the detector as
covering a class until it has either real boxes or a deliberate synthetic-only note.
