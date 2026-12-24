"""Detector class set (W2/W5), in priority order.

``id`` order is the YOLO class index and must never be reordered once a
dataset version exists; append only. ``prompt`` is the open-vocabulary text
given to MM Grounding DINO for auto-labeling.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DetClass:
    name: str
    tier: int  # 1 hard-stop, 2 damage, 3 structure, 4 terrain, 5 unknown
    prompt: str


CLASSES: tuple[DetClass, ...] = (
    DetClass("person", 1, "person"),
    DetClass("pet", 1, "dog . cat"),
    DetClass("wildlife", 1, "deer . rabbit . squirrel . bird . turtle . snake"),
    DetClass("hose", 2, "garden hose"),
    DetClass("sprinkler_head", 2, "sprinkler head"),
    DetClass("toy", 2, "toy . ball"),
    DetClass("tool", 2, "rake . shovel . hand tool"),
    DetClass("rock", 2, "rock"),
    DetClass("root", 2, "exposed tree root"),
    DetClass("furniture", 2, "chair . table . bench"),
    DetClass("planter", 2, "planter pot"),
    DetClass("house", 3, "house"),
    DetClass("fence", 3, "fence"),
    DetClass("shed", 3, "shed"),
    DetClass("wall", 3, "wall"),
    DetClass("bed", 3, "flower bed"),
    DetClass("edging", 3, "lawn edging"),
    DetClass("tree", 3, "tree trunk"),
    DetClass("path", 4, "paved path"),
    DetClass("driveway", 4, "driveway"),
    DetClass("mulch", 4, "mulch"),
    DetClass("water", 4, "water . pond"),
    DetClass("dropoff", 4, "step . drop-off"),
    DetClass("unknown_obstacle", 5, "obstacle"),
    # Appended after the first dataset version: ids 0-23 keep their meaning, so an older
    # label set stays valid and these two simply have no samples until SDG renders them.
    DetClass("trash", 2, "trash . garbage bag . plastic bag . litter"),
    DetClass("stump", 3, "tree stump . cut tree trunk"),
    # Appended when the set was widened to everything a mower can meet in a yard. Ids stay
    # append-only: 0-25 keep their meaning, so every existing label set remains valid and a
    # model trained on the narrower set still decodes these ids. A class with no SDG asset and
    # no procedural generator simply has no samples until one is added (build_yard_dataset
    # --allow-missing records the gap); it must not silently vanish from the list.
    # Tier 1 is the hard-stop set: the gate asks 0.98 recall, so a miss is a safety failure.
    DetClass("child", 1, "child . toddler . kid . baby"),
    DetClass("wire", 1, "power cord . extension cord . cable . wire"),
    DetClass("glass", 2, "broken glass . glass shard . bottle"),
    DetClass("thorn", 2, "bramble . thorn . blackberry . nettle"),
    # Tier 2: what the blade destroys, or what destroys the blade.
    DetClass("ball", 2, "ball . football . soccer ball . tennis ball"),
    DetClass("bicycle", 2, "bicycle . bike . scooter"),
    DetClass("trampoline", 2, "trampoline"),
    DetClass("swing", 2, "swing . swing set . slide . climbing frame"),
    DetClass("pool", 2, "paddling pool . swimming pool . water feature"),
    DetClass("garden_light", 2, "garden light . solar lamp . path light . lantern"),
    DetClass("ornament", 2, "garden gnome . ornament . statue . wind spinner"),
    DetClass("bucket", 2, "bucket . watering can . pot . plant pot"),
    DetClass("wheelbarrow", 2, "wheelbarrow . cart . barrow"),
    DetClass("mower", 2, "robot mower . lawn mower . mowing machine"),
    DetClass("rope", 2, "rope . leash . tether . net . string"),
    DetClass("bin", 2, "wheelie bin . garbage bin . dustbin . recycling box"),
    DetClass("compost", 2, "compost pile . compost heap . compost bin"),
    DetClass("bone", 2, "bone . chew toy . dog toy"),
    DetClass("droppings", 2, "dog poo . droppings . manure . animal waste"),
    # Tier 3: fixed structure to route around rather than hit.
    DetClass("post", 3, "fence post . post . stake"),
    DetClass("gate", 3, "gate . garden gate"),
    DetClass("hedge", 3, "hedge . bush . shrub"),
    DetClass("greenhouse", 3, "greenhouse . cold frame"),
    DetClass("deck", 3, "deck . patio . veranda"),
    DetClass("stairs", 3, "stairs . steps . step"),
    DetClass("pole", 3, "lamp post . utility pole . flag pole"),
    DetClass("sign", 3, "sign . signpost . notice"),
    DetClass("mailbox", 3, "mailbox . letterbox"),
    DetClass("clothesline", 3, "clothesline . washing line . rotary dryer"),
    DetClass("umbrella", 3, "parasol . umbrella . sunshade"),
    # Tier 4: ground the mower must not drive into.
    DetClass("gravel", 4, "gravel . loose stones . shingle"),
    DetClass("stepping_stone", 4, "stepping stone . paver . paving slab"),
    DetClass("hole", 4, "hole . burrow . pit"),
    DetClass("ditch", 4, "ditch . trench . gully"),
    # Appended for real_v2 (owner, 2026-12-14: the detector must name "stumps, trees, trash, limbs,
    # wire, and basically anything the mower would want to avoid"): fallen branches had no class.
    # Id 60; ids 0-59 keep their meaning, so a 60-class model still decodes (it never predicts it).
    DetClass("limbs", 2, "fallen branch . stick . log"),
)

NAMES = [c.name for c in CLASSES]
HARD_STOP = [c.name for c in CLASSES if c.tier == 1]
# Compiled-model recall gates on the real validation set (W5).
RECALL_GATE = {1: 0.98, 2: 0.85, 3: 0.80, 4: 0.70, 5: 0.80}
