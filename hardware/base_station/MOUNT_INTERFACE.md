# Base-station box to post mount: the tool-less interface

Owner, 2026-11-23: the box must attach to a square post (3.5 to 7 inches) "securly and robustly",
and "no screws, bolts, or tools should be required to attach and detach".

This file is the contract between the box (`base_station_enclosure.scad`) and the square-post
clamp, through `mount_interface.scad`: the mating dimensions, the load model and `saddle()`.
Since 2026-12-21 the round-pole box has no hanger and does not use it: its base carries the
clamp's front jaw ([ROUND_POST_MOUNT.md](ROUND_POST_MOUNT.md)). Only this file's load model
(the box and mast dead load, the PETG strengths) still applies to it.

Every load figure is a calculation with assumed PETG strengths
(40 MPa along the layers, 12 MPa in tension and 8 MPa in shear across them, E = 1900 MPa).

## How it works

- The box has a **hanger plate** standing off its back wall on three webs, and a **lug** on the
  plate's rear face.
- The mount presents a **saddle**: a floor, two **tongues**, a **spring leaf** with a window, and
  two **shelf arms** that reach forward under the box floor.
- **Hang:** lower the box straight down so the two tongues enter the two pockets between the plate
  and the back wall. The lug pushes the leaf back, then the leaf springs forward over the lug: click.
- **Remove:** reach under the back of the box, push the leaf's bottom strip toward the post with
  one fingertip (through the notch in the saddle floor, travel 2.3 mm, modeled push about 12 N) and lift
  the box 25 mm.

## 2026-11-27: strengthened on both sides

Owner: "the connection between the enclosure and the post clamp must be significantly strengthened
on both sides". The interface had been sized for a 1 kg box plus 100 N. The GNSS mast added since
then hangs about 1.6 kg off the box front, 543 mm ahead of the back wall (its CAD volume and
centroid), and tips the box forward about the shelf-arm tips. Under the same load model the old
interface fails with the mast fitted: the arms reach 52.8 MPa against PETG's 40 MPa along the
layers. Both halves grew, and the mast's dead load is now part of every asserted case.

| | Before | After the 2026-11-27 change |
|---|---|---|
| Box hanger | 80 wide, 3 mm plate on three 3 mm webs, pockets 6 deep | 100 wide (coupon 50), 5 mm plate on three 4 mm webs, pockets 8 deep; inside, the 3 mm floor-tied backer and the web tie stay |
| Saddle tongues | 5.1 x 26.6 mm each | 7.1 x 35.6 mm each |
| Latch leaf | 1.2 x 70 mm, top at z = 16 | 1.6 x 90 mm, top at z = 22: the bridge over the window is 15.5 mm tall, not 9.5 |
| Floor and shelf arms | 6 mm thick; arms 43 mm total width, reaching 62 mm | 10 mm thick; arms 54 mm total width, reaching 85 mm |
| Saddle rear wall / clamp backing | 4 mm; saddle 86 wide | 6 mm; saddle 106 wide (backing overlaps the rear wall by 5.4 mm) |

Calculated, 1 kg box plus the 16.5 N mast at 560 mm (550 until the 2026-12-04 rail dock moved the
mast's centroid forward), plus the accidental 100 N cases below (assumed PETG strengths; nothing
measured):

| Path | Before (with the mast) | After the 2026-11-27 change |
|---|---|---|
| Latch: uplift capacity / worst pull | 214 N / 180 N: margin 1.19 | 576 N / 127 N: margin 4.5 |
| Shelf arms, along the layers | 52.8 MPa of 40: fails | 16 MPa of 40: margin 2.5 |
| Tongues, across the layers | 8.3 MPa of 12: margin 1.45 | 3.2 MPa of 12: margin 3.8 |
| Leaf strain while it bows over the lug | 1.26 % | 0.86 % |

The asserts now require margins of 2 (arms), 3 (latch) and 3 (tongues) with the mast fitted.
`probe_base_station.py` exports the installed mast and fails if its weight or centroid exceeds
the 16.5 N at 560 mm the mount was then sized for (660 mm from 2026-12-15; 17.5 N at 715 mm
since 2026-12-21). **The halves do not mix:** print the new box base and the new clamp front half
(with its saddle) together; the clamp's rear half is unchanged.

## 2026-12-15: the larger, deeper box

The box grew to 273.2 × 218.6 mm outside and 113.75 mm tall with the lid (was 197 × 117 × 50),
and the flat-floor base carries a power box under its floor. The hanger, lug and pockets keep
their size and their place on the back wall, so the saddle and the post clamps are unchanged
prints: their exported meshes match with the old and the new dead loads.

The loaded box is 4.43 kg in CAD, centred 119 mm ahead of the back wall: the flat-floor base,
lid, no-pad plate, pin, power box and cord keeper as solid PETG (2.86 kg), plus 1.57 kg of
assumed hardware, each item where it sits and each pigtail at the front end of its route
(`BOX_HARDWARE` in `probe_base_station.py`): the boards and HATs, the Intel 5300, the five
antennas with their pigtails and jacks, the bricks, the socket end and 1.5 m of hanging cord.
The mast keeps its place on the box front, which puts its printed parts 650 mm ahead of the back
wall (548 mm before). `mount_interface.scad` now sizes the mount for a 5 kg box centred up to
v = -130 (4 kg at -120 until the radios and antennas were counted) and the 16.5 N mast at
v = -660; every asserted margin holds (table below).

One case falls short. The 100 N outward pull at the lid top is asserted at z = 50, the old lid
top. At this box's lid top (z = 113.75) it loads the latch to 221 N of 576 N: a margin of 2.6
against the rule of 3. `base_station_enclosure.scad` echoes this figure; nothing asserts it.
Restoring 3 needs a stronger lug and window, which means a new clamp front half.

## Current reinforced saddle

All three post mounts now use a **16 mm** floor and shelf arms instead of 10 mm, plus a tapered
backing that rises another 12 mm at the collar. At the same width and modeled load, the thicker
arm roots have 2.56× the bending section modulus; modeled arm-root stress falls from about
16 MPa to about 6.2 MPa. This is a geometry comparison, not a tested working load.
The vertical tongues are now **11.1 mm** thick (was 7.1 mm), fitted to **12 mm** pockets in the
box's stronger hanger. A solid bridge backs the saddle to the collar; only the tool-free latch's
travel and the drain/access openings stay hollow. The enclosure and mount front must be reprinted
together. The lid, rear halves and round-pole locking wedges do not change.

## Coordinates

x across the back wall, 0 = box centre. **v = distance behind the back wall's outer face**
(box y minus `Do`; `Do` = 218.6 for the box (117 until 2026-12-15), 79 for the coupon).
z = box z: 0 is the underside of the box floor (the print bed for the base). All mm. Values for
the box; the coupon's short hanger differs only where noted.

### Box half (prints with the base, floor down; pure z-extrusions, lug lead-in 50 degrees)

| Feature | x | v | z |
|---|---|---|---|
| Hanger plate (100 x 6; coupon 50 x 6) | -50..50 (coupon -25..25) | 12..18 | 0..28.5 |
| Webs, 5 mm | -50..-45, -2.5..2.5, 45..50 (coupon ±25) | 0..12 | 0..26.5 |
| Pockets | -45..-2.5 and 2.5..45 (coupon ±20) | 0..12 at the tongues | 45° transitions to the cap above the tongues |
| Lug, flat top | -6..6 | 18..20.5 | 0..6, lead-in below z = 3.0 |

Inside the box, a 5 mm backer (108 wide; coupon 58) ties the rear wall into the floor.

### Mount half: `saddle()` (prints floor down as it stands, no supports)

| Feature | x | v | z |
|---|---|---|---|
| Floor (top = box floor underside) | -53..53 (test piece -51..51) | -4..30.7 | -16..0 |
| Shelf arms (box only) | -36..-6 and 26..50 | -85..-4 | -16..0 |
| Tongues, 1 mm chamfer round the top | 10..44.55 each side (coupon 10..19.55) | 0.45..11.55 | 0..20 |
| Spring leaf, 1.6 thick | -45..45 | 18.5..20.1 | -16..22 |
| Leaf legs to the rear wall | 43.4..45 each side | 18.5..25.2 | -16..22 |
| Window in the leaf; its top edge is a 13.5 mm bridge | -6.75..6.75 | through | -0.6..6.5 |
| Floor hole (leaf room, drain) | -45.7..45.7 | 17.9..24.7 | through |
| Finger notch | -9..9 | 0.6..18.5 | through |
| Drain slot at each pocket's outer end | 40.55..44.75 each side (coupon 15.55..19.75) | 11.6..17.9 | through |
| Cheeks: rigid rear stops for the plate | 45.7..53 each side | 18.3..24.7 | -16..22 |
| Rear wall | -53..53 | 24.7..30.7 | -16..22 |

### Clearances (box seated)

| Between | Gap |
|---|---|
| Tongue and pocket, each face in x and v | 0.45 |
| Plate rear face and leaf | 0.5 |
| Plate rear face and cheeks | 0.3 |
| Lug top and the window's top edge | 0.5 |
| Lug inside the window | 2.0 of its 2.5 (it pokes right through the 1.6 leaf) |
| Room behind the leaf | 4.6 mm (2.3 mm travel required) |

## Keep-out: what the mount must leave free

1. **Drop path.** The box comes straight down from 30 mm above its seat. Above z = 22 (the rear
   wall top) nothing of the mount may come forward of **v = 21.5**; that covers the lug (v 20.5)
   and the lid's back skirt.
2. **Lid skirt.** The lid's back skirt hangs behind the back wall from z = 96.25 to 113.75
   (32.5 to 50 until 2026-12-15), out to v = 5.0 (box) or 5.7 (coupon), plus 0.7 hinge play.
   The lid opens upward and FORWARD (hinge on the front edge), so closed is its rearmost
   position: rule 1 covers its swing.
3. **Under the box floor** (v < -4): only the two shelf arms, in the x ranges above. The power
   pass-through (x = 0.9, v = -140.1, 36 mm keep-out) and the RTK jack (x = -45, v = -115.1) hang
   below the floor, with their cables. The mast's lower tube (x -95..-45, z -25..0) runs under the
   floor from v = -115.1 forward; since 2026-12-04 its 89 mm dock rail rides in a channel under
   the floor at x -71..-56, from the front face 90 mm back (see the next section). On the
   flat-floor base the power box hangs at x -26..75.6, v -202.1..-92.1, z -13..-146: 7.1 mm in front
   of the arm tips, so the arms may not grow forward. The antenna posts stand on the flat-floor
   base's print bed, 11.5 mm under the box floor (since 2026-12-21), and their shafts must stay
   open below: the end posts' at |x| > 143, the rear posts' at x = -120.6, +70 and +120.6,
   v 9.9..23.9.
4. **Finger and drain openings.** The floor hole and the finger notch must stay open from below:
   that is where the finger goes and where water leaves. Nothing under the saddle within
   x -46..46, v 0..24.7, for at least 25 mm down.
5. **Beside the box:** the box is 273.2 wide (326 over the antenna posts) and the saddle 106; nothing
   of the mount may come forward of v = 0 outside the saddle's own outline. The rear antenna
   posts stand at x = -120.6, +70 and +120.6 (2026-12-21; were -72 and +81), out to v = 27.6.
   The bridge of the one at x = +70 starts at x = 60, 7 mm from the saddle.

## What the post-clamp author may and may not change

May:
- add structure behind the rear wall (v > 30.7) and below the floor plane **behind v = 24.7**;
- thicken the rear wall backward, raise it (keep rule 1), and widen the saddle beyond |x| = 53
  **behind v = 30.7** only (rule 5);
- merge the saddle with the clamp into one print, as long as it still prints floor-down (the leaf
  and its legs stand on the bed inside the floor hole, 0.6 to 0.7 mm from the hole's edges: that
  gap must reach the bed).

May not (change `mount_interface.scad` together with the box author instead):
- move or resize the tongues, leaf, window, cheeks' front faces, floor top or arms' top faces;
- fill the floor hole or the finger notch, or the 4.6 mm behind the leaf;
- print the saddle in any other orientation (the leaf must bend in the layer plane; printed on
  its side it would bend across layers, which the strain figures do not allow).

## How to include it

```openscad
use <../base_station/mount_saddle.scad>     // modules only
saddle();                                   // v = y: rear face at y = 30.7, floor z = -16..0
```

or, to read the numbers as well (`v_back`, `sd_w`, `sd_tf`, `rw_top`, ...):

```openscad
coupon = false;
include <../base_station/mount_interface.scad>
saddle();
```

`saddle(back_y)` moves it to a box whose back wall outer face is at y = back_y.
Test piece for the coupon: `openscad -D coupon=true -D 'part="saddle_print"' mount_saddle.scad`
(exported by `probe_base_station.py` as `base_station_saddle_test_print.stl`).

## Calculated capacities (asserted in `mount_interface.scad`, echoed on every build)

| Load (all with the 5 kg box at v = -130 and the 17.5 N mast at v = -715; the 16.5 N mast at -660 from 2026-12-15 until its lower tube grew 3 in on 2026-12-21; before that, the 1 kg box at -60 and the mast at -560) | Path | Figure | Margin |
|---|---|---|---|
| Uplift | lug top under the window bridge, leaf to its legs | 576 N (lug root 576, lintel 759, leaf ends 973) | - |
| Dead load alone | the box tips forward about the arm tips; the leaf holds its back down | latch 127 N | 4.5 on 576 N |
| (a) + 100 N straight down at the box centre | all vertical load and the latch pull taken at the arm tips | arms 11.8 MPa along the layers | 3.4 on 40 MPa |
| (b) + 100 N straight out at z = 50 (the lid top until 2026-12-15) | the latch takes the moment, the tongues take the 100 N | latch 175 N; tongue roots 1.3 MPa across layers | 3.3 on 576 N; about 9 on 12 MPa |
| (b) at the current lid top (z = 113.75), echoed by the enclosure, not asserted | as (b) | latch 236 N | **2.44** on 576 N, under the rule of 3 |
| Sideways, fore-aft | tongues in the pockets, plate on the cheeks | captured within 0.45 mm (probes) | - |
| Leaf bowing 2.3 mm to latch or release | bends in the layer plane | strain 0.83 % (limit 1.5 %), modeled push 12.1 N (limit 15 N) | - |

Not in the model: the mast's 70 mm sideways offset (it rolls the box about its left arm), the
power box's offset the other way, wind on the mast and antenna (calculated for the dock only,
below), impact, creep under the sustained mast load, and the collar's own grip and tilt on the
post.

## The mast dock and what it puts into the box (2026-12-04)

The mast no longer hangs on two 12 x 6 mm lugs on the hinge face. Its lower tube carries an 89 mm
hooked rail that slides into a channel under the box floor; a thumb latch on the tube's top -x
edge snaps into a pocket under the box's front-left corner. The matching T-slot has two 4.8 mm
retaining lips; the standard base's interior pad provides a 4 mm roof and 5 mm side and end walls.
The flat-floor base retains both lips and the roof without a raised pad. README *Dock* describes
the geometry and fit checks.

Standard-base calculation, not a physical load test (`base_station_mast.scad`, echoed as
`DOCKLOADS`, `DOCK`, `OLDDOCK`): a
35 m/s gust (Cd 2.0 on tubes, elbow and hat; 1.2 on an assumed 70 x 25 mm antenna) plus the 17.5 N
dead load at 715 mm (16.5 N at 660 mm until the mast's lower tube grew 3 in on 2026-12-21; 560 mm
on the 117 mm deep box). The allowables are the ones used here.

| Dock load | Demand | Old lugs: capacity, margin | Rail dock: capacity, margin |
|---|---|---|---|
| Yaw (side gust on the riser, about z) | 48.2 N m | 14.1 N m, **0.29** | 126.7 N m, 2.63 |
| Side force and roll | 92.6 N, 6.6 N m | 13.8 N m roll, 1.49 | 38.4 N/mm hook line, 82.9 N m roll, 6.04 |
| Fore-aft pitch, dead + wind | 16.6 N m (8.7 dead) | 45.2 N m, 2.72 | 101.4 N m, 6.09 |
| Pull-off | 39.7 N | 113 N, 2.84 | 192 N, 4.84 |

The old lugs' yaw margin reaches 1 at about 19 m/s; the rail's at about 57 m/s. The build asserts
every rail-dock margin is at least 2.

**Not checked:** the flat-floor base, bolted tube joints, box-to-clamp interface and clamp grip on
the post under the same gust. The table stops at the standard dock; the 100 N cases do not cover a
41 N m yaw or pitch from wind high on the riser. Take the mast down ahead of high winds.

The coupon's test saddle has **no arms**: its tongues alone carry about 2.1 N m. It is a fit and
latch test, not a load test.

## Decided differently from the first sketch, and why

- **Pocket 8 mm deep (first 5, then 6).** With 5 the tongues (4.1 thick) went over their
  across-layer limit under the 100 N outward pull. The 2026-11-27 strengthening took them from 5.1
  to 7.1 mm: the tongues' section modulus is 2.6 times what it was.
- **Mast dead load in every case (2026-11-27).** The mast tips the box forward about the arm tips,
  so longer and thicker arms both help: they lower the latch pull and carry it. The leaf is thicker
  (1.6 mm) and also longer and taller: the 90 mm span keeps its strain down (0.86 %), and the
  15.5 mm bridge carries the uplift.
- **Shelf arms.** A 24 mm tall hanger cannot carry 110 N at 60 mm by itself: the tongues would see
  about 36 MPa across layers and the 3 mm plate about 66 MPa. The arms turn that moment into plain
  bearing under the box floor.
- **Release from below, not by a tall tab behind the lid.** A thin leaf twists far more easily than
  it bows: by calculation a tab pushed 40 mm above the leaf would rotate the leaf and move the
  window edge the wrong way. Pushing the leaf's own bottom strip moves the edge about 90 % as far
  as the finger.
- **Leaf on two legs.** A leaf anchored rigidly at both ends has to stretch to bow (about 20 N
  extra and 0.3 % more strain); 7 mm legs let its ends move inward. The strain figure above still
  assumes rigid ends, so it is the upper bound.
- **Lug 12 mm wide, not 16,** so the bridge over the window is 13.5 mm.

## Probes (`python3 probe_base_station.py`)

- hanger stub and both saddles: mesh gate (`../mounts/check_mesh.py`) and island check in their
  print poses;
- insertion: the stub dropped 30 mm in 0.5 mm steps touches nothing on a saddle without its leaf,
  and a stub without its lug touches nothing on the whole saddle (so the only contact on the way
  down is lug against leaf);
- seated: clear; moved 0.6 mm in +x, -x, +y, -y: solid contact; moved 0.6 mm up: contact with the
  leaf, and no contact when the leaf is removed (so the leaf is what holds it down).
- The bolt-only mast's printed parts are 16.4 N at 695 mm ahead of the back wall (15.6 N at
  650 mm until its lower tube grew 3 in on 2026-12-21; 548 mm on the 117 mm deep box; CAD volume,
  solid PETG at 1.27 g/cm³). This excludes the antenna, cable and fasteners. Compare the complete
  assembly with the 17.5 N at 715 mm mast load used in `mount_interface.scad`, which leaves about
  1 N for them, counted at the riser.
- The loaded box on its hanger is 4.42 kg at 114 mm ahead of the back wall (2026-12-21), 1.57 kg
  of it assumed hardware; the probe fails if it exceeds the 5 kg at 130 mm used in
  `mount_interface.scad`.

## Check on the test pieces before printing the box

1. The leaf is free of the floor all the way round (slide a 0.4 mm feeler or a sheet of card
   between leaf and floor at the bed side). If elephant's foot has welded it, free it with a blade.
2. The coupon drops on and clicks with a light push; it will not lift; pushing the leaf releases it.
3. If the leaf will not snap over the lug, the 13.5 mm bridge has sagged: file the lug's top.
4. No rattle you object to: the play is 0.45 mm sideways and fore-aft, 0.5 mm up.
