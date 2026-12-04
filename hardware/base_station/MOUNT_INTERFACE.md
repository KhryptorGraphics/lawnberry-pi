# Base-station box to post mount: the tool-less interface

Owner, 2026-11-23: the box must attach to a square post (3.5 to 7 inches) "securly and robustly",
and "no screws, bolts, or tools should be required to attach and detach".

This file is the contract between the box (`base_station_enclosure.scad`) and the post clamp
(`post_mount.scad`, another author). **Both halves are built from one file, `mount_interface.scad`**
(numbers, strength asserts and the `saddle()` module), so they cannot drift apart.

**Nothing here has been printed.** Every load figure is a calculation with assumed PETG strengths
(40 MPa along the layers, 12 MPa in tension and 8 MPa in shear across them, E = 1900 MPa).

## How it works

- The box has a **hanger plate** standing off its back wall on three webs, and a **lug** on the
  plate's rear face.
- The mount presents a **saddle**: a floor, two **tongues**, a **spring leaf** with a window, and
  two **shelf arms** that reach forward under the box floor.
- **Hang:** lower the box straight down so the two tongues enter the two pockets between the plate
  and the back wall. The lug pushes the leaf back, then the leaf springs forward over the lug: click.
- **Remove:** reach under the back of the box, push the leaf's bottom strip toward the post with
  one fingertip (through the notch in the saddle floor, travel 2.3 mm, at most about 10 N) and lift
  the box 25 mm.

## 2026-11-27: strengthened on both sides

Owner: "the connection between the enclosure and the post clamp must be significantly strengthened
on both sides". The interface had been sized for a 1 kg box plus 100 N. The GNSS mast added since
then hangs about 1.6 kg off the box front, 543 mm ahead of the back wall (its CAD volume and
centroid), and tips the box forward about the shelf-arm tips. Under the same load model the old
interface fails with the mast fitted: the arms reach 52.8 MPa against PETG's 40 MPa along the
layers. Both halves grew, and the mast's dead load is now part of every asserted case.

| | Before | Now |
|---|---|---|
| Box hanger | 80 wide, 3 mm plate on three 3 mm webs, pockets 6 deep | 100 wide (coupon 50), 5 mm plate on three 4 mm webs, pockets 8 deep; inside, the 3 mm floor-tied backer and the web tie stay |
| Saddle tongues | 5.1 x 26.6 mm each | 7.1 x 35.6 mm each |
| Latch leaf | 1.2 x 70 mm, top at z = 16 | 1.6 x 90 mm, top at z = 22: the bridge over the window is 15.5 mm tall, not 9.5 |
| Floor and shelf arms | 6 mm thick; arms 43 mm total width, reaching 62 mm | 10 mm thick; arms 54 mm total width, reaching 85 mm |
| Saddle rear wall / clamp backing | 4 mm; saddle 86 wide | 6 mm; saddle 106 wide (backing overlaps the rear wall by 5.4 mm) |

Calculated, 1 kg box plus the 16.5 N mast at 560 mm (550 until the 2026-12-04 rail dock moved the
mast's centroid forward), plus the accidental 100 N cases below (assumed PETG strengths; nothing
measured):

| Path | Before (with the mast) | Now |
|---|---|---|
| Latch: uplift capacity / worst pull | 214 N / 180 N: margin 1.19 | 576 N / 127 N: margin 4.5 |
| Shelf arms, along the layers | 52.8 MPa of 40: fails | 16 MPa of 40: margin 2.5 |
| Tongues, across the layers | 8.3 MPa of 12: margin 1.45 | 3.2 MPa of 12: margin 3.8 |
| Leaf strain while it bows over the lug | 1.26 % | 0.86 % |

The asserts now require margins of 2 (arms), 3 (latch) and 3 (tongues) with the mast fitted.
`probe_base_station.py` exports the installed mast and fails if its weight or centroid exceeds
the 16.5 N at 560 mm the mount is sized for. **The halves do not mix:** print the new box base and
the new clamp front half (with its saddle) together; the clamp's rear half is unchanged.

## Coordinates

x across the back wall, 0 = box centre. **v = distance behind the back wall's outer face**
(box y minus `Do`; `Do` = 117 for the box, 79 for the coupon). z = box z: 0 is the underside of
the box floor (the print bed for the base). All mm. Values for the box; the coupon's short hanger
differs only where noted.

### Box half (prints with the base, floor down; pure z-extrusions, lug lead-in 50 degrees)

| Feature | x | v | z |
|---|---|---|---|
| Hanger plate (100 x 5; coupon 50 x 5) | -50..50 (coupon -25..25) | 8..13 | 0..26 (the top 2 mm is the web tie's cap) |
| Webs, 4 mm | -50..-46, -2..2, 46..50 (coupon -25..-21, -2..2, 21..25) | 0..8 | 0..24 |
| Pockets (open below, capped above the tongue tips) | -46..-2 and 2..46 (coupon 21) | 0..8 at the tongues | 0..19.8 at the faces; 45-degree tie ramps clear the chamfered tongue tips by 1.25 |
| Lug, flat top | -6..6 | 13..15.5 | 0..6, lead-in below z = 3.0 |

Inside the box, a 3 mm backer (108 wide; coupon 58) tied to the floor takes the 3.5 mm rear wall
to 6.5 mm behind the hanger, with relief round the power gland.

### Mount half: `saddle()` (prints floor down as it stands, no supports)

| Feature | x | v | z |
|---|---|---|---|
| Floor (top = box floor underside) | -53..53 (test piece -51..51) | -4..28.1 | -10..0 |
| Shelf arms (box only) | -36..-6 and 26..50 | -85..-4 | -10..0 |
| Tongues, 1 mm chamfer round the top | 10..45.55 each side (coupon 10..20.55) | 0.45..7.55 | 0..20 |
| Spring leaf, 1.6 thick, stands on the bed in the floor hole | -45..45 | 13.5..15.1 | -10..22 |
| Leaf legs to the rear wall | 43.4..45 each side | 13.5..22.6 | -10..22 |
| Window in the leaf; its top edge is a 13.5 mm bridge | -6.75..6.75 | through | -0.6..6.5 |
| Floor hole (leaf room, drain) | -45.7..45.7 | 12.9..22.1 | through |
| Finger notch (push the leaf here; drains the pockets' inner ends) | -9..9 | 0.6..13.5 | through |
| Drain slot at each pocket's outer end, into the floor hole | 41.55..45.75 each side (coupon 16.55..20.75) | 7.6..12.9 | through |
| Cheeks: rigid rear stops for the plate | 45.7..53 each side | 13.3..22.1 | -10..22 |
| Rear wall: **the post clamp builds on this** | -53..53 | 22.1..28.1 | -10..22 |

### Clearances (box seated)

| Between | Gap |
|---|---|
| Tongue and pocket, each face in x and v | 0.45 |
| Plate rear face and leaf | 0.5 |
| Plate rear face and cheeks | 0.3 |
| Lug top and the window's top edge | 0.5 |
| Lug inside the window | 2.0 of its 2.5 (it pokes right through the 1.6 leaf) |
| Room behind the leaf | 7 (it needs 2.3) |

## Keep-out: what the mount must leave free

1. **Drop path.** The box comes straight down from 30 mm above its seat. Above z = 22 (the rear
   wall top) nothing of the mount may come forward of **v = 16.5**; that covers the lug (v 15.5)
   and the lid's back skirt.
2. **Lid skirt.** The lid's back skirt hangs behind the back wall from z = 32.5 to 50, out to
   v = 5.0 (box) or 5.7 (coupon), plus 0.7 hinge play. The lid opens upward and FORWARD (hinge on
   the front edge), so closed is its rearmost position: rule 1 covers its swing.
3. **Under the box floor** (v < -4): only the two shelf arms, in the x ranges above. The power gland
   (x = 10, v = -18.5, 27 mm keep-out) and the RTK jack (x = -45, v = -13.5) hang below the floor,
   with their cables. The mast's lower tube (x -95..-45, z -25..0) runs under the floor from
   v = -13.5 forward; since 2026-12-04 its 89 mm dock rail rides in a channel under the floor at
   x -71..-56, from the front face 90 mm back (see the next section). The antenna post shafts
   (|x| > 104) must stay open below.
4. **Finger and drain openings.** The floor hole and the finger notch must stay open from below:
   that is where the finger goes and where water leaves. Nothing under the saddle within
   x -46..46, v 0..22.1, for at least 25 mm down.
5. **Beside the box:** the box is 197 wide (248 over the antenna posts) and the saddle 106; nothing
   of the mount may come forward of v = 0 outside the saddle's own outline. The rear antenna
   posts' root gussets start at |x| = 56 (x = -72 and +81, out to v = 27.6), 3 mm from the saddle.

## What the post-clamp author may and may not change

May:
- add any structure behind the rear wall (v > 28.1) and below the floor plane **behind v = 22.1**;
- thicken the rear wall backward, raise it (keep rule 1), and widen the saddle beyond |x| = 53
  **behind v = 28.1** only (rule 5);
- merge the saddle with the clamp into one print, as long as it still prints floor-down (the leaf
  and its legs stand on the bed inside the floor hole, 0.6 to 0.7 mm from the hole's edges: that
  gap must reach the bed).

May not (change `mount_interface.scad` together with the box author instead):
- move or resize the tongues, leaf, window, cheeks' front faces, floor top or arms' top faces;
- fill the floor hole or the finger notch, or the 7 mm behind the leaf;
- print the saddle in any other orientation (the leaf must bend in the layer plane; printed on
  its side it would bend across layers, which the strain figures do not allow).

## How to include it

```openscad
use <../base_station/mount_saddle.scad>     // modules only
saddle();                                   // v = y: rear face at y = 28.1, floor z = -10..0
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

| Load (all with the 1 kg box at v = -60 and the 16.5 N mast at v = -560) | Path | Figure | Margin |
|---|---|---|---|
| Uplift | lug top under the window bridge, leaf to its legs | 576 N (lug root 576, lintel 759, leaf ends 819) | - |
| Dead load alone | the box tips forward about the arm tips; the leaf holds its back down | latch 77 N | 7.5 on 576 N |
| (a) + 100 N straight down at the box centre | all vertical load and the latch pull taken at the arm tips | arms 16 MPa along the layers | 2.5 on 40 MPa |
| (b) + 100 N straight out at the lid top (z = 50) | the latch takes the moment, the tongues take the 100 N | latch 127 N; tongue roots 3.2 MPa across layers | 4.5 on 576 N; 3.8 on 12 MPa |
| Sideways, fore-aft | tongues in the pockets, plate on the cheeks | captured within 0.45 mm (probes) | - |
| Leaf bowing 2.3 mm to latch or release | bends in the layer plane | strain 0.86 % (limit 1.5 %), push at most 9.8 N | - |

Not in the model: the mast's 70 mm sideways offset (it rolls the box about its left arm), wind on
the mast and antenna (calculated for the dock only, below), impact, creep under the sustained mast load, and the collar's own grip and
tilt on the post.

## The mast dock and what it puts into the box (2026-12-04)

The mast no longer hangs on two 12 x 6 mm lugs on the hinge face. Its lower tube carries an 89 mm
hooked rail that slides into a channel under the box floor; a thumb latch on the tube's top -x
edge snaps into a pocket under the box's front-left corner. The channel's roof is a floor pad
inside the box; the hanger, backer, saddle and arms are unchanged. README *Dock* describes the
geometry and the gates.

Calculated, not tested (`base_station_mast.scad`, echoed as `DOCKLOADS`, `DOCK`, `OLDDOCK`): a
35 m/s gust (Cd 2.0 on tubes, elbow and hat; 1.2 on an assumed 70 x 25 mm antenna) plus the 16.5 N
dead load at 560 mm. The allowables are the ones used here.

| Dock load | Demand | Old lugs: capacity, margin | Rail dock: capacity, margin |
|---|---|---|---|
| Yaw (side gust on the riser, about z) | 41.4 N m | 14.1 N m, **0.34** | 126.7 N m, 3.06 |
| Side force and roll | 86.9 N, 6.8 N m | 13.8 N m roll, 1.54 | 19.6 N/mm hook line, 20.9 N m roll, 2.15 |
| Fore-aft pitch, dead + wind | 15.3 N m (7.3 dead) | 45.2 N m, 2.97 | 51.8 N m, 3.39 |
| Pull-off | 39.7 N | 113 N, 2.84 | 192 N, 4.84 |

The old lugs' yaw margin reaches 1 at about 20 m/s; the rail's at about 61 m/s. The build asserts
every rail-dock margin is at least 2.

**Not checked:** the same gust also loads this box-to-clamp interface and the clamp on the post.
The table above stops at the dock; the 100 N cases below do not cover a 41 N m yaw or the
pitch from wind high on the riser. Until that is calculated, take the mast down ahead of high
winds.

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
- the installed mast's weight and centroid (CAD volume, solid PETG at 1.27 g/cm3) stay within the
  16.5 N at 560 mm that `mount_interface.scad` sizes the mount for (CAD: 15.3 N at 550 mm with the
  rail dock).

## Check on the test pieces before printing the box

1. The leaf is free of the floor all the way round (slide a 0.4 mm feeler or a sheet of card
   between leaf and floor at the bed side). If elephant's foot has welded it, free it with a blade.
2. The coupon drops on and clicks with a light push; it will not lift; pushing the leaf releases it.
3. If the leaf will not snap over the lug, the 13.5 mm bridge has sagged: file the lug's top.
4. No rattle you object to: the play is 0.45 mm sideways and fore-aft, 0.5 mm up.
