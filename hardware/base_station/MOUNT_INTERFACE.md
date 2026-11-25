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
  one fingertip (through the notch in the saddle floor, travel 2.3 mm, at most about 5 N) and lift
  the box 25 mm.

## Coordinates

x across the back wall, 0 = box centre. **v = distance behind the back wall's outer face**
(box y minus `Do`; `Do` = 117 for the box, 79 for the coupon). z = box z: 0 is the underside of
the box floor (the print bed for the base). All mm. Values for the box; the coupon's short hanger
differs only where noted.

### Box half (prints with the base, floor down; pure z-extrusions, lug lead-in 50 degrees)

| Feature | x | v | z |
|---|---|---|---|
| Hanger plate (80 x 3; coupon 44 x 3) | -40..40 (coupon -22..22) | 6..9 | 0..24 |
| Webs, 3 mm | -40..-37, -1.5..1.5, 37..40 (coupon -22..-19, -1.5..1.5, 19..22) | 0..6 | 0..24 |
| Pockets, open top and bottom | -37..-1.5 and 1.5..37 (coupon 19) | 0..6 | 0..24 |
| Lug, flat top | -6..6 | 9..11.5 | 0..6, lead-in below z = 3.0 |

### Mount half: `saddle()` (prints floor down as it stands, no supports)

| Feature | x | v | z |
|---|---|---|---|
| Floor (top = box floor underside) | -43..43 (test piece -41..41) | -4..21.7 | -6..0 |
| Shelf arms (box only) | -34..-6 and 26..41 | -62..-4 | -6..0 |
| Tongues, 1 mm chamfer round the top | 10..36.55 each side (coupon 10..18.55) | 0.45..5.55 | 0..20 |
| Spring leaf, 1.2 thick, stands on the bed in the floor hole | -35..35 | 9.5..10.7 | -6..16 |
| Leaf legs to the rear wall | 33.8..35 each side | 9.5..17.7 | -6..16 |
| Window in the leaf; its top edge is a 13.5 mm bridge | -6.75..6.75 | through | -0.6..6.5 |
| Floor hole (leaf room, drain) | -35.7..35.7 | 8.9..17.7 | through |
| Finger notch (push the leaf here; drains the pockets' inner ends) | -9..9 | 0.6..9.5 | through |
| Drain slot at each pocket's outer end, into the floor hole | 32.55..36.75 each side (coupon 14.55..18.75) | 5.6..8.9 | through |
| Cheeks: rigid rear stops for the plate | 35.7..43 each side | 9.3..17.7 | -6..22 |
| Rear wall: **the post clamp builds on this** | -43..43 | 17.7..21.7 | -6..22 |

### Clearances (box seated)

| Between | Gap |
|---|---|
| Tongue and pocket, each face in x and v | 0.45 |
| Plate rear face and leaf | 0.5 |
| Plate rear face and cheeks | 0.3 |
| Lug top and the window's top edge | 0.5 |
| Lug inside the window | 2.0 of its 2.5 (it pokes right through the 1.2 leaf) |
| Room behind the leaf | 7 (it needs 2.3) |

## Keep-out: what the mount must leave free

1. **Drop path.** The box comes straight down from 30 mm above its seat. Above z = 22 (the rear
   wall top) nothing of the mount may come forward of **v = 12.5**; that covers the lug (v 11.5)
   and the lid's back skirt.
2. **Lid skirt.** The lid's back skirt hangs behind the back wall from z = 32.5 to 50, out to
   v = 5.0 (box) or 5.7 (coupon), plus 0.7 hinge play. The lid opens upward and FORWARD (hinge on
   the front edge), so closed is its rearmost position: rule 1 covers its swing.
3. **Under the box floor** (v < -4): only the two shelf arms, in the x ranges above. The power gland
   (x = 10, v = -18.5, 27 mm keep-out) and the RTK jack (x = -45, v = -13.5) hang below the floor,
   with their cables. The antenna post shafts (|x| > 104) must stay open below.
4. **Finger and drain openings.** The floor hole and the finger notch must stay open from below:
   that is where the finger goes and where water leaves. Nothing under the saddle within
   x -36..36, v 0..18, for at least 25 mm down.
5. **Beside the box:** the box is 197 wide (248 over the antenna posts) and the saddle 86; nothing
   of the mount may come forward of v = 0 outside the saddle's own outline.

## What the post-clamp author may and may not change

May:
- add any structure behind the rear wall (v > 21.7) and below the floor plane **behind v = 18**;
- thicken the rear wall backward, raise it (keep rule 1), and widen the saddle beyond |x| = 43;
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
saddle();                                   // v = y: rear face at y = 21.7, floor z = -6..0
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

| Load | Path | Figure | Margin |
|---|---|---|---|
| Uplift | lug top under the window bridge, leaf to its legs | 214 N (bridge as a beam 214, leaf ends in shear 422, lug root 576) | 2.1 on the 100 N asked for |
| 1 kg box + 100 N straight down at the box centre (60 mm out) | the arms reach 62 mm, past the centre: bearing on the arms | arm bending 25.5 MPa along the layers | 1.57 on 40 MPa |
| 1 kg box + 100 N straight out at the lid top (z = 50) | box tips about the arm tips; the leaf holds the back down, the tongues take the 100 N | leaf 69 N; tongue roots 8.3 MPa across layers | 3.1 on 214 N; 1.45 on 12 MPa |
| Sideways, fore-aft | tongues in the pockets, plate on the cheeks | captured within 0.45 mm (probes) | - |
| Leaf bowing 2.3 mm to latch or release | bends in the layer plane | strain 1.26 % (limit 1.5 %), push at most 5.2 N | - |

The coupon's test saddle has **no arms**: its tongues alone carry about 0.9 N m. It is a fit and
latch test, not a load test.

## Decided differently from the first sketch, and why

- **Pocket 6 mm deep, not 5.** With 5 the tongues (4.1 thick) went over their across-layer limit
  under the 100 N outward pull; 5.1 mm tongues have 1.45 in hand.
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

## Check on the test pieces before printing the box

1. The leaf is free of the floor all the way round (slide a 0.4 mm feeler or a sheet of card
   between leaf and floor at the bed side). If elephant's foot has welded it, free it with a blade.
2. The coupon drops on and clicks with a light push; it will not lift; pushing the leaf releases it.
3. If the leaf will not snap over the lug, the 13.5 mm bridge has sagged: file the lug's top.
4. No rattle you object to: the play is 0.45 mm sideways and fore-aft, 0.5 mm up.
