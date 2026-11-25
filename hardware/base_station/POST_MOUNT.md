# Post clamp for the base-station box (`post_mount.scad`)

**Not physically validated. Nothing here has been printed. Every check is geometric (meshes, CSG,
sweeps) and every load figure is beam theory with assumed PETG properties.** Print the coupon first.

Owner, 2026-11-23: the box must attach to a square post "between 3.5 inches to 7 inches squared,
securly and robustly", and "no screws, bolts, or tools should be required". Concept chosen by the
owner: *corner clamp* - a rigid square frame with a swing-open back and one diagonal push bar.

## 2026-11-24 coarse-print release revision

Designed for the owner's **1.0 mm nozzle and 0.5 mm layer height**, in PETG without supports.
The 0.4 mm-era joints and fine teeth were too easy to fuse. This revision uses **1.2 mm hinge
and lever gaps**, a 4 mm rack pitch with >=1.2 mm root spacing, wider lock/slot clearances,
and a retained coarse gate hinge. The frame still fits 86–181 mm square posts and the original
box saddle. The 30 mm clamp height is unchanged. **This revision has not been physically printed.**

## What it is

One print job, four captive pieces, no fasteners, no tools:

| Piece | What it does |
|---|---|
| **Frame** | Square hoop round the post, opening 190 x 190 mm, 30 mm tall. Front bar and left arm are 20 mm thick and carry grip ridges: the post sits in their corner. Right arm and gate are 12 mm ties. The box **saddle** (the box author's `mount_interface.scad`) is fused to the front bar. |
| **Gate** | The back bar. Hinged on a vertical pin at the back-left corner, hooks over a finger near the back-right. Opens 96 degrees so the hoop goes round a post that is already standing. |
| **Push bar** | 19.6 x 20 mm bar on the diagonal, through a tunnel in the back-right corner block. Its rigid 90-degree V foot cups the post's free corner. One side is a coarse rack, 4 mm pitch. |
| **Lever** | The project's over-centre lever (`../mounts/pip_rod_joints.scad`), lying flat when open, standing up against the block when closed. Four coarse fins on its lobe drop into the rack. |

Post range: built for 86 to 181 mm (the 89 to 178 mm asked for, plus margin); the bar's own stops
are at 85 and 183 mm.

## Putting it on a post

1. Flip the lever down flat (released). Pull the bar back until the foot is near the corner block.
2. Open the gate: press its free end to the right, toward the corner block, about 1 mm, and swing it
   outward past the small barb. It goes with a light click.
3. Bring the hoop round the post from the front, saddle facing where the box should be, at the height
   you want. Seat the post in the front-left inside corner (the corner diagonally opposite the lever).
4. Swing the gate shut until it clicks behind the barb.
5. Push the bar hard into the post's free corner with one hand and flip the lever up with the other
   until it stands against the block. If the lever stops half-way, the teeth are crest on crest: ease
   the bar a hair and close again. Never force it.
6. Check: pull the bar - it must not move. Lean on the saddle - the hoop must not slide.

The V-shaped teeth pull the bar to the nearest 4 mm step as the lever closes. If you want it tight,
push the bar hard while closing so it takes the step toward the post.

## Taking it off

Lever down, pull the bar back, open the gate (step 2), lift the hoop away.

## Hanging and removing the box (from `MOUNT_INTERFACE.md`)

- **Hang:** lower the box straight down so the two tongues enter the two pockets on its back. The
  latch leaf clicks over the lug.
- **Remove:** reach under the back of the box, push the leaf's bottom strip toward the post with one
  fingertip (about 2 mm), lift the box 25 mm.
- The lever is at the far corner, 200 mm or more from the box: it can be worked with the box on.

Box position: the saddle is centred for a mid-size (133.5 mm) post, at x = 66.75 mm from the seat
corner. On a 3.5 in post the box centre is **22 mm to the right** of the post centre, on a 7 in post
**22 mm to the left**.

## Printing

PETG, **1.0 mm nozzle, 0.5 mm layers**, no supports, no brim across the 1.2 mm moving gaps.
Use at least 4 walls and 40 % infill (the stress figures assume solid sections).

1. **Coupon first:** `post_mount_coupon_print.stl` (208.6 x 92 x 30 mm, 5 bodies). It carries the real
   corner block, lever, jaw and a short rack bar, and the real hinge and hook on a short gate. Check:
   - the lever breaks free and turns; closed, the bar cannot be pushed either way; open, it slides;
   - the lever closes with a firm click every 4 mm of bar travel and stays closed;
   - the 4 mm fins and rack grooves are clean (no stringing bridging the grooves);
   - the gate breaks free at the hinge, swings 96 degrees, and has no more than about 1 mm of lift;
   - the hook clicks over its barb. On the coupon the click is stiffer than on the real hoop (the
     real spring is the 190 mm right arm).
2. **Then the clamp:** `post_mount_print.stl`, as exported: flat, underside on the bed, **300.1 x 339.4 x
   30 mm** on the 400 x 400 bed, 4 bodies, about 584 cm3 (0.74 kg) if printed solid.

Rain: every cavity is open at the bottom (tunnel, lever window, jaw slot, hinge bore, saddle floor
hole); nothing forms a cup.

## Where this differs from the brief, and why

| Brief | Built | Why |
|---|---|---|
| Reuse the pushrod's tooth/rack lock | The library's lever, cheeks, D-pins and window are used **unmodified**, in their proven print pose. The single arc tooth is replaced by nine V-fins on the lobe meshing a 2 mm V-rack. | The pushrod tooth swings in a plane that contains the rod, so the rod must stand upright on the bed, and its pitch is 12 mm. Here the bar lies flat. Fins are slices normal to the pivot: they swing into straight vertical grooves, and a load along the bar is parallel to the pivot, so it cannot turn the lever. |
| Reuse the library's jaw | One z-extruded tongue (22 x 2.8 x 30 mm) with a crowned pad, same idea, own geometry. | The library jaw's V roof starts in mid-air: `islands()` finds one start at z = 32.74 in `../mounts/pushrod_rack_coupon.stl`. This export has to pass that check. |
| Lever take-up seats any post firmly | Rigid V foot; the bar locks on 2 mm steps. No spring in the foot. | The box's own weight puts 33 to 91 N on the foot; a spring soft enough to give 2 mm would bottom out. A rigid foot is one mechanism fewer. Cost: up to one tooth of slack if closed carelessly (see droop). |
| Gate cannot open while tightened | Arranged: the hook sits 9 mm outside the gate's centre line, so tension turns the gate shut, and the barb is a 1 mm undercut. | - |
| Simple detent on the gate | The same barb (0.8 mm): the gate end must be eased 0.8 mm sideways to pass it (probe): 0.4 mm of hinge play plus 0.4 mm of spring in the slim right arm (3.8 N/mm, about 1.5 N). | No extra part or flexure tab. Light by design; if it proves too light on the coupon, raise `pm_barb`. |
| Tail "up to 5 inches" | **170 mm (6.7 in) behind the hoop's outer corner at a 7 in post**; 136 mm of it beyond the lock block. | The travel alone is 134 mm; the lock has to sit outside the corner, where the block's side faces are free for the lever and the jaw. |
| Bars 16 thick | Seat bars 20, ties 12. | At 16 the seat bars pass 5 MPa on a 3.5 in post. |
| Saddle 14 mm deep | 21.7 mm (`v_back`). | The box author's interface. |

## Engineering numbers (asserted in `post_mount.scad`, echoed on every build)

Assumed: PETG E = 2000 MPa; long-term stress ceiling 5 MPa; across-layer shear 8 MPa; 1 kg box,
centre 60 mm in front of its back wall, i.e. 101.7 mm in front of the seat face.

**Zero preload.** Suppose all clamp force has crept away. The hoop still surrounds the post, the
bar still cannot back off (teeth), and the box's weight tilts the hoop until its front-bottom edge
and the foot's top edge bind on the post. It holds if the friction coefficient is at least
h / (2 d), d = distance of the total load from the post centre:

| Post | Box weight only | Plus the clamp, printed solid (0.72 kg) | Plus the clamp at 40 % infill (0.43 kg) |
|---|---|---|---|
| 3.5 in (89 mm) | 0.10 | **0.23** | 0.17 |
| 7 in (178 mm) | 0.08 | 0.14 | 0.12 |

The clamp's centre of mass (measured on the STL by the probe) is 94 mm behind the seat face on a
3.5 in post and 106 mm on a 7 in post: behind a small post, so its weight pulls the other way and a
heavy print needs more friction. On bare or painted wood (0.3 to 0.5) this is comfortable; **on a
smooth vinyl sleeve over a 3.5 in post it is marginal** - keep the bar tight and do not print solid.

Foot force from the box's weight alone, sustained: 33 to 62 N (3.5 in), 33 to 91 N (7 in); the push
bar then carries up to 1.4 times that (88 N and 129 N) along its length.

**Droop.** Worst case slack on the diagonal is one tooth plus backlash, 2.6 mm = 1.84 mm at each
face, over the 30 mm contact height: **3.5 degrees**. Closed as instructed (bar pushed hard) the
slack is under half a tooth: about 2 degrees. A taller hoop would droop less but need more friction.

**Members at 100 N push force** (treated as long-term):

| Member | Stress | Deflection / note |
|---|---|---|
| Seat bars (front, left), cantilever from the post's edge | 3.8 MPa at 89 mm, 2.0 at 140, 0.6 at 178 | 0.72 mm at 89 mm. **This gives first:** 5 MPa at about 130 N. |
| Tie bars (right arm, gate) | 0.2 MPa tension | right arm 3.8 N/mm sideways (the gate detent's spring) |
| Push bar | 0.28 MPa | buckling at 2.2 kN (136 mm free, fixed-free) |
| Tunnel roof leg (the hoop's only tie across the bar) | 0.3 MPa across layers | corbel springs at the load height |
| Hinge socket lip beside the neck | 2.9 MPa, in the layer plane | holds 1.5 x the gate tension |
| Hook finger and the gate's strap | 2.2 MPa, in the layer plane | bearing face 10 mm outside the gate's centre line |
| Fins | shear 1.15 MPa, bending 1.97 MPa across layers (0.10 % strain) | bearing 2.6 MPa |

**Lock.** Holds by shape, not friction: nine fins in nine grooves, load parallel to the lever's
pivot. **Tooth capacity 436 N at 5 MPa (long-term), about 700 N at 8 MPa across-layer shear.** The
jaw's 37 N preload alone keeps the 30-degree flanks seated up to 64 N along the bar; above that the
bar moves 0.4 mm sideways onto the rigid far walls and the fins stay 0.6 mm deep.

**Flexing parts.** Jaw tongue (bends in the layer plane): 1.04 % closed, 1.48 % while the lobe's
corner passes; limit 1.5 %. Lever: rigid. Fins (across layers): 0.10 %; limit 0.6 %. Saddle leaf:
the box author's figure, 1.26 %.

## Dimensions that are assumptions

- Opening 190 mm, so a true 7 in post has 6 mm a side for the foot's 6 mm wings plus ridges. A post
  over 181 mm will not fit.
- Posts are taken as square with sharp corners. A rounded or chamfered corner seats deeper in the V.
- All print-in-place gaps 0.4 mm; hinge V-ridge 1.5 mm at 50 degrees; tooth pitch 2.0 mm, depth
  1.0 mm, 30-degree flanks; grip ridges 0.8 mm high, 3 mm apart.
- Grip ridges: the underside must be 45 degrees to print, so the sharp edge points down-and-in. That
  is the best a support-free ridge can do against sliding down; it is not a barb.
- Lever arm 36 mm: closing force at its tip about 12 N by calculation.
- Friction, creep, UV and fatigue of PETG are not modelled. The 5 MPa ceiling is a rule of thumb.
- Box weight 1 kg and its centre 60 mm out are the brief's figures, not measurements.

## Checks (`python3 probe_post_mount.py`, exit 1 on any failure)

Mesh gate, print-in-place gate and island check on both STLs; ghost posts 86 / 89 / 140 / 178 /
181; bar travel in 1 mm steps and both end stops; gate swing and hook detent; lever swing; lock CSG
probes on whole teeth, 0.3 mm off and half a tooth off; box clearance and the interface keep-outs;
frame-equals-saddle in front of the front bar. Lines marked NEG are negative controls: states that
must be caught (bar two teeth too deep in a 140 mm post, bar past either stop, lever closed half a
tooth off, gate swung without easing, a point in the lid's drop path).

## Test on the coupon before trusting the clamp

1. Do the fins and the rack come out clean at 2 mm pitch, and does the lever close on every step?
2. Does the jaw tongue spring back after the lever has been closed for a day in the sun?
3. Does the vertical hinge break free, and how much does the gate lift (the V-ridge)?
4. Does the hook's barb click, and can you open it with one hand?
5. Clamp the coupon bar and pull: it must take a firm hand pull (100 N is about 10 kg) without the
   lever moving.
