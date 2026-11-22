# 77603 throttle station — printed parts, assembly and adjustment

**PROTOTYPE — FIT / LOAD / ELECTRICAL VALIDATION REQUIRED.**
**Geometry generated, not physically qualified.** The published STL/3MF files, previews, views,
drawings and `generated_77603/validation.json` are regenerated from the current sources: all 28
catalogued pieces pass the mesh and print-envelope gate (every print-in-place piece also passes
`pip_gate.py`), and all 437 CSG probe runs (132 named checks across the station, rod, electronics
and antenna probe files; linkage probes run for each variant A-E) match their expected result. A
probe proves geometric clearance or material presence at the demonstration pose only. Snap
retention, lock holding force, joint strength and wear, assembly alignment on a real mower, and
the linkage's mechanical behaviour over the lever's real arc remain unverified.

**2026-11-03 simplification.** Every printed pin + keeper + cap set is gone: ONE snap-leg
primitive (`printed_joints.scad`) does all horn and eye retention with two legs that each hold
alone; every rod lock is ONE lever + compliant-jaw primitive (`../pip_rod_joints.scad`) that
stores its grip in elastic bend; the rod's length is continuous (the detented thumbwheel is gone).
The profile had 52 catalogued pieces (28 of them horn-variant pieces); it now has 32 (8 for the
horn variants); prints and quantities in `../PRINT_LIST_77603.md`.

Nothing in this directory is a measured fit for the Toro 77603. The steering geometry it references
is the repository's existing first-article datum, inherited from the 77502 baseline and **not**
verified against a 77603. See `parameters.scad` for every value's evidence class.

## What this directory is

CAD for the right-hand MG995 throttle station and its electronics sidecar. It changes ONE shared
steering datum: `servo_station_raise_mm` in `../enclosure_common.scad` raises **both** steering
servo stations by 228.6 mm (9 in: 4 in on 2026-11-01, 5 in more on 2026-11-05), so the throttle
servo fits below the right one. The legacy
heads keep their joint flange, rib, servo-face land, six slots and rear opening; only the rib's
height changes. The left and right steering pushrods are rebuilt from the same pin estimates
(the lap-bar clamp estimate stays at the measured datum, so each rod now falls about 13.8 degrees
from servo to lap bar). `hitch_arm_layer.scad`'s head rise reads the raised station. The
2026-11-03 revision also gave the steering pushrods the shared compliant-jaw lock
(`../pushrod.scad`, `../pip_rod_joints.scad`; their probes in `../fit_checks.scad`, incl.
`rod_jaw_preload` and `rod_jaw_open_clear`); they keep their positive rack tooth. The default
(legacy) build therefore regenerates the `arm_*`, `pushrod_*` and dependent legacy exports.

Legacy `throttle_servo_mount.scad` is a six-hole large-steering-servo fixture and is **not** the
MG995 interface; it is retained unchanged for that older purpose.

## Include paths

The builder passes no `-I`, so:

- legacy sources are reached as `include <../common.scad>` / `include <../enclosure_common.scad>`;
- sibling files in this directory use a plain `include <name.scad>`.

Never copy a legacy `.scad` in here; that would silently fork the dimensional contract.

## Five linkage variants (no winner selected)

Every variant shares ONE horn cradle and every post-type eye shares ONE clip print, so a kit is at
most two prints (E: three, its bushing being a wear part). Every pin, keeper ring and press cap of
the previous revision is gone (27 horn pieces and the U cap became 8 catalog pieces).

| Variant | Mechanism | Prints (catalog piece) |
| --- | --- | --- |
| A | Snap post on arm 0's roof, right over the horn's 18 mm hole station | `variant_a_carrier` + 1 `eye_snap_clip` |
| B | Snap post on a web pad between arms 0 and 3 (joint radius 21.6 mm), the pad fused into both arm sleeves | `variant_b_carrier` + 1 `eye_snap_clip` |
| C | Continuous-radius shoe (12-30 mm) in a 45-degree dovetail rail, locked by a print-in-place compliant-finger cam | `variant_c_pip` (3 bodies: carrier, shoe, cam) + 1 `eye_snap_clip` |
| D | Truncated 10 mm ball and post captive in a cradle-integral spherical socket | `variant_d_pip` (2 bodies) + 1 `eye_snap_clip` |
| E | Double-shear clevis at r = 30: lower ear on the cradle, upper ear = a pin plate that snaps into two towers; the eye runs on a replaceable bushing | `variant_e_carrier`, `variant_e_pin_plate`, `variant_e_bushing` |

All five share the same mount, rod and throttle-end fitting, so their comparison is meaningful.
**Do not select one before review.**

**The horn cradle (all five).** It sits OVER the retained MG995 X-horn: four closed channels take
the four arms (0.2 mm gap, 2.8 mm roof), so the servo's torque goes into the channel walls in
bearing along each arm instead of shearing index pins. Two snap legs (arms 2 and 3, 1.4 mm thick,
0.6 mm barb reach) hook under the arms; each holds the horn ALONE (`cradle_one_leg_captive`,
`cradle_one_leg_tilt`); insertion strain 1.81 % PETG. The cradle prints bed-down with its bed
1.2 mm under the horn's underside, so legs, barbs and every print-in-place body stand on the bed.
To fit or remove it the horn comes off the servo: press the horn up into the cradle until both
legs click, then refit the factory screw through the hub hole.

**The eye clip (A, B, C, D and the U fitting).** Each eye drops over a snap post (6.2 mm spigot
for the eye's 6.6 mm cut bore, 0.2 mm axial play each side of the 4 mm plate; 4.4 mm neck; flat-
bottomed head) and the flat U clip slides sideways onto the neck above it. A rigid bight wraps the
back of the neck and two 10 mm legs carry hooks that close the front; bight + EITHER hook wraps
more than 180 degrees, so either leg alone holds (`clip_one_leg_captive`, six directions).
Insertion strain 1.98 % (the 2 % PETG working limit). The catch faces are flat, so a pull-off
load cannot cam a leg open. Both legs flex in the bed plane: the strain runs along the extrusion
lines. To remove, spread both hook tips (a fingernail) and slide the clip off.

**Variant C's lock.** The shoe's 1.2 mm fin runs down a throat beside the rail; a cam disc (the
third print-in-place body) turns on a spindle beside it. Its lobe is a compliant arc finger
(1.6 mm, rooted 76 degrees behind its contact) that, closed, pushes the fin 0.6 mm onto the rigid
far wall and is itself bent 1.0 mm: the stored preload, peak strain 1.92 %. The lobe crests
0.3 mm above its closed radius 15 degrees before closed (an over-centre valley) and the pointer
meets a stop 5 degrees after. Pointer back along the rail = OPEN, square to it = LOCKED.
`c_lock_contact` / `c_lock_clear` bound the squeeze (contact at 1.0 mm finger deflection, clear
at 1.1 and 1.25). Holding is friction; no holding force is claimed.

**Variant E.** The pin plate is the upper clevis ear: its 4.6 mm pin goes down through the
bushing (6.4 OD in the eye's 6.6 bore, 0.2 mm running clearance on the pin) into the blind bore
of the lower ear; two snap legs (strain 1.49 %) catch under a lip in each tower, and the
towers' pocket walls locate the plate, so the pin is held at both ends: double shear. Pin plate
and bushing are the replaceable wear parts.

## The throttle pushrod: three prints, seven bodies, continuous length

**The rod length is an illustrative assembly span, not a measured mower dimension.** The modelled
range is **940–1200 mm** with a default of **1066.8 mm**, servo-side pin centre to throttle-side
pin centre. The owner's 40 in / 44 in separations and the 38–41 in / 43–46 in adjustment bands
have **undefined datums**: they are not a rod length, a straight-line stroke or a servo travel.
The source rejects lengths outside the declared range.

**No purchased fasteners and no loose parts.** Every moving part prints in place; every lock is
the shared lock of `../pip_rod_joints.scad`, also used by the steering pushrods.

| Print (catalog piece) | Bodies | Height as printed | Contents |
| --- | --- | --- | --- |
| `rod_segment_lower` | 2 | 336 mm, socket mouth down | servo eye, 30 mm square tube, socket boss A (46 mm), joint lever A |
| `rod_segment_middle` | 2 | 268.3 mm, socket mouth down | 34 mm square spigot A, tube, bar socket B, joint lever B |
| `rod_capture_assembly` | 3 | 380 mm, sleeve mouth down | sliding sleeve (cam boss at its mouth, overtravel lug, integral throttle eye at its far end), 21.2 mm square bar (353 mm: ticks, overtravel groove, joint-B pocket), cam lever |

Chain, servo pin (z 0) toward the throttle pin: servo eye | tube | socket A (mouth z 330) <-
middle section's spigot | tube | socket B (mouth z 564.5) <- the BAR, which runs on inside the
SLEEVE; the sleeve's mouth faces the servo and carries the cam; its far end is the throttle eye.
The bar is fixed to the chain at B, the sleeve slides on it. The fork and its detented
thumbwheel of the previous revision are gone (was four prints, nine bodies).

**The lock (used three times: joint A, joint B, the length cam).** A rigid lever 12 mm wide turns
90 degrees on two D-section pins in a bore 0.4 mm larger; it prints open, arm radial on the bed.
Closing, the lobe reaches through a window in the near wall: its corner passes the member shortly
before closed (the over-centre bump, +0.3 mm), then a flat lands and pushes the
member across its side play onto two PADS on the far wall and on by **1.2 mm**. The far wall is
cut into two tapered cantilever TONGUES (the jaw), bent outward by that 1.2 mm: the grip is stored
in elastic bend, so a ±0.2 mm print error moves the clamp force along a spring line (>= 1.0 mm
always remains) instead of erasing it, as the old 0.3 mm rigid interference could. Tongues and
pins flex in the layer plane; lever, tooth and pin roots are filleted. Numbers (beam theory,
PETG E 2.0 GPa assumed, NOT measured):

| Lock | Tongue a × c × t (mm) | Jaw k (N/mm) | Clamp N at 1.0 / 1.2 mm | Strain at 1.2 / peak | Holds by |
| --- | --- | --- | --- | --- | --- |
| Joint A (34 spigot in 35.2 socket) | 19 × 24 × 3.4 | 217 | 217 / 260 N | 1.49 / 2.11 % | 4.5 mm arc tooth in a 2.8 mm pocket (positive) |
| Joint B (21.2 bar in 22 bore) | 19 × 30 × 3.6 | 299 | 299 / 358 N | 1.61 / 2.28 % | arc tooth in the bar's pocket (positive) |
| Length cam (sleeve on the bar) | 19 × 40 × 3.6 | 367 | 367 / 441 N | 1.64 / 2.33 % | friction only: 2 μ N = 220–310 N at μ 0.3 (TO MEASURE) |

"Peak" is passed only while the corner goes over (transient). At the joints the tooth's flanks
and the pocket's walls are arcs about the pivot, so a pull or push on the rod is radial to the
pivot and cannot cam the lever open; the load path is member -> tooth -> the arc window's wall.

**Length: continuous, set by fit.** The doc rule asks for continuous, micro-fine, repeatable
length with no holes, notches, detents or fixed increments; the old 80-click thumbwheel (fixed
0.25 mm steps) broke it and is retired. With the cam open the sleeve slides freely on the bar
(0.4 mm side play). Command the servo to its idle pose, hold the throttle lever on its idle stop,
drop both eyes on their posts and close the cam: the length is then exact to the eyes' 0.4 mm
pin clearance with no increment at all, and closing the cam cannot drag it (both eyes are on
their posts). The scale records and repeats a setting to about 0.5 mm by eye: V ticks 0.4 mm deep
on the bar's +X flat every 5 mm of setting from 940 to 1200 (5 mm long, 9 mm every 10, 14 mm
every 50), read at the V index notch in the sleeve's mouth. The servo's software endpoints trim
anything finer. The overtravel lug (sleeve -X wall, 30 mm in from the mouth) runs in a closed
groove on the bar's -X flat: a positive **anti-separation catch only**, not a length stop (about
8 mm of further extension at 1200 mm before it catches; 60.5 mm of bar overlap remains there).

**Holding target, unqualified.** Every lock should hold **185 N** axially: twice the ~92 N an
MG995 stalling at ~1.1 N·m (assignment estimate; datasheet value TO VERIFY) pushes through the
12 mm minimum horn radius. Nothing has been measured. Bench test before mower use (print these
FIRST, see `../PRINT_LIST_77603.md`):

1. `rod_cam_coupon` (3 bodies: 72 mm of the real sleeve with its cam boss, jaw and lever, and a
   plain square bar stub): close the cam on the stub and pull the stub with a spring scale to
   185 N for 60 s; record slip with calipers. Repeat 10 open/close cycles, then pull to slip.
2. `rod_joint_coupon` (socket boss A + lever) with `rod_joint_coupon_spigot`, and
   `rod_bar_joint_coupon` (bar socket B + lever) with `rod_bar_joint_coupon_bar`: insert, close,
   pull to 185 N and then to failure; record axial play and the failure mode (tooth shear, pocket
   wall, window wall).
3. `rod_fit_gauge`: the bar section must pass, the bore must not.
4. On the full rod: check the closed levers stay shut under engine vibration.

### Lock concepts compared

| Concept | Continuous? | Print-in-place? | Loose parts | Holds by | Status |
| --- | --- | --- | --- | --- | --- |
| Wedge / cam / collet / lead-screw locks with keepers (commits `0cd22aa`, `d542562`) | yes | no | 3–5 each | friction, keeper | retired |
| Splice bar + keeper at each section joint (`d542562`) | n/a | no | 4 bars, 4 keepers | bar through slots | retired 2026-11-01 |
| PIP cam lever, 0.3 mm rigid interference (2026-11-01) | yes | yes | none | rigid overlap | retired 2026-11-03 (print error erased it) |
| PIP detented thumbwheel on a fork (2026-11-01) | 0.25 mm steps | yes | none | thread + pawl detent | retired 2026-11-03 (fixed increments) |
| **Lever + compliant jaw, cam on the sleeve** | yes | yes | none | jaw preload (friction) | **current** |
| **Lever + compliant jaw + arc tooth, joints A and B** | n/a | yes | none | tooth in a pocket (positive) + jaw | **current** |

Both rod ends are eye plates with 6.6 mm cut bores, 4 mm thick, in the rod's x = 0 plane, the
tube axis cranked 16 mm above it: the interfaces the horn variants and the U fitting are built
to. The rod falls to the lever, so each eye is turned back by `rod_pitch_deg` about its bore and
lies flat, its bore vertical, on its upright pin as installed (revision note, 2026-11-05). The sleeve's tube stops 8 mm short of the throttle eye's bore axis, so
nothing of the rod reaches within 6 mm of the bore toward the clip. The `linkage_*` probes check
clearance and 1 mm eye lift/pull at each variant's demonstration pose; the rod's probes live in
`rod_checks.scad`.

## Throttle-end fitting

Open-bottom inverted box with the owner's **12.70 mm front/back × 31.75 mm left/right** inside
opening. The whole cavity is oriented by lean/yaw/pitch; the lean angle is unmeasured, so the
default is a demonstration pose, not a claim that the lever is vertical.

The body and pitch yoke are a two-body print-in-place pair: the yoke legs stand on the bed, and
its V-profile stub pins run in blind teardrop bores. It pitches through the modelled ±30° CAD
range (probed, not physically tested). The yaw joint is the yoke's snap post: the rod's throttle
eye drops over it and the shared `eye_snap_clip` slides onto the post's neck above the eye (the
old press-on cap with its single 0.9 mm lip is gone; either clip leg holds alone,
`u_clip_one_leg_captive`). The U is a clearance capture, never a clamp.

Print `throttle_u_gauge` first to check the opening. Coupon testing is still required to confirm
the printed joints release and move.

## Print envelope

Machine 420 × 420 × 500 mm; the build enforces a **400 × 400 × 490 mm** usable envelope (10 mm
reserve per XY edge, 10 mm Z). Long members are segmented with keyed spigots and print-in-place
joint levers so no throttle piece exceeds 380 mm. Each piece prints bed-zero in its stated orientation.

Material: PETG for fit coupons and unpowered geometry. ASA is preferred for the enclosure **only if**
the printer's nozzle/bed/enclosure are qualified; the stated 260 °C / 95 °C limits do not by themselves
qualify ASA. PLA is excluded for engine-bay service. Wall count, infill and layer height are
**untested print parameters** — record the actual slicer settings per piece. No G-code is produced here.

### Manufacturing notes

- All PIP parts are single exports with multiple closed bodies. `pip_gate.py` checks body count,
  bed contact, a measured minimum gap and droop-risk overhangs; those mesh checks do not prove a
  particular printer will release the joint.
- The print-in-place sets: `rod_segment_lower` and `rod_segment_middle` (tube + joint lever each),
  `rod_capture_assembly` (sleeve + bar + cam lever), `throttle_u_fitting` (body + yoke),
  `variant_c_pip` (carrier + shoe + cam) and `variant_d_pip` (carrier + ball). Do not split them
  into separate prints: their moving clearance and retention depend on co-printing. Every rod set
  prints with its levers open on the bed, every gap is 0.4 mm; close the levers by hand.
- Orient as catalogued: each snap leg, clip leg, jaw tongue and lever pin flexes or bears in the
  bed plane, so its strain runs along the layers, never across them.
- Automated probes check, among others: U pitch through ±30° and six ±1 mm translations; the
  rod's sleeve clearance at 940, 1066.8 and 1200 mm, the overtravel catch both ways, the cam's
  as-printed clearance, capture in six directions, swing, over-centre valley and clamp; at all
  three locks the jaw's preload (still bent ≥ 1.0 mm when closed), its open clearance and its
  tongues staying apart; each section joint's capture, insertion, locked clearance, clamp, tooth
  engagement, withdrawal and rotation stops and the tooth bearing on the boss wall; the clip,
  cradle and E pin plate in six directions with both legs and with each leg alone; C's slide at
  12/18/30 mm, both rail ends and its cam's range, capture and preload; D articulation at
  ±10° about X and Y with ±3 mm translations. These prove modelled clearance/contact only, not
  load, clamp force or service life.
- Captive printed surfaces can wear, creep and crack. Service life remains unmeasured.
- Print orientation per piece is recorded in `hardware/mounts/hardware_77603_catalog.py` and
  listed in `../PRINT_LIST_77603.md`. The derivative head prints mating-face down.

### Joints intentionally assembled after printing

The PIP exports are listed above. These joints stay separate by design, because they fit around
retained mower/servo parts or must come apart for service:

- Horn cradle on the retained X horn (every variant): horn off the servo, press it up into the
  cradle until both snap legs click, refit the horn on the shaft with its factory screw.
- Rod eyes on snap posts (variants A–D, the U fitting): drop the eye over the post, slide one
  `eye_snap_clip` onto the neck until both hooks click.
- Variant E: bushing into the rod's eye, eye between the ears, pin plate down into the towers
  until both legs click.
- Rod section joints: push each spigot (or the bar) into its socket with that socket's lever
  open, then close the lever over centre.
- The MG995 and the one-piece snap keeper go into the cradle walls that print as part of the
  derivative head; the keeper's four fingers snap into the walls' windows.

## Assembly order

1. Print the coupons and gauges first (`../PRINT_LIST_77603.md`), bench-test the three lock
   coupon sets and check `throttle_u_gauge`, `rod_fit_gauge` and `mg995_lug_gauge`.
2. Print the derivative right head (`throttle_arm_head`: shelf, corbel and cradle walls are part
   of it), the regenerated `arm_head_left` (raised by the same 228.6 mm — a left head printed
   before 2026-11-05 sits 5 in lower, one printed before 2026-11-01 9 in lower; use neither) and the snap keeper. Reprint both
   steering pushrods from the regenerated exports (`pushrod_servo_end`, `pushrod_sleeve`,
   `pushrod_inner` per side): their locks changed to the compliant jaw.
3. Fit the derivative head in place of `arm_head_right`, keeping the legacy joint, servo land,
   six slots and rear opening. Do not print both right heads. Tighten the joint's four M6 bolts;
   the shelf leaves socket room above them.
4. Drop the MG995 into the cradle walls on the shelf and press the snap keeper down over its ears
   until all four fingers click into the wall windows (pry the finger tails outward to remove it).
5. Bolt the steering servo to the raised land above it as before. The throttle servo, horn
   removed, and its keeper lift out under the steering servo (`servo_lifts_out`,
   `keeper_lifts_out`).
6. Choose one horn interface (A–E). Take the horn off the MG995, press it into the variant's
   cradle until both legs click, refit the horn and its screw. Variant C: set the radius by
   sliding the shoe, then turn the cam pointer square to the rail (LOCKED).
7. Rod: open the joint levers, push the middle section's spigot into socket A and the capture
   set's bar into socket B, close both levers until their arms lie on the bosses.
8. Fit the U fitting over the retained throttle lever.
9. Set the length by fit: cam open, servo at idle, throttle lever on its idle stop; drop the
   servo eye on the horn's post (or into E's clevis) and the throttle eye on the U's post, fit
   the clips (E: the pin plate), close the cam over centre. Read and note the tick at the index
   notch. Verify return-to-idle by hand before any powered test.

## What is NOT established (TO MEASURE)

- The X horn: arm width (10), tip radius (22), hub clearance (12), thickness (2), hole radius
  (18) are DESIGN CAPACITIES; the cradle's channels assume four straight 10 mm arms. The
  horn-to-servo-case clearance under the cradle's 1.2 mm bed is unmeasured.
- MG995 stall torque (~1.1 N·m assumed, so the 185 N holding target) is an assignment estimate.
- Every lock's real clamp force and slip load: PETG modulus (2.0 GPa), yield (50 MPa) and
  PETG-on-PETG friction (μ 0.3) are assumptions; the length cam is friction only. Snap force,
  creep and fatigue of the clip, cradle and pin-plate legs (1.5–2.0 % insertion strain) and of
  C's cam finger are coupon items.
- Lateral throw: the owner's 63.5–114.3 mm band needs ~48.5 mm of horn radius at a 60° sweep;
  joint radii here are A 18, B 21.6, C 12–30, D 18, E 30. No variant covers it.
- The throttle lever's pivot, arc, cross-section and lean angle; the rod span itself.
- D's ball/socket running fit and ±10° sweep, and C's shoe slide, are geometric only.
- No load, creep, fatigue, heat, UV, water or vibration qualification exists. A valid mesh and a
  clean hand fit prove geometry only.
- The printed throttle actuator is a mechanism proposal. Safe service needs the independent
  engine kill, OEM interlocks and a mechanical return-to-idle path that does not depend on
  printed linkage integrity. None is established by this CAD.

## Regenerating artifacts

```sh
PYTHONPATH="$PWD" python hardware/mounts/build_printables.py --profile hardware_77603
PYTHONPATH="$PWD" python hardware/mounts/preflight_77603.py      # diagnose all pieces in one pass
```

The profile publishes `<part>.stl`, `3mf/<part>.3mf`, `prev_<part>.png` and `view_<scene>.png`
into `hardware/mounts/` beside the legacy exports, so one slicer sees one part list; only
`generated_77603/drawings/` and `generated_77603/validation.json` stay in the generated tree, and
obsolete profile-only exports are deleted at publish time. The default (no-argument) build
regenerates every legacy export in place; after the station raise it changes the `arm_*` heads
and both steering pushrods and must be rerun whenever `servo_station_raise_mm` changes.

**STEP export is not produced** (re-checked 2026-11-02). OpenSCAD 2021.01 has no STEP writer.
FreeCAD 26.3 (conda-forge `freecad 2026.09.16`, aarch64) was installed and tried as the converter:
its OpenSCAD importer builds every `hull()` and `minkowski()` through OpenSCAD/CGAL meshes
(`importCSG.py`: `p_hull_action` and `p_minkowski_action` return `CGALFeatureObj`), so a part that
contains a hull comes back as a faceted solid, not editable B-rep. A CSG survey of all 127 published
parts found 51 with at least one `hull()` (the shared `plate()` and `slot()` in `common.scad` are
hulls); only 72 use nothing beyond primitives, booleans and `linear_extrude`. A STEP set for 72 of
127 parts behind a 3.5 GB FreeCAD dependency was not adopted. SCAD is the editable CAD deliverable;
STL/3MF/PNG/SVG are generated. No STEP will be faked by renaming a tessellated file.

## Revision note: throttle servo cradle resized (2026-11-06)

**Owner direction:** "the servo is 3/4 of an inch thick, 1 3/4 inch long, 1 1/4 in tall to
screwhole on the 3/4 inch narrow sides."

- **Case.** `mg995_body_width_mm` 12.70 → 19.05, `mg995_body_length_mm` 38.10 → 44.45,
  `mg995_mount_height_mm` 28.575 → 31.75, the ears' underside, as before. The pocket adds only
  0.4 mm per side, so a case even slightly larger than these numbers will not drop in. The cradle
  prints alone as a coupon (`PRINT_LIST_77603.md`, `throttle_arm_head` row); fit the real servo in
  it before printing the head.
- **Ears on the narrow ends.** The model used to read the ears as reaching SIDEWAYS past the case
  onto the side walls. They are now one tab per end, as wide as the case, resting on the END walls.
  The cradle follows the case: `cradle_len_mm` = 2 × (case half-length + 0.4 + 5) = 55.25, down
  from 68. The side walls only locate the case. The keeper has one crush rib across each ear,
  over its end wall. Its fingers sit at ±17.6 mm, just inside the end walls.
- **Keeper frame 4 → 2.75 mm.** The case is 38.10 mm (1.5 in) tall, confirmed by the owner on
  2026-11-08. With the
  ears 3.2 mm higher, a 4 mm frame would stand 0.85 mm into the horn interface's cradle, which
  reaches 1.2 mm under the horn. `keeper_t_mm` is now the room the case leaves above its ears,
  less 0.4 mm (at most 4, asserted at least 2.5). The new probe `keeper_clears_horn` (variants
  A–E at −30/0/+30°) checks it. With the frame lifted to where 4 mm would put it, the probe
  catches the contact for A, C and E.
- **Unchanged:** the seat (173), horn base, servo eye, rod pitch and every linkage pose. They hang
  off the case height and shaft position, not the cradle. The shelf follows the cradle: its
  outer edge moves out from 79.75 to 82.9 mm head-local, it shortens front-back from 68 to
  55.25 mm, and the corbel roots 3.2 mm lower.
- **Measure:** the hole pitch (2.00 in, from the earlier figures) and how far the ears reach past
  the case. The case height is settled (1.5 in), so the 2.75 mm keeper stands. Whether that thinner
  frame still drives its ribs 0.4 mm into the ears, rather than bowing, is a bench item.

## Revision note: 9 in raise and the throttle seat (2026-11-05)

**Owner direction:** raise the steering servo station another 5 in, on both heads, then move the
throttle servo mount as high as possible on the arm head.

- **Steering stations.** `servo_station_raise_mm` is now 228.6 mm (4 in + 5 in), so the
  steering servo axis stands 378 mm above the arm joint on both heads, and each head prints 403 mm
  tall. Each steering rod now falls 228.6 mm to the lap-bar estimate (about 13.8°).
  Its nominal pin length grows only 22 mm, to 963.9 mm, because the rod is mostly fore-aft. The
  servo end is 22 mm longer (468 mm print) so the rack keeps its 19 settings
  (855.9–1071.9 mm) and its 96 mm bar overlap.
- **The lever stays put; the rod falls.** The demonstration lever used to sit level with the servo
  eye (`u_origin_mm`), so a higher seat lifted the whole level throttle rod with it; that capped the
  first move at 115. A real lever does not move with the servo. `throttle_eye_local_mm` (137.5 mm
  head-local, TO MEASURE) now fixes the throttle eye where the level rod had it with the seat at 92:
  67.2 mm below the right lap-bar clamp pin. The rod falls from the servo eye to it (`rod_place`
  pitches it), and its pin-to-pin setting is measured along the fall (1060.1–1061.4 mm).
- **Throttle seat.** `throttle_seat_local_mm` 92 → 115 → **173** (+81 mm in all), on the owner's
  follow-up: "as far as possible without it interfering with steering servo operation". The limit
  is the throttle ROD, not the holder. Falling to the lever, it passes under the steering pushrod;
  with the steering at full reverse and the throttle at either end of its stroke, variant C's rod
  (the highest eye) touches the pushrod at a seat of about 188. 173 keeps 5 mm for every variant
  across the throttle stroke. Measured on the exported meshes with an XY raster, cross-checked
  against the openscad MCP motion sweep (160.6 vs 160.8 mm on the servo stack), with the steering
  bracket, adapter and pushrod sampled every 7.5° from 0° to 90°, not only at 0/45/90°.
- **The holder alone** would rise to about 245, where the MG995's lift-out path meets the steering
  servo's case (the horn and rod servo section at about 253, the servo and keeper at 276). With the
  lever pin about 34 mm lower than assumed, a seat of 240 keeps 5 mm everywhere, rod included
  (checked: rod, horn-side linkage and lift-out at that lever height).
- **That limit rests on a modelled pose.** The probes move the steering pushrod rigidly with its
  crank pin, so at full reverse the whole pushrod moves 38.9 mm back and drops 16.1 mm. The real
  clamp end follows the lap bar's arc, and the MyRIDE platform moves it too; neither is measured,
  so the real pushrod may sit higher there or move further.
- **Rod eyes built at the pitch.** Both pins stand upright: the horn's post turns with the horn, and
  the U yoke's hinge runs along U-local Y, within 9° of the rod's run, so the yoke takes the
  lever's lean, not the rod's pitch (this note's first version wrongly said the U end pitches
  ±30°). So `rod_segment_lower` and `rod_capture_assembly` now carry both eyes turned back by
  `rod_pitch_deg` (4.48° at this seat) about their bores, so each lies flat on its pin; printed
  upright, each eye leans by that angle. An eye rocks freely only ±1.9° on its pin (the 4 mm plate
  in the 4.4 mm slot), and the five variants' eye heights (45.5–58.5 mm above the seat) use up to
  0.6° of that. These prints therefore fit a lever pin from 24 mm below to 33 mm above
  `throttle_eye_local_mm`. Outside that band, enter the measured height: `rod_pitch_deg` follows,
  and both rod prints change. `rod_place` asserts the band for every variant.
- **Measure:** the throttle lever pin's height and its fore-aft and lateral position (from the right
  lap-bar clamp pin), and the lap-bar clamp end's arc. Then re-run the sweeps and the probes.

## Revision note: where the throttle servo is carried (2026-11-01)

**The throttle MG995 stands BELOW the right steering servo; both steering servos are raised.**
The earlier revision carried the throttle servo on a column above the right steering servo.
Now `servo_station_raise_mm` (228.6 mm since 2026-11-05; 101.6 mm in this note's revision,
`../enclosure_common.scad`) lifts BOTH steering
stations by the same amount, and the freed space under the right one holds the throttle stack.

`throttle_arm_head.scad` is the raised legacy right head — joint flange, upright rib, servo-face
land, six photo-derived slots, rear opening and spigot pocket preserved — plus:

- a **shelf** under the steering servo, reaching from the rib's outboard face to just past the
  cradle, whose top face is the servo's floor;
- a **45° corbel** from the rib to the shelf's outboard edge, narrower than the shelf, and 45°
  **wings** out to the cradle's length, so the head still prints mating-face down without support
  and a socket still reaches the joint's four M6 bolts (`joint_bolts_have_tool_room`);
- the **cradle walls**, printed as part of the head, each side wall with two snap **windows** in
  its outer face: there is no separate cradle, no seat dowels and no seat pin.

`mg995_throttle_mount.scad` supplies the cradle walls to the head and **one** separately printed
snap keeper (`servo_keeper`). Its frame bears on the MG995's ears; four 2 mm spring fingers drop
beside the side walls and their barbs snap into the windows under flat roofs (0.2 mm catch play
when the frame sits on the ears); one 0.4 mm crush rib across each end ear stands proud of the
frame's underside, so the keeper has to be pressed past them to engage and then keeps the ears
pressed onto the end-wall tops instead of letting the servo rattle in the play. To service it, pry the four
finger tails outward (a fingernail or small flat blade between tail and wall) and lift it off;
the MG995 then lifts straight out. It replaces the keeper crossbar, its two transverse printed
pins and their two split rings (five loose parts, now one). No purchased fastener is added.

**Bolts kept, and why.** The four M6 at the legacy arm joint (they carry the raised steering
servo's and the throttle station's loads into the arm, and the shelf leaves socket room for
them: `joint_bolts_have_tool_room`) and the purchased RDS51150 steering-servo bracket bolts
through the unchanged servo-face land (the steering servo is retained hardware). The throttle
station itself adds none.

The installed head is placed in the world with the legacy arm frame:

```scad
translate(arm_point(arm_joint_t)) throttle_arm_head();
```

The keeper and the MG995 reference body are placed from the mount's published world datums
(`throttle_servo_base_mm()` / `throttle_horn_base_mm()`), and the horn interfaces from
`throttle_horn_variants.scad`'s frame contract (horn frame on the shaft axis, z = 0 at the horn
underside), so the servo, its shaft, the retained horn and the cradle agree in every scene.

**Clearances proven on the built solids** (CSG probes, not arithmetic): the head, keeper stack and
servo body against the raised steering servo's case, moving bracket and printed adapter at
0/45/90° and its pushrod sweep (`mount_vs_steering`); every horn interface and rod servo section,
swept ±30°, against the same steering envelope (`linkage_vs_steering`) and against the head
(`linkage_vs_head`); each variant's whole throttle rod, servo eye to throttle eye, against that
envelope where the falling steering pushrod crosses above it (`rod_vs_steering`); and the servo
(horn off) and keeper lifting out from under the steering servo (`servo_lifts_out`,
`keeper_lifts_out`). The keeper's snap is probed on the head itself: seated it clears the walls
(`keeper_fits_cradle`), its ribs overlap the provisional ears (`keeper_ribs_preload_lugs`),
lifted 0.5 mm its barbs meet the window roofs (`keeper_snap_blocks_liftoff`), and with its
fingers opened 0.7 mm it slides down the walls at three stations without touching them
(`keeper_snap_fingers_pass`).

The steering envelope **samples three poses** (full forward, neutral, full reverse). At each one
the steering pushrod is moved rigidly by the crank pin's displacement, because the lap-bar clamp's
own arc is unmeasured; that drops the rod's far end by the crank's full 16 mm, which is meant to
be the cautious case for the parts below it. The poses are samples, not a bound on every real
position. Variant D's servo eye used to sit on the other side of the shaft; at full reverse its
collet nut then touched the steering pushrod about 90 mm short of the lap bar (0.03 mm gap), so
every variant's eye now sits on the same side.

**Structural path.** The load from the throttle servo runs through the cradle walls and shelf into
the corbel, through the derivative head's rib and joint flange, and finally into the mower
chassis through the legacy arm joint. **None of that path is load-qualified.** The shelf and
corbel are geometry-driven, not derived from a measured throttle load; no load, fatigue, creep or
vibration figure exists for the printed head, the snap keeper or the variants' snap legs and
clips. Raising the steering servos lengthens the heads' lever arm on the arm joint by
228.6 mm: the station stands 378 mm above the joint (150 mm at the measured station), so the
rib root and the joint see about 2.5 times the measured-station bending moment for the same rod
force (1.5 times the 4 in revision's); that joint's capacity is likewise unqualified. Treat the whole station as a fit
prototype.

**Unverified by design:** whether the real MG995 horn and the real mower throttle lever can be
connected over the illustrative span without the linkage fouling anything. The lever pivot, its
arc, its actual cross-section and its lean angle remain TO MEASURE; the linkage is modelled
against an illustrative lever and an illustrative horn angle sweep. The assembly scenes derive
that illustrative pose rather than measure it: the throttle-side clevis pin sits at the declared
default span (`rods_nominal_span_mm`) from the station axis at the owner's idle-pose X, the horn
is phased so each variant's rod eye lies on that run (on the same side of the shaft for every
variant), and each rod is drawn at the pin-to-pin span its own eye requires (inside the declared
940–1200 mm band). The resulting lever Y and height are DERIVED from those illustrative numbers,
not measured.

## Probe discipline

`hardware/mounts/probe_77603.py` treats **any openscad WARNING as a probe failure**. This exists
because three separate defects in this build (a 1 mm³ keeper from an undefined variable, every
rod piece rendering the whole 1 m assembly from a wrong `-D` key, and a vacuum-clean
`mount_vs_steering` "pass" with 255 undefined-variable warnings) all produced plausible-looking
but meaningless output. A probe that renders empty *because variables are undefined* is a false
pass, not evidence.

The U fitting's earlier pin-path probes (`body_bore`, `neck_lower`, `mating`, `lower_pin`) were
removed with the printed neck and pin they measured: the U is now one print-in-place piece, so
its yoke-to-body fit is covered by the `u_yoke_fit`, `u_yoke_pitch_range` and `u_yoke_captive`
probes plus the `pip_gate.py` mesh gap. The rod and linkage probes live in
`rod_checks.scad` (each catalog `Probe` names its own source file). The collet-era
`rod_collet_nut_*`, `rod_body_*` and `rod_fine_screw_engages` probes and the splice-bar probes
went with their parts, and on 2026-11-03 so did the thumbwheel's `rod_wheel_*` and the fork's
`rod_fork_*` probes, the pin keepers' `pin_ring_*` and C's wedge `c_key_*` / `c_keeper_*` /
`c_shoe_clamped` / `c_lock_bearing_only`. The rod is covered by `rod_cam_*`, `rod_jaw_*` (at the
cam and both joints), `rod_joint_*`, `rod_capture_*`, `rod_sleeve_clears_chain`, `rod_span_*`,
the `rod_overlap_capture*` pair and the mesh gate; the horn side by `clip_*`, `cradle_*`, `e_*`,
`u_clip_*`, `variant_clip_clear`, `c_*` and `d_ball_*`.

Each probe run is capped (300 s in `probe_77603.py`, 600 s in the build) so a hung render fails
instead of stalling. `rod_vs_steering` and `linkage_vs_steering` are the exceptions: they build
the whole rod and three full steering pushrods per variant (about 1.5 and up to 6 minutes here
under load), so their catalog entries set their own `timeout_s`. A convex hull of the rod was tried as a
cheaper stand-in and rejected: it cost as much, and its corners met a steering pushrod that the
real rod clears. The build runs probe runs concurrently and keeps their results in catalog order.
