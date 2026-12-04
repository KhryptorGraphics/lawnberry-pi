# Installation guide — printed mounts on the Toro TimeCutter conversion

Where each printed part goes, how it is fastened, and what to check before the next step.
Read `README.md` first for the dimensional evidence and the print inventory.

![overview: electronics box, hitch sandwich layer, left/right servo arms and prototype linkages](view_overview.png)

**Colour legend for every `view_*.png`:** teal = printed part · silver = steel hardware ·
grey = machine structure (schematic) · amber = reserved envelope or placeholder ·
red/yellow = E-stop mushroom · blue = removable E-stop cover · pale teal = removable camera cover.

**The mower and hitch plate are not modeled.** Grey body and hitch-plate envelopes, lap bars and motor
positions are placeholders. The layer/arms/clamp/rods are CAD parts, but their relation to the mower is
illustrative until each hole, plate edge, bar diameter, motor shaft and neutral/PARK pin location is
measured on the actual machine.

Regenerate all views and parts with `python3 hardware/mounts/build_printables.py`.

---

> **2026-11-21:** the electronics chassis, tower, strap bays, INA3221 cradle and SMA clip described below were
> replaced by ONE fold-flat carrier, `carrier_77603/` (see its README). The box, lid, antenna stations, the stack's
> position and the three SMA jacks' positions are unchanged; the jacks now sit in a shelf on the carrier's +X wing.

## 0. Before touching the mower

- Engine off, key out, spark-plug lead off, battery negative disconnected, blade off, levers in PARK,
  wheels chocked, on level ground. Keep all tests unpowered.
- Identify mower serial/manual, determine whether the operator platform moves relative to the chassis,
  and locate both lap-bar pivots. If the seat/platform and pivots move relative to the arm-mounted
  servos, stop: this fixed-frame layout does not accommodate that motion.
- Measure the hitch hole, plate width/depth/thickness and surrounding edges, and each lap-bar tube
  OD. For the Toro 77502 rods, take the clamp-point, crank and travel measurements in
  `TORO_77502_LINKAGE.md`; the default rods are an estimate.

## 1. Coupons and machine measurements

| Coupon | Hold it against | Pass condition |
|---|---|---|
| `hitch_gauge` | Actual mower hitch bolt/hole | Mates without force; set enclosure `hitch_hole_d` from measurement |
| `arm_layer_gauge` | Enclosure tongue centre/auxiliary-hole pattern | All three holes align with the enclosure only; does not validate mower-plate anti-rotation |
| `fit_gauge_1` | E-stop rail and square U-bolt | Actual rail and bolt match the assumed window/pitch |
| `fit_gauge_2` | RDS51150SG stationary-holder side | Six M2.5 screws pass its photo-derived slots and Ø13.5 opening |
| `lapbar_clamp_insert_0`–`_4` | Actual steering-bar tube | Sleeve set spanning 20 / 22.2 / 25.4 / 28.6 / 30 mm bar OD. The sleeve that slips over the bar is the one to fit; the clamp halves do not change with the bar |
| `pushrod_gauge_0`–`_2` | 40 mm sleeve and 29.1 mm inner bar | Inner bar slides without binding at the chosen fit |
| `pushrod_joint_coupon` + `_spigot`, `pushrod_rack_coupon` + `_bar` | Each other, locked, pulled and pushed axially on Ø6.6 test pins | Lever closes by hand with the tooth fully home; each pair holds **1080 N** (2 × the ~540 N servo stall) in tension and in compression with no tooth shear, pocket tear-out, lever opening or lasting slip. Until both pairs pass, the rod locks are unqualified |

Measure the real hitch plate edges and edit `hitch_plate_width_mm`, depth and thickness in
`enclosure_common.scad` before printing the layer. Arm roots start 2 mm outboard of the schematic
plate edge; a wider plate may exceed the side-ear bolt land and intentionally fail the layer assert.
Measure each lap-bar clamp point and crank before changing `lapbar_pin_*`/`servo_crank_r`; never print
rods from the default estimate without that check.

---

## 2. Sandwich layer and outboard servo arms

![box, sandwich layer and outboard arms](view_steering_arms.png)
![arm-layer extent and holder faces](view_arm_layer.png)

**Parts:** `arm_layer_center` × 1, `arm_layer_left/right` × 1 each, `arm_head_left/right` × 1 each,
`arm_brace_bar_left_0/1/2` and `arm_brace_bar_right_0/1/2` × 1 each, eight M6 root bolts/nuts and washers,
eight M6 head-joint bolts/nuts, twelve M5 pad bolts/nuts, twelve short M4 jaw screws/nuts,
twelve M2.5 servo screws/nuts per servo (six rear bracket, six adapter), plus the `hitch_gauge` and
`arm_layer_gauge` coupons.

Each 60 × 70 mm solid root seats on the **top** of its sandwich-layer ear at z=0. Four
vertical M6 bolts enter from the free underside of the 8 mm ear and terminate in
side-entry captive nut slots in the root at z=16–22.5. The hollow 50 × 70 mm column
rises from that root, splayed 12.58° from vertical. Its two Ø8 side vents near
the root must remain open to both channel lobes, not sealed by paint or adhesive.
The measured servo face stays 209.55 mm from the ball-hole centre at z≈430 mm.
The lower arm's joint is at local t=355 mm; the head bolts to it through the
flanged, spigoted four-M6 lap. The holder face stays lateral.

**Sway bars are not steering-load parts.** Three per side land on arm pads at assembly
z=110/190/250 mm. The first fits beside the camera tower base webs below its joint;
the upper two fit above the first segment's bottom flange. Each handed bar has a
half-jaw; the left/right pair forms a rear-open U with a 0.4 mm centre gap, rather
than two full jaws occupying the same space. Fit from **+Y toward the box** after
tower assembly. Two short M4 screws per half thread into top-loaded steel nuts
and bear **outside** the tube, never through its USB-cable wall. Each pad has side-entry M5 nut
slots and two matching bar bores. The faces have 0.2 mm nominal print clearance;
clamp them squarely without forcing. Jaw slip, pad cracking or nut pullout is a
stop-work condition. No powered-steering strength qualification is implied.

Print each handed brace in its exported orientation. Its jaw touches the bed but
the broad web/end land sit above it: **supports are required under the raised web,
end land and jaw overhangs**. Do not stand the web upright to avoid supports; inspect
the slicer layers and keep all steel-nut entry slots clear.

The assembly images use a **160 × 120 × 8 mm schematic hitch plate**. Measure the actual hole,
plate outline and thickness first; set `hitch_hole_d`, `hitch_plate_width_mm`,
`hitch_plate_depth_mm` and `hitch_plate_t_mm` in `enclosure_common.scad`. The center
layer's 20.8 mm hole is provisional. Its 42 mm ears put the root bolt washers inside
the printable layer without moving the measured servo station.

1. Offer the tongue/layer/plate stack together with box, glands, tower feet and cables.
   Check the added 8 mm layer against actual fastener engagement and hitch hardware.
2. Align the center hitch hole. Reuse OEM hardware only if its thread, engagement,
   washer and rating permit the added thickness; do not invent a torque.
3. Slide four **steel M6 nuts per root** into the side slots, then place the feet on
   the layer **top**. Insert four M6 bolts per arm upward from beneath the side ears
   into those nuts; inspect all eight accessible seats and confirm no part enters
   the mower plate. Fit both heads, seating each spigot with four M6 flange bolts.
   Verify that both flange faces seat fully with the spigots located; do not use bolt
   preload to pull a floating head into place or crush a shallow/obstructed pocket.
4. Assemble the camera tower first. Insert each pad's two M5 nuts from its +Y edge.
   Drop two M4 nuts into each half-jaw's top slots; use the labelled left/right
   STLs and offer both halves from **+Y** at z=110/190/250. Never slide over a flange.
   With the pad and bar parallel, pass two M5 bolts through the bar into the
   side-loaded pad nuts, then tighten the M4 screws only until the jaw is secure
   against the tube. Do not drill or enter the USB cable bore; hand-cycle and
   bench-load for slip and creep before any powered test.
5. **Stationary rear bracket:** each arm head's lateral land has six photo-derived
   Ø2.9 slots (cutter-centre ±0.4 mm Y/Z) and a Ø13.5 rear opening, running through the
   whole rib. Insert six M2.5 steel through-bolts from the **outboard (bracket) side**;
   put an OD6 × 1 washer and AF5 × 2.5 nut on the exposed flat **inboard X=0 face** and
   turn them with a slim (≤Ø8) socket from −X. No nut pocket inside the rib. Prove the
   pattern with `fit_gauge_2` on the purchased servo before printing heads.
6. **Moving crossplate adapter:** `servo_adapter_right`/`_left` bolts to the U crossplate
   (the moving member, not the disc) through the **same six photo-derived slots and Ø13.5
   opening as the arm heads**. Insert six M2.5 steel through-bolts from inside the U and put
   an OD6 × 1 washer and AF5 × 2.5 nut on the flat 10 mm pad top (≤Ø8 socket); start at
   M2.5 × 18 and size from the real stack. Check the plate with `servo_adapter_gauge` first:
   its arrow marks the (±10, 18.5) row, which faces the clevis. If it only fits turned 90°,
   stop and re-model. The adapter's 9 mm ears form a 12 mm clevis carrying the 8 mm rod eye
   on an M6 pin in **double shear**; never thread a printed ear. Face angle **45° = neutral**
   (levers centred), **90° = full reverse**. With the rod pin removed and levers hand-set to
   neutral, rotate the output until the crossplate face is at 45° and the pin bore sits plumb
   above the shaft, bolt the adapter, mark the spline/plate together, hand-move to full
   reverse and confirm the face reaches 90° without contact. Electrical command direction is
   calibrated separately per motor; these angles are **not PWM values**.
7. **Torque restraint remains a stop-work gate.** Auxiliary layer holes at x=±40
   are only candidate locations; the actual hitch plate has not been shown to

## 3. Four-bolt lap-bar connectors

![four-bolt steering-bar clamp](view_lapbar_connector.png)

**Parts:** `lapbar_clamp_anchor` + `lapbar_clamp_cap` for each side (Ø36.4 bore, independent of the bar),
the sleeve set (`lapbar_clamp_insert_0`–`_4`, spanning 20–30 mm bar OD), and four M5 bolts with broad
washers and locking nuts per clamp. **No calipers needed**: try the sleeves on the bar, keep the size that
slips on, and print two more per side of that size — the clamp halves themselves are printed once and never
change with the bar. Slide each half-sleeve into its clamp half before closing the clamp on the bar; the
sleeve flanges must seat against the clamp's end faces.
Each half carries one thick printed yoke ear. Together the ears straddle the rod's single 8 mm-thick
eye lug across a 9 mm gap; a removable M6 ×55 bolt passes through ear-eye-ear in double shear. The
42 mm yoke span/reach clears the 32 ×20 mm eye through its modeled planar sweep. The rod stays
8 ×20 mm through an 8 mm neck beyond the eye root, then tapers over 20 mm into the 29.1 mm inner
bar. That keeps the bar outside the ear envelope. Geometry only; not strength
qualification.

Position each clamp only after confirming it will not obstruct lever grip, pivot sweep, PARK, seat,
tyres, belts, lines or deck lift. Align the yoke pin axis to the rod eye; do not force a tilted pin into
place. Clamp preload, printed-material creep and bar-surface friction remain unqualified. Hand-test
slip and inspect for whitening/cracks before any powered test.

## 4. Positively locked rods

![rod at shortest and longest rack settings](view_rod_adjustment.png)

**Prints per side:** `pushrod_servo_end` (2 bodies: tube + joint lever), `pushrod_sleeve` (2 bodies:
tube + rack lever) and `pushrod_inner` (print two sets; the left rod is the same set turned 180° about
its own axis, so both rods' levers face outboard). **The rod itself needs no purchased fasteners.**
The only steel at the rod is what the mating parts already use: one M6 ×55 clamp-yoke pin and one
M6 ×35–40 adapter clevis pin (spans the 6 + 12 + 6 mm ear-gap-ear grip plus washers and a lock nut;
verify the actual stack), each with washers and a locking nut. The bolted rod's four M6 ×55 splice
bolts and two M6 ×55 lock bolts per rod are gone. The 40 mm square tube has 5 mm walls; the 29.1 mm
inner bar slides with 0.45 mm clearance per side.

**Printing.** `pushrod_servo_end` (468 mm) and `pushrod_sleeve` (406 mm) print upright with the
lever mouth on the bed; each lever prints open, lying on the bed beside the mouth, captive on two
cheek pins with 0.4 mm gaps. Use a brim on both tall prints. After printing, work each lever through
its 90° swing until it moves freely; never cut or drill it free. `pushrod_inner` prints lying flat
(its rack pockets are slots in a side face).

The default **963.9 mm** pin length is the Toro TimeCutter MAX 50 in MyRIDE estimate in
`TORO_77502_LINKAGE.md`, not a measurement, with both servo stations raised 228.6 mm (the rod
falls that far to the lap bar). The rack has **19 settings, 12 mm apart: 855.9 to 1071.9 mm**
(setting 9 = 963.9 mm), covering the estimate's ±101.6 mm fore-aft uncertainty. The rod length is
set on the bench by choosing a pocket; set the clamp-pin and crank values in `enclosure_common.scad`
only if the estimated band turns out to be wrong.

**The locks are positive; the clamp is extra.** Each lever is an over-centre cam whose lobe clamps
the member, and it also swings a tooth through a window in the tube wall into a pocket. Tooth,
window and pocket are arcs about the lever pivot, so a push or pull on the rod presses through the
pivot and cannot open the lever. A lever that is not fully home, or closed on the bar between
pockets, is NOT a lock: friction alone near the ~540 N stall is unqualified, and a slipping rod
silently changes the steering trim.

1. Select the loose/nominal/tight square-fit coupon, and pass both lock-coupon pull/push tests in
   section 1 before fitting a rod to the mower.
2. **Section joint.** Open the servo end's joint lever. Push the sleeve's square spigot into the
   servo end's mouth, both levers on the same face, until the shoulder seats on the mouth. Swing the
   lever flat onto the tube: it passes a firm over-centre point and its tooth drops into the
   spigot's pocket. A lever that will not close flat means the spigot is not seated or is turned;
   never force it.
3. **Length.** Open the rack lever and slide the inner bar into the sleeve mouth, rack pockets
   toward the lever (turned any other way, the lever cannot close). Count pockets from the eye end:
   the pocket under the tooth is the setting (first = setting 0, 855.9 mm; tenth = setting 9,
   963.9 mm; last = setting 18, 1071.9 mm). With the servo at its 45° neutral face and the lap bar
   at neutral, choose the pocket that puts the lap-bar eye nearest its clamp pin and close the
   lever flat with the tooth home. Take out the remainder, at most ±6 mm (half a step), with the
   servo's software centre trim, never with a lever left partly closed.
4. Fit the servo crank **up** at neutral, square to a level rod. The servo-end eye sits in the
   printed adapter's 12 mm clevis gap (2 mm shim/trim space each side of the 8 mm eye) on the
   M6 pin in double shear. Fit the inner eye between the clamp's paired yoke ears (9 mm gap).
   Both bores are Ø6.6 mm. Changing one rack step moves the servo eye about 0.86 mm along its pin;
   correct it with shims inside the clevis gap.
5. Both pin axes must stay parallel to the mower's left-right axis. The rod's 4.10° skew carries the
   lap bar's extra outboard offset; it does not permit out-of-plane articulation. Do not bend the
   clamp, force a tilted pin, or use loose pins to hide a mismatch.
6. With servos unpowered, hand-cycle the 45° neutral face, the 90° full-reverse face and outboard
   PARK. Remove a pin to verify manual release. Any binding, slip, interference or failure to
   self-centre is a stop-work condition; do not compensate with force.
7. Before every session, check all four levers: flat on the tube, tooth home. A lifted lever, a
   tooth not home, or whitening at a tooth, window or pocket is a stop-work condition.
8. While someone rides normally, check that the MyRIDE platform does not move the clamp pins
   fore-and-aft relative to the hitch plate. Such motion becomes an unintended lever command.
9. Route both rods clear of the engine, muffler, belts and seat platform. ASA must stay well away
   from exhaust heat. A closed lever stands about 14 mm proud of the rod's outboard face (44 mm
   open); check that it clears grip, fender and the PARK swing.

**Removing a rod:** unpowered, pull the two end pins, then lift each lever arm away from the tube
past its over-centre point and slide the pieces apart. There is nothing to unbolt.

**Unqualified:** lever holding force (target ≥ 1080 N each way per lock), tooth and pocket shear,
clamp preload, over-centre retention under vibration, creep and wear of the printed pins, and
print-to-print PIP release. The 12 V stall rating is 165 kg·cm (about 16.2 N·m): roughly 295 N at
the 55 mm adapter pin radius and about 540 N at a 30 mm horn. That is a hazard/load estimate,
**not** a permitted operating force and not proof for any printed part or mower mounting. No
material fatigue/creep, impact, root-bolt, clamp-slip or hitch-plate qualification is claimed.

## 5. E-stop

![E-stop on the rail](view_estop_station.png)
![E-stop exploded](view_estop_exploded.png)

**Parts:** `estop_bracket`, `estop_contact_cover`, 2 square U-bolts + backing/washers/nuts, 4 M3 × 12 +
nuts + washers for the cover, the HB2-ES545 switch with its own retaining ring.

**Where:** on a frame rail at the **rear or side of the machine**, mushroom facing outward, at a height
you can hit with a palm **standing on the ground, without reaching over the deck or into the operator
station**. Not on the deck, not where knees or thrown debris hit it, not where you would lean on it to
climb on. Verify by walking up to the parked mower and hitting it without leaning in.

**Install:** switch through the Ø22.5 bore, retained by its own ring. Wire it. Four M3 nuts drop into
the cover's pockets from the open face; cover over the contacts, screws from the bracket side. Wire
opening faces **down**; tie the cable to the cover slots with a drip loop below. U-bolts as in step 2.
The cover keeps fingers and grass off the terminals; it is not a sealed housing.

## 6. Enclosure, sandwich layer and hitch plate

![enclosure with sandwich panel, side arms and linkages](view_enclosure_mounted.png)
![tongue-side view](view_enclosure_tongue.png)
![enclosure cutaway](view_enclosure_cutaway.png)

The box/tongue is held between the **measured mower hitch plate** and
`arm_layer_center`. The center panel has 42 mm ears with roots seated on top
and M6 bolts entering from the free underside. The hitch plate in the views
is schematic, not a Toro drawing. Complete §0/§1 measurements and §2 mock-up
before committing to a full box or powering steering.

**Stack and sequence:**

1. Fit glands/breather in the body; confirm their locknuts clear the layer's 24 mm pass-throughs.
   The two HaLow antenna ports and posts and the GNSS SMA jack are on the reprinted lid (README
   § HaLow antenna port and mount): fit the two N-to-SMA-right-angle pigtails' bulkheads, the posts
   and the GNSS jumper's SMA bulkhead (body hex under the lid in its counterbore, lock washer + nut
   on the lid top) on the bench (that section's steps 1-2).
2. Set the empty one-piece `carrier_77603` carrier in the box (plate on the four boss tops), drop
   an M4 hex nut into the mouth of each of its four plate collars and fit the four box-to-arm-layer M4 bolts UP
   from under the 8 mm layer (head and washer there) through layer, floor, bosses and plate:
   tightening draws each nut into its crush-rib pocket, where it stays. M4 x 35, one washer
   under the head; seal them
   and check nut/thread engagement.
3. Load the boards and carriers as `carrier_77603/README.md` describes: the three tower-side RF leads
   are mated to their boards' U.FLs as the stack is built and their SMA jacks fitted in the printed
   SMA clip, which snaps onto the tower cap. No tray, sleds or stack columns remain. Box removal
   later: undo the four bolts from under the layer and lift the box off; nothing inside is
   unhooked (`carrier_77603/README.md` § Box removal).
4. Fit the camera-tower wall flange, backing strip and foot. Its M5 foot bolts also pass the layer;
   check their grip length with the extra 8 mm.
5. Fit the 3 mm seal cord. Hold the lid about 100 mm above the seal line and screw the lid's three
   SMA-male right-angle plugs onto the SMA clip on top of the tower (by hand, then an 8 mm spanner):
   the +X pigtail onto the Pi joint JA, the GNSS jumper onto JB, the −X pigtail onto the Alta joint
   JC (README § HaLow antenna port and mount, step 3; cables Pi 250, GNSS jumper 150, Alta 300 mm,
   each at least 100 mm longer than its shortest closed route). Lay the slack in its zone, then
   lower the lid and fit the twelve M4 fasteners. Fit the antennas and the outside GNSS cable, and
   tape the N and SMA joints with self-fusing tape (steps 4-8 there). **To open:** untape, take the
   antennas and the GNSS cable off, remove the twelve M4, lift the lid about 100 mm, unscrew the
   three SMA joints at the clip with an 8 mm spanner and set the lid aside; nothing else is
   unplugged (the boards' U.FLs stay mated).
6. Place the center layer under the box flange and integral tongue; align the ball-hole and auxiliary
   holes only if measured. Set the stack on the hitch plate and install correctly rated/length hardware
   using the mower's specified hitch-bolt torque.
7. Re-check the plate edges against the arm roots; verify a positive anti-rotation connection into
   the actual plate/chassis. The auxiliary tongue holes alone only join the box and printed adapter;
   if the plate has no matching holes, do not mistake them for torque restraint.

**Stop-work gate:** no positive hitch anti-rotation path is established in the model. The central
ball-hole fastener alone is not approved for powered steering or rough-ground use. Confirm ground,
reverse/trailer clearance, mounting strength, tower vibration, and all OEM interlocks on the actual
mower. A bridge across a suspended operator platform is not acceptable unless actuator and pivot
move together.

## 7. Camera tower

![tower base on the tongue: wall flange, foot, drain, joint flange with the first segment offered up](view_tower_base.png)
![Full tower with the lower Pi bay and integrated upper stereo print](view_tower_full.png)
![Front-service Pi Camera 2 below the one-piece upper stereo tower](view_camera_stack.png)

### Parts and height

Print the base, required lower `camera_tower_segment` pieces, backing template and terminal cap.
For the cameras print only `camera_pi_housing`, `camera_pi_front_cover`, `camera_stereo_housing`
and `camera_stereo_rear_cover`. The stereo housing includes the former 304.8 mm extension and
34 mm upper station; do not add either former separate print.

The upper stereo body is **100 × 353.8 × 105 mm** in its exported print orientation, including
the cap spigot. The flange-to-flange span is **338.8 mm**. The Pi body is **70 × 95 × 97.6 mm**;
its front cover is **42 × 40 × 3.2 mm**. The existing 70 mm flange and four-M4 pattern are retained.
The two optical axes face −Y, with **368.8 mm** vertical separation.

Use a measured ≥2 mm metal backing strip, six M5 wall fasteners, two M5 foot fasteners and
four M4 bolts/nuts with washers per tower joint. Select lengths from the actual grip.

Set `tower_height` in `enclosure_common.scad` to the required lower Pi lens-centre datum
(default 900 mm), based on your seated sightline. Segment count and length derive from that datum.

### Print and structural limits

Use the exported orientations. Print the integrated upper tower flat, not standing on a flange.
The wide tapered buttress under the stereo bay is part of `camera_stereo_housing`; it replaces
the two thin ties to the mast. Re-slice the updated STL or 3MF rather than reusing old G-code.
Check slicer support under the raised tube, camera bay, gussets and local lugs; keep support off
socket mating faces, lens apertures, gasket tracks and insert pilots wherever possible.
Keep slicer-generated support out of the enclosed USB duct. Inspect the duct bridges in preview
and verify that the actual plug threads through the print before installing the mast.
Check the length against the actual usable bed before printing. Do not print assembly scenes.

The previous **3.7 MPa / FOS 11 / cross-layer FOS 2.9** estimates do **not** apply to the added
height and mass. No stress, fatigue or vibration margin is qualified for this tower. Physically
validate mounting strength and engine-speed vibration before operation, and inspect joints regularly.

### Install the mast and cable route

1. With the box open, put the metal backing strip inside the +Y wall and the base flange outside.
   Fit six M5 wall bolts and two M5 foot bolts through the tongue and sandwich layer.
2. Before joining the upper mast to the Pi housing, feed a pull line from the open rear camera bay
   through the enclosed duct and out of the upper mast's lower flange. Use it to draw the camera-end
   plug up through the mast and into the bay. Route the other end down to the electronics box.
   Feed the Pi CSI ribbon separately through its 20 × 8 mm passage.
3. Fit the Pi housing, combined upper stereo tower, then terminal cap. Fit four M4 fasteners per
   flange. Keep wiring and service slack clear of the spigots and bolt shafts.
4. Seal tower joints and the electronics-box entry with removable gaskets or compatible sealant.
   Leave the base sump drain and web-pocket weep vent open.

Camera Module 2 is **CSI, not USB**. Pi 5 needs a compatible **22-to-15-pin camera cable/extension**.
A passive approximately 1 m CSI run is not proven reliable: demonstrate installed signal integrity
or use a suitable active CSI extender with verified compatibility, power and environmental protection.
The stereo camera uses USB. Geometric clearance is not electrical qualification.

### Install the Pi and stereo cameras

![Pi Camera 2 board mounts to its removable front plate](view_camera_pi_exploded.png)
![Stereo board loads from the rear of the fused upper tower](view_camera_stereo_exploded.png)

**Pi Camera Module 2:** Mount the PCB to the back of the lens plate using its four vendor-pattern
holes. The blind Ø1.6 mm pilots are for plastic-compatible M2 fasteners; select length so the screws
do not bottom out (try M2 × 3 mm with the actual PCB). Plug in the CSI ribbon and stow a loose
service loop. Seat a joined loop of **1.5 mm silicone cord** in the **2.1 × 1.15 mm** track. Secure
the front plate with four M3 × 7 mm screws and washers into matching 5 mm heat-set inserts
(Ø4.0 mm pilot). Verify lens clearance and seal around the barrel, not the glass.

For the ELP stereo, install the matching heat-set inserts before loading the board:

| Joint | Hardware |
|---|---|
| Rear cover | Six M3 × 8 mm bolts, washers, and matching 5 mm long M3 inserts (Ø4.0 pilot) |
| Case to tower | No screws: the case, gussets and upper tube are one solid |
| Cover seal | Closed loop of 2 mm silicone cord in the 2.7 × 1.55 mm groove |

1. With the rear cover off and the cable threaded, insert the camera lenses first with the USB
   socket facing down. Press the board by the lens bases until the spring
   fingers grip both plastic bases and the barrels seat through the openings. The holes are **Ø10.2 mm**
   at **60 mm** spacing; the nominal protrusion is **0.5 mm**. Never press on the glass.
2. Grip the overmold through the rear service pocket and slide it straight up into the socket.
   The full duct accommodates a **12 × 8 × 24 mm** rigid plug envelope, including the strain
   relief. Check actual dimensions before printing, and leave slack without loading the socket.
   Fit the joined silicone cord and tighten all six rear bolts evenly, alternating sides.
3. Seal the front barrel gaps with removable, electronics-compatible sealant, clear of the glass
   and focus threads. To service, remove the rear cover and pull the plug straight down into the
   pocket before withdrawing the camera. Leak-test unpowered; no IP rating is asserted.

First articles: verify actual lens-base geometry, snap retention, cover insert fit, cable routing,
and the image from each camera. Do not force a jammed board or a tight tower socket.

![Integrated stereo camera case and upper tower](view_stereo_case.png)

## 8. Camera, sensors, antenna

Use the Pi front-service and stereo rear-service instructions in §7.
![sensor carrier on tilt foot](view_sensor_tilt.png)

| Part | Where | Notes |
|---|---|---|
| `camera_pi_housing` / `camera_pi_front_cover` | Lower camera station | Front lens/PCB plate and internal CSI passage. |
| `camera_stereo_housing` / `camera_stereo_rear_cover` | Upper tower from Pi flange to cap | Integral tower, snap seats and gasketed rear service cover. |
| `sensor_carrier` (+ `camera_foot` if tilt is appropriate) | ToF: front corners, aimed forward, apertures unobstructed. BME280: shaded, ventilated, away from exhaust. IMU: rigid on the chassis near the middle of the machine, away from servos and high-current wiring. INA3221: not on this carrier — it sits inside the enclosure in `ina_cradle`, snapped onto the compute tower's cap frame (`carrier_77603/README.md`): board flat, parts up, its long edges on printed plastic lips (no drilling, no metal contact), terminals reached from above with the lid off. Adafruit #6062: terminal-block edge on the fixed jaw, header edge under the shoe, I2C through the soldered header with a plugged Dupont lead (its STEMMA QT sockets are blocked in the cradle). Sense leads enter by the −X floor gland and climb the −X box corner to the cradle; the I2C lead goes to the Pi PCA9685's free chain header; both carry enough slack to lift the cradle out over the −Y wall for tower service without unplugging (lengths, routes and disconnect order in `carrier_77603/README.md`) | Blank carrier: drill for the real board, board on insulating spacers, then fix the carrier |
| `antenna_deck` | Highest practical point with a clear sky view — behind/above the seat or on a mast | Strap the antenna through the edge slots; add a ≥100 mm metal ground plane under a patch antenna. Keep the RTK antenna away from the engine ignition lead |

## 9. Cables

- Frame cables enter through glands from below with drip loops. The mast route instead uses the
  rectangular port sealed with a split gasket after threading (§7); keep its sump drain clear.
- `harness_saddle` every ~300 mm along the frame and at every change of direction; M4 into the frame,
  cable tie through the tunnel. No cable within reach of a tyre, belt, lever swing, or the muffler.
- `equipment_saddle` for the Bosch relay bodies and inline fuse holders: two ties per unit, mounted
  where they can be reached to swap a fuse.
- Servo power and signal run separately from GPS/camera cables. Each steering servo is powered from its
  own converter, fused and sized separately, through the steering power relay (one owned HiLetGo; which
  host drives it is unresolved, `docs/2026-10-30-dual-controller-electrical-model.md` §7) — never
  through the PCA9685 V+ terminal or the Pololu VM. The owner-selected design has no watchdog relay.

## 10. Before the first powered test

The earlier tractor acceptance checklist was retired at the owner's request
(`docs/2026-10-30-integrated-hardware-and-control-decisions.md`); the bench procedures are in
`docs/2026-10-30-dual-controller-electrical-model.md` §9. The items this package touches directly:

- Lever return-to-neutral with the linkage fitted, unpowered (§9 step 4). Gate for everything else.
- OEM interlocks untouched: seat switch, PARK crank interlock, PTO rocker; none is emulated or bypassed.
- The owner-selected design (2026-10-30) adds no physical E-stop and no external watchdog. The E-stop
  station in §5 is optional: if it is fitted, it must be reachable from the ground and cut servo power
  and PTO. Without it, stopping relies on the OEM controls and the software stop paths, which are not
  a proven physical shutdown.
- Servo travel calibrated so the adapter/moving plate never drives the lever past its mechanical stops.

Nothing in this folder certifies strength, weather sealing, or safety. It gets the parts in the right
place so those tests can be run.
