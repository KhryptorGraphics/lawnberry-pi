# Printing and fitting the mounts

What to print, with which settings, in which order, and what to check on the mower before
anything is powered. It sequences the repository's own documents; it adds no figure to them. The
sources are [`hardware/mounts/README.md`](../../hardware/mounts/README.md) (dimensional evidence and the
printable inventory), [`hardware/mounts/INSTALL.md`](../../hardware/mounts/INSTALL.md) (where each part goes),
[`hardware/mounts/PRINT_LIST_77603.md`](../../hardware/mounts/PRINT_LIST_77603.md) (the 77603 print list) and,
for the base-station box, [`hardware/base_station/README.md`](../../hardware/base_station/README.md) with
[`ROUND_POST_MOUNT.md`](../../hardware/base_station/ROUND_POST_MOUNT.md) (round pole) or
[`POST_MOUNT.md`](../../hardware/base_station/POST_MOUNT.md) (3.75 in square post). It is GOAL steps
5.1 and 5.4.

**Nothing has been printed or fitted.** Every part passes the repository's mesh, print-in-place and
clearance gates; the documents say in so many words that this is geometry, not strength, creep,
ingress or powered-steering qualification. Every result row below is blank. The one exception is the
base station: the owner printed earlier revisions of its box and round-pole clamp, and that clamp's
front jaw broke under load (2026-12-20). The parts named here replace them.

**What it touches.** A printer, then the mower **unpowered**: the hitch plate, the two lap-bar
levers and the throttle lever, the electronics box and the camera tower; and, at the porch, the
base-station box on its pole or post. No cable is connected to a live supply at any step on this page.

## Before anything is printed

1. **The mower is a 77603, the CAD evidence is partly a 77502's.** The mount README opens with
   "the target is the Toro TimeCutter MAX 50 in MyRIDE, model 77502" and its rod length, lap-bar
   clamp point and hitch-plate envelope are **estimates** from that model
   ([`TORO_77502_LINKAGE.md`](../../hardware/mounts/TORO_77502_LINKAGE.md)); the owner's mower is the 77603
   (decision D1). Confirm the serial plate and measure the machine. Plate dimensions remain
   unverified.
2. **Slicer bed.** The print list uses a usable volume of 400 x 400 x 490 mm; the README builds
   against the user-stated 420 x 420 x 500 mm. Measure your printer's real usable volume and use
   the smaller figure until you have.
3. **Material: the two documents differ, and neither is qualified.**

   | Document | Says |
   |---|---|
   | `PRINT_LIST_77603.md` | **PETG for everything listed**; ASA only on a qualified enclosed printer; never PLA |
   | `README.md`, "Printing and verification" | ASA preferred; assess PETG's temperature and creep; no PLA for loaded or heat-exposed mounts; start around 0.2 mm layers, at least 5-6 perimeters and solid fastener lands |

   Both call these **starting settings, not a qualified process**. Use metal load spreaders and
   never tighten to an invented universal torque. Which material goes on the mower is the owner's
   decision; record the one used in every row.
4. **Print exactly as exported.** Each STL is bed-zero in its print orientation; use `<part>.stl` or
   the matching `3mf/<part>.3mf` (same mesh). Never print an assembly view as one fused part. Re-slice
   after any rebuild: an old G-code or an old saved slicer project can silently hold a superseded
   part. A slicer project saved in `hardware/mounts/` is audited, not rewritten, by the build.

## The settings the repository states

| Topic | Statement |
|---|---|
| Layers and walls (mounts) | about 0.2 mm layers; at least 5-6 perimeters; solid fastener lands (starting values) |
| Print-in-place pieces ("PIP n" = n captive bodies) | do not split them; keep their 0.4 mm gaps; **no supports into the gaps**; after printing work every moving part free by hand, never cut or drill it free |
| Tall rod prints (`pushrod_servo_end` 468 mm, `pushrod_sleeve` 406 mm) | upright, lever mouth on the bed, **brim on both**; `pushrod_inner` lies flat |
| Camera tower and masts | the integrated stereo tower and the mast segments print **lying flat**, never standing on a flange for appearance |
| Half-jaw sway braces | lying flat with the bar along bed Y; the jaw touches the bed, the web and end land are raised: **supports under the raised web, end land and jaw return**; inspect and clear every nut slot |
| Camera housings | supports under raised tube, camera bay and local lugs; none on socket mating faces, lens apertures, gasket tracks or insert pilots; none inside the enclosed USB duct |
| Hardware | steel M6 nuts at the arm roots, M5 and M4 steel nuts in their slots; M2.5 steel through-bolts at the servo; never a printed thread in a load path |
| Base-station box, lid, pin, power box, mast (`hardware/base_station/`) | PETG, 0.4 mm nozzle, 0.2 mm layers, 18 solid bottom layers, 7 wall loops, 6 top layers, seam at the rear, a light colour; no supports **except** under the two lids (top-up), the mast's three upright tubes (with an outer brim on each) and, where needed, the base's recess roofs |
| Base-station round-pole base and keys | solid infill over the jaw, the end rear posts' bridges and the first 60 mm of floor in front of the back wall (the strength figures assume it); keys solid; no supports or brim in the racks, the rails, the pole seat, the mast slot or the power box slots |

## Print order

Coupons first: each one is the test that releases the part it qualifies. **Do not print a loaded
part before its coupon passes its fit check below.**

### 1. Gauges and coupons

From the print list and the mount README's "Start here". Quantities are 1 unless noted.

| Piece | What the pass check is |
|---|---|
| `hitch_gauge` | mates with the mower's actual hitch bolt and hole without force; set the enclosure `hitch_hole_d` from the measurement |
| `arm_layer_gauge` | all three holes align with the enclosure tongue pattern only; it does **not** validate anti-rotation into the mower's plate |
| `fit_gauge_2` | the six M2.5 screws pass its slots and the O13.5 opening on the **purchased** servo's stationary bracket |
| `servo_adapter_gauge` | on the servo's moving crossplate; its arrow marks the row that faces the clevis. If it fits only turned 90 degrees, stop and re-model |
| `lapbar_clamp_insert_0` to `_4` | the sleeve that slips over the actual steering bar is the size to use (20 / 22.2 / 25.4 / 28.6 / 30 mm bar OD); no calipers |
| `pushrod_gauge_0` to `_2` | the 29.1 mm inner bar slides in the 40 mm sleeve without binding at the chosen fit |
| `mg995_lug_gauge` | lays on the MG995's ear lugs before the head and keeper are printed |
| `throttle_u_gauge` | slips over the throttle lever: the 12.70 x 31.75 mm opening must pass |
| `rod_fit_gauge` | a 21.2 mm square passage; try a printed bar in it to see the printer's sliding allowance |
| `rod_cam_coupon` | close the cam on the stub, pull 185 N for 60 s and record slip; 10 cycles; then pull to slip |
| `rod_joint_coupon` + `rod_joint_coupon_spigot` | throttle joint A: insert, close, pull 185 N, then to failure; record play and failure mode |
| `rod_bar_joint_coupon` + `rod_bar_joint_coupon_bar` | throttle joint B: the same test |
| `pushrod_joint_coupon` + `pushrod_joint_coupon_spigot`, `pushrod_rack_coupon` + `pushrod_rack_coupon_bar` | steering locks: each pair locked, pulled and pushed axially on O6.6 test pins; the lever closes by hand with the tooth fully home; each pair holds **1080 N** (twice the roughly 540 N servo stall) in tension and in compression with no tooth shear, pocket tear-out, lever opening or lasting slip. Until both pairs pass, the rod locks are unqualified |
| `eye_snap_clip` (2 extra) | snap onto a printed post and off 10 times; holds with either leg |
| `variant_a_carrier` | the horn-cradle fit for all five horn variants: press the real X horn in until both legs click. If the arms do not fit the channels, stop and re-model |
| `carrier_coupon` (PIP 2), `carrier_fit_plate` | the coupon: try every screw in it; the fit plate: lay the Pi 5 or Alta, a PCA9685 and the Pololu on their outlines and look through the holes |

### 2. Throttle station and linkage (right arm head)

`throttle_arm_head` (replaces `arm_head_right`; never print both; brim; 403 mm tall; print its
cradle alone first and drop the servo in), `servo_keeper`, `rod_segment_lower`, `rod_segment_middle`,
`rod_capture_assembly`, `throttle_u_fitting`, the five horn variants (`variant_a_carrier`,
`variant_b_carrier`, `variant_c_pip`, `variant_d_pip`, `variant_e_carrier` with `variant_e_pin_plate`
and `variant_e_bushing`) and `eye_snap_clip` (5 more). The print list prints all five horn variants
for the owner's comparison; no winner is selected. Orientation and notes per piece are in
`PRINT_LIST_77603.md`, sections 2 and 3.

### 3. Steering pushrods

`pushrod_servo_end` x 2, `pushrod_sleeve` x 2, `pushrod_inner` x 2 (one set serves both sides, the
left turned 180 degrees about its axis). The default rod is a **963.9 mm estimate**; measure the
lap-bar clamp point and lever travel first (`TORO_77502_LINKAGE.md`) and set `lapbar_pin_*` in
`enclosure_common.scad` and rebuild before printing rods.

### 4. Arms, clamps and the rest of the conversion

The unchanged parts of the conversion: `arm_layer_center`, `arm_layer_left` and `arm_layer_right`,
`arm_head_left` (the legacy build's raised head, 403 mm tall), the six handed `arm_brace_bar_*`
pieces, the `lapbar_clamp_anchor` and `lapbar_clamp_cap` for each side plus two sleeves per side of
the chosen size, `estop_bracket` and `estop_contact_cover` (optional; the owner's design has no
physical E-stop), `servo_adapter_left` and `servo_adapter_right`, `enclosure_body`, `enclosure_lid`,
the camera tower pieces and the four camera housings. The full table with quantities and hardware
is "Printable inventory" in `hardware/mounts/README.md`.

### 5. Electronics box contents and lid antennas

`carrier_inset_print` (PIP 4, 387 x 258 x 141 mm; the whole carrier in one job, every riser up),
`enclosure_lid` (the legacy lid carrying the two antenna stations and the GNSS port),
`antenna_post_left` and `antenna_post_right`, and `antenna_grip` x 4 (print with `ant_tube_d_mm`
set to the **measured** antenna base-tube OD, 25-40 mm; the export is 32). Print list section 5
and 6 give orientation.

### 6. The base-station box, clamp and mast (porch)

Print order from `hardware/base_station/README.md`: `base_station_bore_gauge.stl` first (about
20 minutes: pick the bore the antenna base slides into snugly), then
`base_station_fit_plate_no_pad.stl` (the insert the boards stand on: put the real boards on its
posts), then the coupons (`base_station_coupon_print.stl`, `base_station_coupon_lid_print.stl`,
`base_station_coupon_pin_print.stl` and, for a square post, `base_station_saddle_test_print.stl`,
about an hour), and only then the base for your mount, with its clamp:

- **Round pole** ([`ROUND_POST_MOUNT.md`](../../hardware/base_station/ROUND_POST_MOUNT.md)): the
  base carries the clamp's front jaw. Measure round the pole, then print one row of this table and
  two `round_post_mount_key_print.stl`. Rear jaws and keys printed before 2026-12-20 do not fit.

  | Round the pole | Base | Rear jaw |
  |---|---|---|
  | 7.60 in | `base_station_round_8in_print.stl` | `round_post_mount_8in_rear_print.stl` |
  | 10.925 in | `base_station_round_11_5in_print.stl` | `round_post_mount_11_5in_rear_print.stl` |

- **3.75 in square post** ([`POST_MOUNT.md`](../../hardware/base_station/POST_MOUNT.md)):
  `base_station_print_no_risers.stl` and the post clamp halves `post_mount_frame_print.stl` and
  `post_mount_mechanisms_print.stl` (one of each; do not mix with older halves).

Either mount then needs `base_station_lid_print.stl`, `base_station_pin_print.stl`, the power box
`base_station_power_box_print.stl` with its `base_station_cord_keeper_print.stl` and, as one
separate job, `base_station_mast_print.stl` (6 bodies; its lower tube stands 457.2 mm tall). The
insert is laid out for an Orange Pi 4 Pro and a Raspberry Pi Zero 2 W with the RTK base HAT and a
HaLow HAT. Both are in use today: the Orange Pi is the Pi 5's access point, the Zero the Alta's
access point and the RTK base ([`docs/halow-topology.md`](../halow-topology.md)).

## Build and verify the files (engineer, needs OpenSCAD)

These regenerate and check the geometry; they print nothing and touch no hardware. They need
`openscad` installed and were not run for this page.

```bash
python3 hardware/mounts/build_printables.py          # rebuild every variant, check mesh, bed-zero, size, publish STL + 3MF
python3 hardware/mounts/preflight_77603.py           # render each catalogued 77603 piece, report ALL failures in one pass; publishes nothing
( cd hardware/base_station && python3 probe_base_station.py )   # both boxes, lid, power box, mast: meshes, hinge sweep, clips, clearances, dead loads (about 35 min)
( cd hardware/base_station && python3 probe_round_post_mount.py )   # the round-pole clamp: pole fit, key capture, wedge closure and release
( cd hardware/base_station && python3 probe_post_mount.py )    # the post clamp: square fit, rail capture, saddle, enclosure descent
```

`hardware/mounts/validation.json` records the result of the last full build (source hashes,
dimensions, topology, fit probes, the verdict on each saved slicer project: `current`, `stale`,
`no_source` or `unreadable`). Re-slice from `3mf/<part>.3mf` whenever a project is not `current`.
OpenSCAD's STL export is not byte-reproducible, so compare recorded **dimensions**, not file hashes.

## Fit checks, in the order the parts go on

Run [`INSTALL.md`](../../hardware/mounts/INSTALL.md) section by section. Before **any** of it:

- Engine off, key out, spark-plug lead off, battery negative disconnected, blade off, levers in
  PARK, wheels chocked, level ground. All tests unpowered.
- Identify the mower serial and its manual; find out whether the operator platform moves relative
  to the chassis and locate both lap-bar pivots. If the seat or platform and the pivots move
  relative to the arm-mounted servos, **stop**: this fixed-frame layout does not accommodate that.
- Measure the hitch hole, plate width, depth and thickness, surrounding edges, and each lap-bar
  tube OD; edit `hitch_hole_d`, `hitch_plate_width_mm`, `hitch_plate_depth_mm` and
  `hitch_plate_t_mm` in `enclosure_common.scad` before printing the layer.

| INSTALL section | Fit it | Check | Stop-work condition |
|---|---|---|---|
| 2 Sandwich layer and arms | offer the layer, box, glands, tower feet and cables to the plate; four steel M6 nuts per root slid in the side slots, four M6 bolts per arm up from beneath; heads on the four-M6 flanged lap; the sway bars last, from +Y | the added 8 mm layer against the actual hitch fastener engagement; all eight root seats accessible and no part entering the mower plate; both head flange faces fully seated with the spigots located (preload never pulls a floating head in); `fit_gauge_2` proved on the servo before heads are printed | jaw slip, pad cracking or nut pull-out |
| 3 Lap-bar clamps | half-sleeves into the clamp halves, close on the bar, four M5 bolts per side with broad washers | clamp clear of lever grip, pivot sweep, PARK, seat, tyres, belts, lines and deck lift; yoke pin axis aligned to the rod eye, never forced tilted; hand-test slip, look for whitening or cracks | any slip or cracking; the OEM bar is never drilled |
| 4 Rods | section joint closed flat with its tooth home; length set by choosing a rack pocket (setting 9 = 963.9 mm, 19 settings 12 mm apart, 855.9-1071.9 mm); at most +-6 mm taken out by the servo's software centre trim | with servos unpowered, hand-cycle the 45-degree neutral face, the 90-degree full-reverse face and outboard PARK; remove a pin to verify manual release; every lever flat on the tube with its tooth home, **every session** | any binding, slip, interference, a failure to self-centre, a lifted lever or whitening at a tooth |
| 5 E-stop (optional) | on a frame rail at the rear or side, reachable from the ground without leaning in | hit it by walking up to the parked mower | not on the deck or where knees or debris hit it |
| 6 Enclosure and hitch plate | glands, carrier, lid with the three SMA joints, tower foot bolts through the layer, then the stack on the hitch plate with correctly rated hardware | re-check plate edges against the arm roots; **a positive anti-rotation connection into the actual plate or chassis must be verified**; the auxiliary tongue holes alone are not one | **no positive hitch anti-rotation path is established in the model**: no powered steering or rough ground until it is |
| 7 Camera tower | metal backing strip, six M5 wall bolts, two M5 foot bolts through tongue and layer, four M4 per flange joint; pull line through the stereo duct before joining the mast | measured sightline for `tower_height`; stereo housing plug threads through the duct; lens-tip protrusion about 0.5 mm; image checked from each camera; passive CSI run of about 1 m **not proven reliable** until shown in the installed system | a jammed board or a tight socket is never forced |
| 8-9 Sensors and cables | sensor carrier, antenna deck, glands from below with drip loops, `harness_saddle` about every 300 mm | no cable within reach of a tyre, belt, lever swing or the muffler; servo power run separately from GPS and camera cables | |

Quantities, bolt lengths ("choose the length from the real stack") and the two long-form warnings
are in `INSTALL.md`; this table is the sequence and the checks.

### Before the first powered test (INSTALL section 10)

- **Lever return-to-neutral with the linkage fitted and unpowered is the gate for everything
  else:** it is item 10 of [`docs/runbooks/safety-acceptance.md`](safety-acceptance.md), run first.
- OEM interlocks untouched: seat switch, PARK crank interlock and PTO rocker; none is emulated or
  bypassed.
- Servo travel calibrated so the adapter or moving plate never drives a lever past its mechanical stops.
- A valid mesh or a clean hand fit is **not** a strength certification. The 12 V stall rating is
  165 kg-cm (about 16 N-m): roughly 295 N at the 55 mm adapter pin radius and about 540 N at a
  30 mm horn. That is a hazard estimate, not a permitted operating force.

### Base-station box on its pole or post (GOAL step 5.1)

Print the bore gauge, the insert and the coupons first (with the saddle test piece for a square
post), then check on the coupon (the full list is "What to check on the coupon" in the base-station
README): the lid closes over the back edge without touching it, in the hinge play both ways; the
skirt gap is about 3.83 mm at the coupon's bottom edge and about 1.7 mm at the front and sides; each
clip clicks and the lid stays down; the pin slides in from the left and snaps past the last knuckle,
and pulls out with the prongs squeezed; pull up on the back of the closed lid with about 5 kg: the
clips hold and the straps do not walk outward; open and close ten times with no white stress marks
at a clip root. Pour water into a post bore and watch it leave by the weep hole and the open shaft,
not the slot. For a square post, check too that the saddle's spring leaf is free of its floor all
the way round, and that the hanger clicks onto it, lifts off only by pushing the leaf, and rocks by
under about 0.5 mm.

**Round pole.** The box is half of the clamp, so the empty base goes on the pole first, with its
five antenna jacks already fitted: no insert, power box or mast yet. Establish a **positive lower
stop**, hold the jaw's seat against the pole with the box level, put the rear jaw on the far side and
press the two keys down by hand, alternating sides, until both pawls latch and the box does not move
on the pole. If it slips with both keys seated, or a key binds before its pawl latches, take it down;
do not hammer the keys. Use an independent safety tether wherever a fall could cause harm. Before the
box goes up for good, load it on the pole at least as hard as the load that broke the previous front
jaw.

**Square post.** Fit the post clamp to a 3.75 in (95.25 mm) square post: measure both axes at the
mounting height first (the opening is 96.85 mm); establish a **positive lower stop** before hanging
the box; the collar does not tighten and the latch tabs are not a stop; use an independent safety
tether wherever a fall could cause harm; the two halves meet with both tabs clicking; lower the box
onto the saddle with it unloaded and check the latch engages.

**Wind.** The mast's 35 m/s gust is calculated only as far as the dock; the box-to-clamp joint and
the grip of either clamp were **not** checked for the mast's 48 N-m twist
([`MOUNT_INTERFACE.md`](../../hardware/base_station/MOUNT_INTERFACE.md), "Not checked").
Take the mast down ahead of high winds. The RTK base's locked position holds only while its antenna
stays where it was surveyed. The base cannot tell that the antenna moved, and its checks pass all
the same, so a mast taken down and put back needs its new position before its corrections are used
([`rtk-base.md`](rtk-base.md), "When the base moves").

## Result rows

| Item | Material / settings used | Gauge or coupon result | Date | Operator |
|---|---|---|---|---|
| `hitch_gauge` on the hitch bolt | | | | |
| `arm_layer_gauge` on the tongue | | | | |
| `fit_gauge_2` on the purchased servo | | | | |
| `servo_adapter_gauge` on the moving crossplate | | | | |
| Lap-bar sleeve size chosen (`lapbar_clamp_insert_?`) | | | | |
| `pushrod_gauge_?` chosen fit | | | | |
| Steering lock coupons, tension / compression at 1080 N | | | | |
| `carrier_coupon`, `carrier_fit_plate` | | | | |
| Section 2 fit: arms, heads, sway bars | | | | |
| Section 3 fit: lap-bar clamps, slip test | | | | |
| Section 4 fit: rods hand-cycled through neutral, reverse and PARK | | | | |
| Section 6 fit: hitch anti-rotation path (stop-work until present) | | | | |
| Section 7 fit: tower, cameras, image from each | | | | |
| Base-station coupon checks 1-8 (9-11: square post only) | | | | |
| Round-pole base on its pole, lower stop, both keys latched, load test | | | | |
| Post clamp on the 3.75 in post, lower stop, latch | | | | |

## Undo

Everything on this page is unpowered and reversible: undo the bolts in the reverse order (the
box comes off by undoing the four M4 bolts from under the layer; nothing inside is unhooked), pull
the two rod pins and lift each lock lever past its over-centre point to remove a rod. On a square
post, take the base-station box off its saddle by pushing the leaf's bottom strip toward the post and
lifting about 25 mm, after unplugging short antenna leads. On a round pole, take out the mast, the
power box and the insert, support the box, pull each key's pawl outward and slide the key up, then
lift the rear jaw and the box away. Nothing here drills the OEM bar or the mower.
