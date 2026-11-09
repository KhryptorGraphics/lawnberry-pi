# Print list — Toro 77603 throttle, electronics box and steering-rod update

What to print for the 77603 build after the 2026-11-03 simplification, in order. Every file is
published here as `<name>.stl` (and `3mf/<name>.3mf`, same mesh); print it exactly as exported:
each one is bed-zero in the orientation below. Material: **PETG** for everything listed (ASA
only on a qualified enclosed printer; never PLA). Usable bed 400 × 400 × 490 mm.

**Geometry generated, not physically qualified.** The pieces pass the mesh, print-in-place
(`pip_gate.py`) and envelope gates and every CSG probe; no holding force, snap force, creep or
vibration figure is established. That is what the coupons in step 1 are for.

"PIP n" = a print-in-place piece that leaves the bed as n captive bodies: do not split it, print
it with its 0.4 mm gaps intact (no supports into the gaps), and work each moving part free by
hand before use.

## 1. Gauges and coupons first

Print these, test them, and only then print the parts they qualify.

| # | Piece | Qty | Orientation | What to do with it |
|---|---|---:|---|---|
| 1 | `mg995_lug_gauge` | 1 | flat | lay it on the MG995's ear lugs before printing the head and keeper |
| 2 | `throttle_u_gauge` | 1 | flat | slip it over the mower's throttle lever: the 12.70 × 31.75 mm opening must pass |
| 3 | `rod_fit_gauge` | 1 | flat | a 21.2 mm square passage (the throttle bar's section): try a printed bar in it to see the sliding allowance your printer gives |
| 4 | `pushrod_gauge_0`, `_1`, `_2` | 1 each | flat | steering rod: tight / nominal / loose slide of the 29.1 mm bar in the 40 mm sleeve |
| 5 | `rod_cam_coupon` | 1 | upright, sleeve mouth down (PIP 3) | close the cam on the stub, pull 185 N for 60 s, record slip; 10 cycles; pull to slip |
| 6 | `rod_joint_coupon` + `rod_joint_coupon_spigot` | 1 each | upright, socket mouth down (PIP 2) / tube end down | throttle joint A: insert, close, pull 185 N, then to failure; record play and failure mode |
| 7 | `rod_bar_joint_coupon` + `rod_bar_joint_coupon_bar` | 1 each | upright, socket mouth down (PIP 2) / socket end up | throttle joint B: same test |
| 8 | `pushrod_joint_coupon` + `pushrod_joint_coupon_spigot` | 1 each | upright, mouth down (PIP 2) / as exported | steering section joint: ≥ 1080 N tension and compression on Ø6.6 test pins |
| 9 | `pushrod_rack_coupon` + `pushrod_rack_coupon_bar` | 1 each | upright, mouth down (PIP 2) / lying flat | steering rack lock: same test |
| 10 | `eye_snap_clip` | 2 extra | flat | snap one onto a printed post (step 11) and off again 10 times; check it holds with either leg |
| 11 | `variant_a_carrier` | 1 | flat, cradle bed down | the horn-cradle fit check for ALL five variants: press the real X horn in until both legs click. If the arms do not fit the channels (arm width, tip radius, hub and thickness are TO MEASURE), stop and re-model before printing the other variants |

## 2. Throttle station (right arm head)

| Piece | Qty | Orientation | Notes |
|---|---:|---|---|
| `throttle_arm_head` | 1 | mating face down, as the legacy arm head, with a brim | REPLACES `arm_head_right` for this build; do not print both. 403 mm tall on an 88 mm flange. Its servo cradle fits a 19.05 × 44.45 mm case with the ears 31.75 mm up on the narrow ends (changed 2026-11-06): print the cradle alone first (`openscad -D 'mount_part="cradle_walls"' -o cradle_coupon.stl throttle_77603/mg995_throttle_mount.scad`) and drop the servo in |
| `arm_head_left` (legacy build) | 1 | mating face down, with a brim | the raised left head, 403 mm tall on its 88 mm flange; a left head printed before 2026-11-05 sits 5 in lower (9 in before 2026-11-01): do not use it |
| `servo_keeper` | 1 | frame on the bed, fingers up | one-piece snap keeper for the MG995; resized with the cradle on 2026-11-06 (2.75 mm frame, one crush rib per end ear): reprint |

## 3. Throttle linkage

| Piece | Qty | Orientation | Notes |
|---|---:|---|---|
| `rod_segment_lower` | 1 | upright, socket mouth down (PIP 2) | 336 mm: servo eye on top, joint lever A on the bed; the eye leans 4.48° (`rod_pitch_deg`) so it lies flat on its pin while the rod falls to the lever (changed 2026-11-05): reprint if the measured lever pin lands outside 24 mm below to 33 mm above the modelled height |
| `rod_segment_middle` | 1 | upright, socket mouth down (PIP 2) | 268 mm: spigot A on top, joint lever B on the bed |
| `rod_capture_assembly` | 1 | upright, sleeve mouth down (PIP 3) | 380 mm: sleeve, bar and cam lever; the throttle eye on top; the eye leans 4.48° (`rod_pitch_deg`) so it lies flat on its pin while the rod falls to the lever (changed 2026-11-05): reprint if the measured lever pin lands outside 24 mm below to 33 mm above the modelled height |
| `throttle_u_fitting` | 1 | as exported: mouth and yoke legs on the bed (PIP 2) | the throttle-end capture over the mower's lever |
| `variant_b_carrier` | 1 | flat, cradle bed down | horn variant B |
| `variant_c_pip` | 1 | flat, cradle bed down (PIP 3) | horn variant C: carrier, continuous-radius shoe, cam lock |
| `variant_d_pip` | 1 | flat, cradle bed down (PIP 2) | horn variant D: carrier, captive ball |
| `variant_e_carrier` | 1 | flat, cradle bed down, towers up | horn variant E, lower ear |
| `variant_e_pin_plate` | 1 | plate down, pin up | horn variant E, upper ear (snaps into the towers) |
| `variant_e_bushing` | 1 (+1 spare) | upright | variant E's wear bushing in the rod eye |
| `eye_snap_clip` | 5 (+ the 2 from step 1) | flat | one per snap post: variants A, B, C, D and the U fitting |

All five horn variants are printed for the owner's comparison; no winner is selected. Variant A's
carrier is the step-1 coupon. A kit is the carrier (or PIP) + one clip; E is carrier + pin plate
+ bushing.

## 4. Steering pushrods (lock changed: reprint both sets)

| Piece | Qty | Orientation | Notes |
|---|---:|---|---|
| `pushrod_servo_end` | 2 | upright, lever mouth on the bed (PIP 2) | 468 mm (22 mm longer with the 9 in raise); work the lever through its 90° swing before assembly |
| `pushrod_sleeve` | 2 | upright, lever mouth on the bed (PIP 2) | 406 mm |
| `pushrod_inner` | 2 | lying flat, as exported | 396 mm; the same set serves both sides (left turned 180° about its axis) |

## 5. Electronics box contents (inside the unchanged enclosure body)

| Piece | Qty | Orientation | Notes |
|---|---:|---|---|
| `chassis` | 1 | plate on the bed, panels vertical | 167 × 124.5 × 154.5; the largest print; one piece (the old base is merged into it); the four collars on its plate hold the box nuts |
| `tower_rack` | 1 | shelf on the bed | the Alta + Pi 5 stack anchors on its four bosses with the kit standoffs |
| `tower_cap` | 1 | upside down, frame top on the bed, fingers up | snaps onto the rack's posts and back wall |
| `strap_bay` | 6 | upright as installed (PIP 2) | B1–B6: two relays and four converters; print ONE first and try the largest converter in it |
| `harness_clamp` | 1 | upright as installed (PIP 2) | the automotive harness bundle, 8–26 mm |
| `ina_cradle` | 1 | upside down, jaw lips and bar top on the bed (PIP 2) | INA3221 board 22–32 × 30–38.6 mm |
| `sma_clip` | 1 | upside down, plate top on the bed | the three tower-side SMA jacks |

## 6. Lid antennas (reprinted lid)

| Piece | Qty | Orientation | Notes |
|---|---:|---|---|
| `enclosure_lid` (legacy build) | 1 | as exported | carries the two antenna stations and the GNSS port |
| `antenna_post_left`, `antenna_post_right` | 1 each | lying on the back face, rails up | -X (Alta) and +X (Pi) stations |
| `antenna_grip` | 4 | upright, pull tab up | print with `ant_tube_d_mm` = the MEASURED antenna base-tube OD (25–40; the export is 32) |

## Totals for this list

Profile pieces (all of `hardware_77603_catalog.py`): 32 catalogued pieces, 44 prints including
quantities (5 clips, 6 strap bays, 4 grips), plus the spares named above. From the legacy build:
`arm_head_left`, the three steering-rod pieces × 2, three steering gauges, two steering coupon
pairs and the lid. Everything else of the mower conversion (arm layer, braces, lap-bar clamps,
enclosure body, camera tower and housings) is unchanged by this revision: see `README.md` §
Printable inventory.

## Box bolts (changed 2026-11-03)

The four M4 box bolts are flipped: head + washer under the arm layer, nut in a crush-rib collar on
the `chassis` plate. Fit the nuts once with the chassis empty (drop each into its collar's mouth; its bolt draws it in); after
that the box comes off by undoing the four bolts from below, with nothing inside unhooked. M4 x 35,
one washer under the head (`control_77603/README.md` § Bolts kept).
