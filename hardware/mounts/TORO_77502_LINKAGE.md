# Toro TimeCutter MAX 50 in MyRIDE — pushrod length estimate

Machine: **Toro 50 in (127 cm) TimeCutter® MAX MyRIDE®, model 77502**, Kawasaki FR691V,
twin-lever HG-EZT2200 hydrostatic drive. Operator's manual **3483-555** covers both the TimeCutter
MAX and MyRIDE variants. The serial plate selects the parts catalogue.

**This is an estimate, not a fit.** Toro publishes overall dimensions and assembly drawings
without lap-bar or hitch coordinates. Measure the lap-bar values below before printing rods.

## Result

| Quantity | Estimate | Range carried by the estimate |
|---|---|---|
| Hitch-hole centre → lap-bar clamp pin, fore-aft | **35 in (889 mm)** | 31–39 in |
| Lap-bar clamp pin from mower centreline | **14 in (356 mm)** | 13–15.5 in |
| Clamp pin height | **228.6 mm below** the raised adapter's M6 pin, i.e. level with where that pin sat at the measured station | set by choosing the clamp height on the lever |
| Rod pin span in the fore-and-aft plane | **961.6 mm (37.9 in)** | ≈ 830–1040 mm |
| Rod pin-to-pin length | **963.9 mm (37.9 in)** | ≈ 33–41 in |
| Lateral offset carried by the rod | **67.3 mm** outboard at the lap bar | follows the `lapbar_pin_x_mm` estimate; the clamp point is not measured |
| Built rod skew | **4.00°** | follows the offset |
| Rod fall, servo to lap bar | **228.6 mm** (≈ 13.8°) | follows `servo_station_raise_mm` |

The CAD default uses the estimate. The rod adjusts **216 mm in 12 mm steps** (855.9–1071.9 mm,
19 pockets on the inner bar's print-in-place rack lock), so the clamp point stays a choice inside
the estimated band rather than a reading; re-enter measured values only if the band itself turns
out to be wrong. Between pockets, trim with the servo's software centre offset (at most ±6 mm).

## Basis

- **Measured station:** the servo face is 8¼ in (209.55 mm) left/right of the ball-hole centre and
  1 ft 6 in (457.2 mm) above the plate-top datum (`enclosure_common.scad`). Both servo stations
  are now raised a further `servo_station_raise_mm` = 228.6 mm (4 in on 2026-11-01, 5 in more on
  2026-11-05) so the throttle servo fits below the right one; the lap-bar clamp estimate stays at
  the measured height, so each rod falls 228.6 mm toward the lap bar. The adapter's M6 pin is 55 mm above the shaft at
  neutral face45; the rod eye plane is 78.75 mm outboard of the servo face (the bracket
  half-span plus the printed adapter's pin local X).
- **Toro data:** [model 77502 page](https://www.toro.com/en/product/77502): assembled depth
  80 in, width 61.5 in, height 47 in, 19 in seat, 20 in rear tyres, 3 × 1.5 in tubular frame,
  standard hitch bracket. [Operator's manual 3483-555](https://www.toro.com/getpub/281676): two-axis
  motion-control levers that swing **outward to PARK**, lever height/tilt adjustment by bolts,
  and seat-only MyRIDE suspension adjustment. [Setup instructions 3464-688](https://www.toro.com/getpub/246581):
  the rear hitch bracket bolts beneath the rear frame plate.
- **Photo recognition:** in Toro's straight-front studio image of the TimeCutter MAX, scaled by the
  19 in seat, the lever lower arms meet the fender pods at about ±15–16 in in PARK and run inboard
  toward the seat-front corners. In the 3/4 views, the levers mount at the front of the fender pods,
  ahead of the seat and roughly above the front half of the 20 in rear tyres. The fore-aft
  estimate combines the hitch bracket's rearmost position, the Kawasaki engine bay behind the
  seat, and the seat depth. The 3/4 photographs alone cannot resolve better than about ±4 in.
- **Toro 2026 brochure:** the
  [zero-turn mowers product brochure](https://cdn2.toro.com/en/-/media/Files/Toro/Homeowner/zero-turn-mowers/2026/Toro-2026-Zero-Turn-Mowers-Product-Brochure.ashx)
  lists **77502** in its TimeCutter accessory table, and confirms from Toro's own text that the seat is
  isolated from the machine: *"Patented MyRIDE Suspension System isolates you from the mower frame"*.
  That is the relative-motion hazard below, stated by the manufacturer: the lever clamp is mounted on
  the moving platform while the servo sits on the frame, so fore-aft platform travel becomes a direct
  lever command. The same pages give 19 in seat, 20 × 10 in rear tyres, 5 gal fuel, a tubular frame and
  18,445 ft/min blade tip speed — each matching the datums used here.
- **Documents, verified reachable 2026-10-08.** The unit's own **operator's manual, with the
  illustrated parts lists**, is form **3477-630**: <https://www.toro.com/getpub/282292>, 44 pp,
  covering 77502 from serial 419002102, with Frame, Motion Control and Seat Pan exploded views
  (p5, p23, p37). The mechanics' guide is Toro's **TimeCutter Service Manual, form 3433-938 Rev A**
  (215 pp, 2020 CV generation), reachable as
  <https://images.webfronts.com/cache/frwfhnmtikys.pdf> — vendor-hosted, so treat that URL as
  perishable. Its **Steering Control Box** removal, disassembly and installation (p100, p105, p106,
  p110) is the lever mechanism this linkage drives; chassis/frame views are p55–60, the neutral
  adjustment p165, and torque tables span 79 pages. Those torques are for the **machine's steel
  fasteners** — not a licence for the printed parts, which carry no qualified torque. Toro indexes
  its own service manuals at
  <https://www.toro.com/en-ca/customer-support/commercial-education/service-manuals> (served as
  `media.toro.com/servicemanuals/<id>sl.pdf`); a third-party mirror of the operator's manual is
  manualspro.net/313111. Documents are linked, never committed: they are Toro's copyright.
- **Servo:** the supplied photo matches the listing used in `hardware.md`,
  [ANNIMOS B0C69W2QP7](https://www.amazon.com/dp/B0C69W2QP7/): RDS51150SG, 18-tooth spline,
  165 kg·cm at 12 V, two U-shaped aluminium holders and two aluminium discs. The listing's
  dimensioned drawing gives the 65 × 30 × 48 mm case with the output shaft along the
  48 mm dimension, a 61.4 mm overall axial envelope (case plus the kit's disc), a disc of
about Ø30 mm that the drawing does not dimension, and the **photo-derived six-hole rear bracket** (photo aa8b43) with slots and Ø13.5 opening.

## Basis

- **Measured station:** the servo face is 8¼ in (209.55 mm) left/right of the ball-hole centre and
  1 ft 6 in (457.2 mm) above the plate-top datum (`enclosure_common.scad`), raised 228.6 mm by
  `servo_station_raise_mm`. The crank pin is 55 mm above the shaft at neutral; the rod eye plane
  is 71.9 mm outboard of the servo face (the drawing's 61.4 mm axial envelope plus the crank and
  eye stack).
- **Toro data:** [model 77502 page](https://www.toro.com/en/product/77502): assembled depth
  80 in, width 61.5 in, height 47 in, 19 in seat, 20 in rear tyres, 3 × 1.5 in tubular frame,
  standard hitch bracket. [Operator's manual 3483-555](https://www.toro.com/getpub/281676): two-axis
  motion-control levers that swing **outward to PARK**, lever height/tilt adjustment by bolts,
  and seat-only MyRIDE suspension adjustment. [Setup instructions 3464-688](https://www.toro.com/getpub/246581):
  the rear hitch bracket bolts beneath the rear frame plate.
- **Photo recognition:** in Toro's straight-front studio image of the TimeCutter MAX, scaled by the
  19 in seat, the lever lower arms meet the fender pods at about ±15–16 in in PARK and run inboard
  toward the seat-front corners. In the 3/4 views, the levers mount at the front of the fender pods,
  ahead of the seat and roughly above the front half of the 20 in rear tyres. The fore-aft
  estimate combines the hitch bracket's rearmost position, the Kawasaki engine bay behind the
  seat, and the seat depth. The 3/4 photographs alone cannot resolve better than about ±4 in.
- **Toro 2026 brochure:** the
  [zero-turn mowers product brochure](https://cdn2.toro.com/en/-/media/Files/Toro/Homeowner/zero-turn-mowers/2026/Toro-2026-Zero-Turn-Mowers-Product-Brochure.ashx)
  lists **77502** in its TimeCutter accessory table, and confirms from Toro's own text that the seat is
  isolated from the machine: *"Patented MyRIDE Suspension System isolates you from the mower frame"*.
  That is the relative-motion hazard below, stated by the manufacturer: the lever clamp is mounted on
  the moving platform while the servo sits on the frame, so fore-aft platform travel becomes a direct
  lever command. The same pages give 19 in seat, 20 × 10 in rear tyres, 5 gal fuel, a tubular frame and
  18,445 ft/min blade tip speed — each matching the datums used here.
- **Documents, verified reachable 2026-10-08.** The unit's own **operator's manual, with the
  illustrated parts lists**, is form **3477-630**: <https://www.toro.com/getpub/282292>, 44 pp,
  covering 77502 from serial 419002102, with Frame, Motion Control and Seat Pan exploded views
  (p5, p23, p37). The mechanics' guide is Toro's **TimeCutter Service Manual, form 3433-938 Rev A**
  (215 pp, 2020 CV generation), reachable as
  <https://images.webfronts.com/cache/frwfhnmtikys.pdf> — vendor-hosted, so treat that URL as
  perishable. Its **Steering Control Box** removal, disassembly and installation (p100, p105, p106,
  p110) is the lever mechanism this linkage drives; chassis/frame views are p55–60, the neutral
  adjustment p165, and torque tables span 79 pages. Those torques are for the **machine's steel
  fasteners** — not a licence for the printed parts, which carry no qualified torque. Toro indexes
  its own service manuals at
  <https://www.toro.com/en-ca/customer-support/commercial-education/service-manuals> (served as
  `media.toro.com/servicemanuals/<id>sl.pdf`); a third-party mirror of the operator's manual is
  manualspro.net/313111. Documents are linked, never committed: they are Toro's copyright.
- **Servo:** the supplied photo matches the listing used in `hardware.md`,
  [ANNIMOS B0C69W2QP7](https://www.amazon.com/dp/B0C69W2QP7): RDS51150SG, 18-tooth spline,
  165 kg·cm at 12 V, two U-shaped aluminium holders and two aluminium discs. The listing's
  dimensioned drawing gives the 65 × 30 × 48 mm case with the output shaft along the
  48 mm dimension, a 61.4 mm overall axial envelope (case plus the kit's disc), a disc of
about Ø30 mm that the drawing does not dimension, and the **photo-derived six-hole rear bracket** (photo aa8b43) with slots and Ø13.5 opening.

## Why the rod changed

| Problem in the 500–650 mm rod | Change |
|---|---|
| About 300 mm too short for this machine | 963.9 mm default pin length from the estimate above (936.4 mm at the measured station, 941.9 mm with the 4 in raise of 2026-11-01) |
| Stretched to ~937 mm, the 32 mm tube / 21.1 mm inner bar buckles below the 540 N stall force at a 30 mm horn (margin 0.77) | 40 mm × 5 mm square tube in **two** pieces plus a 29.1 mm inner bar, joined and locked by print-in-place levers with positive teeth (no rod bolts): stepped-section Euler estimate at E = 1.5 GPa **2.18 kN at 941.9 mm, 2.79 kN at 833.9 mm, 1.59 kN at 1049.9 mm** for the 4 in layout; scaled by length to the 9 in layout (servo end 22 mm longer, rack re-centred) about **2.08 kN at 963.9 mm, 2.65 kN at 855.9 mm, 1.52 kN at 1071.9 mm**. The bolted four-piece rod it replaces gave 1.85 kN at 941.9 mm and 1.57 kN at 1046.9 mm in the same model (quoted earlier as ≈ 1.96 kN) |
| Horn pointed along the rod at neutral, so the servo started near dead centre | Printed adapter's clevis holds the M6 pin **up** at neutral face45, within 13.8° of square to the rod (which falls 228.6 mm to the lap bar) |
| Servo fork prongs would collide with the disc and the case | Single eye in the printed adapter's 12 mm clevis gap on an M6 pin in **double shear**; `rod_servo_sweep` sweeps the eye against case, disc and adapter over 0–90° face |
| Planar YZ placement required the lap bar directly in front of the servo | Both pins remain global X; the eye fittings carry a 4.10° built skew |

At the 55 mm **printed adapter design radius**, the stall force is
16.2 N·m / 0.055 m ≈ **295 N**, giving an Euler margin of about **7.1** at the nominal length
and **5.2** at the longest rack setting (about 3.9 and 2.8 against 540 N at a 30 mm horn). The
buckling check counts the inner bar inside the sleeve with the tube, treats the spigot socket as the tube alone, and uses a modulus
assumption; it is not a strength rating. Each lock's holding target is **1080 N** axially in both
directions (2 × 540 N), UNQUALIFIED until the `pushrod_*_coupon` pairs pass a bench pull/push test.
The skew adds an axial thrust of about 0.072 × rod force on each pin. The clevis ears and
shims carry that thrust.

## Measure before printing
1. Neutral: both levers centred (not PARK), seat occupied or loaded to normal riding weight. Set each
   lever's bolt-adjusted height and tilt first; changing either later invalidates these values.
2. Choose the clamp point on each lever where a rod from the **adapter's M6 pin** reaches it and the
   clamp clears grip, PARK swing, seat, fender and deck lift. The CAD assumes the clamp pin sits
   228.6 mm below the raised adapter pin (`servo_station_raise_mm`). Record from the
   **hitch-hole centre**:
   - forward distance to the clamp pin → `lapbar_pin_fwd_mm`
   - distance from the mower centreline → `lapbar_pin_x_mm`
   - height relative to the MEASURED-station crank height (`arm_tip_z` + `servo_crank_r`, i.e.
     228.6 mm below the raised adapter pin) → `lapbar_pin_dz_mm` (0 = the CAD default)
3. On the servo's metal arm/holder, measure the pin hole radius from the output shaft →
   `servo_crank_r`; caliper the case and the disc and set `servo_disc_d` (the drawing does not
   dimension it). 55 mm is a placeholder radius. The eye and rod transition must clear the case,
   disc and adapter over the 0–90° face range; `rod_servo_sweep` and `rod_servo_sweep_band` check
   this for the full radius band. If the kit part is shorter or the sweep fails, use a steel crank
   plate bolted to the disc or reduce `servo_crank_r`, then rebuild.
4. Move each lever fully forward and reverse and record the clamp-pin travel. With a 55 mm crank,
   rotating from face45 to face90 moves the adapter pin about 38.9 mm rearward and 16 mm down;
   the forward bound is symmetric. More travel needs a longer crank and recalculated force.
5. **MyRIDE check:** while the operator rides, measure fore-aft movement of each clamp pin relative
   to the hitch plate. Any fore-aft platform motion becomes a direct lever command because the
   servos mount on the frame. The rod falls about 6.2° from the raised crank, so vertical motion
   now couples too: 25 mm of vertical platform travel changes the span by about 2.7 mm. Fore-aft
   motion still couples one-for-one. Stop if either is more than a few millimetres.
6. Enter the values, run `python3 hardware/mounts/build_printables.py`, and print only if every
   rod assert and fit check passes.

Routing past the engine, muffler, belts and seat platform cannot be checked from Toro's published
data. Keep ASA well away from the muffler and exhaust heat.
