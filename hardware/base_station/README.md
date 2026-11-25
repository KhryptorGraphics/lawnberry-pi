# Porch base-station enclosure

One weatherproof box for the porch that holds both base stations:

- **RTK base:** Orange Pi 4 Pro. It carries an RTK base HAT on its header and a HaLow card in the M.2 slot underneath.
- **HaLow AP:** Raspberry Pi Zero 2 W with its HaLow HAT.

The box prints as **one print-in-place job**. The base and lid lie side by side on the bed, already joined by three cone-pin hinges along the front edge, and need no screws or assembly.

Source: `base_station_enclosure.scad` (box), `base_station_mast.scad` (mast), and the
`mount_interface.scad` / `mount_saddle.scad` post interface. OpenSCAD, mm, PETG. Run checks with
`python3 probe_base_station.py`.

**Hinge clearances and clips revised 2026-11-24 after the printed hinges fused. These revisions have not been print-tested.** Print the coupon and the saddle test piece first (see Print order).

### 2026-11-24: hinge release and stronger clips, no layout changes

- Cone-face clearance increased from 0.4 to **0.6 mm**, and axial knuckle-face clearance from 0.5 to **0.6 mm**. The hinge pin radius remains 5.5 mm; its socket wall remains 1.31 mm.
- Skirt clearance increased from 1.0 to **1.35 mm** to cover the resulting 1.046 mm radial play plus 0.3 mm print margin. The front and side skirt walls use 0.35 mm of that allowance internally: their outer faces, the antenna posts, mounting interfaces, ports and board layout do not move.
- Each clip's two tension rails are **6 mm** instead of 5 mm wide; its peg is **9 mm** wide with a **2 mm** keel instead of 7 and 1.2 mm. The finger tab is 1 mm longer. The 24 × 2 mm strap remains flexible: calculated closing strain is 0.57 % and retention is 288 N per clip instead of 238 N.

| Size | |
|---|---|
| Closed | 248 mm wide over the antenna posts × 143 deep (hinge knuckles to the hanger lug) × 50.5. The base is 197 × 117 × 46 and the lid, 206 × 126.2, tops out at 50. The skirt stands 4.5 mm out at the front and sides and 5.4 at the back; the clip straps 7.2 mm; the hanger 11.5 mm behind the back wall. |
| Print pose | 248 × 266.1 × 50.5 mm, fits the 400 × 400 × 490 printer |

## What changed on 2026-11-23, and why

Owner, after the first print: "The tollerences are a tiny bit too tight. When i close the lid cover, the edge of the bottom half of the enclosure catches, and even if you get it closed all the way, it wants to pop back open." / "make the closing clips that keep it closed more robust as well." / "The mounting holes on the enclosure must also be replaced with a print in place solution to attatch to a square post that is between 3.5 inches to 7 inches squared" / "no screws, bolts, or tools should be required".

### 1. Why the lid caught, and the fix

The lid hinges on the **front** edge, so its back edge comes down on an arc, not straight down. On that arc the bottom edge of the back skirt runs about 1 mm *inside* the top back edge of the base: for the last 6° of closing the skirt had to pass **through** that edge.
- The first model had a constant 0.6 mm skirt gap, less than the hinge's own 0.7 mm of play.
- Measured on the as-printed model by `probe_swing.py`: 0.64 mm of interference on the box and 1.05 mm on the coupon (1.19 and 1.61 mm with the lid pushed forward in its hinge play). The coupon is worse because it is shallower, and the coupon is what was test-printed.
- The old checks missed it because the hinge sweep only looked within 42 mm of the hinge.

As revised on 2026-11-24:
- **The inside of the skirt is cut to the shape the base sweeps as the lid closes**, plus clearance. The gap to the back wall grows from 1.35 mm under the lid plate to 2.87 mm at the skirt's bottom edge. It is computed from the box depth, so both sizes clear by the same margin.
- The skirt gap is 1.35 mm all round (hinge play 1.046 + 0.3 for the print).
- The back skirt wall is 4.02 mm at the top and 2.5 mm at its bottom edge; the rain-shield drop is unchanged at 13.5 mm.
- The skirt's inner bottom edge has a 0.8 mm lead-in chamfer at the front and sides.
- The antenna posts did not move: the gap between post and skirt went from 1.4 to 1.0 mm instead.

### 2. Why the clips let go, and the new clips

Each old clip was a 26 mm tab with a 0.8 mm lip on its **inner** face. The gasket pushes the lid up; that load reached the lip 2.3 mm off the tab's centre line, bent the tab outward and peeled the lip off its catch (about 0.03 mm per newton by calculation, so 15–30 N opened it). Both bearing faces also printed as unsupported shelves.

Each new clip is a **flat strap with a window, over a peg**:
- A 24 × 2 mm strap hangs from a tab of the lid plate (an eave) outside the skirt, so it is 34 mm long without cutting the rain skirt.
- A peg on the base wall pokes **right through** the window. The strap's crossbar sits under the peg, so the load runs down the strap's centre line: the strap is simply in tension, with nothing bending it off the peg.
- The peg's underside is a V whose flanks run along the wall, so a load cannot wedge the strap outward.

| Calculated (PETG, assumed strengths) | |
|---|---|
| Strap strain as it rides over the peg (2.2 mm out) | 0.57 %, limit 0.6 % for bending across layers |
| Retention per clip | 288 N. Weakest: the two 6 × 2 mm rails in tension across layers (12 MPa assumed) at 288 N, then the peg root in shear (8 MPa assumed) at 292 N, then the crossbar at 320 N |
| Outward movement of the engaged edge under 40 N of gasket load | 0.27 mm = 12 % of the 2.2 mm engagement, taking the worst case that the load sits a sixth of the strap thickness off centre |
| Sideways push to ride over the peg | about 5 N per clip; the firm push when closing is the cord being squeezed |
| Latch play | 0.5 mm, which leaves 1.0 mm (33 %) of cord squeeze |

### 3. The post mount: hanger and saddle instead of keyholes

The two keyhole ribs are gone. The back wall now carries a **hanger plate** (80 × 24 mm, standing 6 mm off the wall on three webs) with a lug. The post mount presents a **saddle**: the box drops onto it from above and a spring leaf clicks over the lug. No tools either way. The interface, its coordinates, clearances, loads and keep-out are in `MOUNT_INTERFACE.md`; the post clamp itself is a separate part (`post_mount.scad`).

## What changed on 2026-11-13

Owner: "strengthen the base station enclosure, especially the hinges. redesign the antenna ports so that they are completely rainproof and no water that goes down into them will end up inside the enclosure."

**Hinges.** These are dimension changes; no check measures strength.

| | Before | Now |
|---|---|---|
| Knuckle sets | 2 | 3, at x = −62, 0 and +62 |
| Knuckle radius | 5 mm | 7 mm |
| Knuckle lengths (base / lid / base) | 12 / 14 / 12 mm | 16 / 18 / 16 mm |
| Cone pin base radius | 3.3 mm | 5.5 mm: 2.8× the shear area and 1.7× the depth |
| How the lid knuckle hangs | off the 3 mm skirt | on a solid leaf of the lid plate |
| Open stop | the lid rested on the knuckles at 196° | the three leaves land on the base front wall at about 190°, so the open lid rests on solid plastic, not on the pins |

**Rest of the box:**
- walls 3 → 3.5 mm, floor 3 → 3.5 mm, lid plate 3 → 4 mm, skirt 3 → 3.5 mm;
- lid ribs 5 × 2 → 6 × 2.5 mm;
- latch tabs 1.8 → 2.2 mm, at 0.47 % strain (replaced by the strap clips on 2026-11-23);
- the antenna posts sit on a solid bridge block with 45° root gussets.

The base is 3 mm taller (rim 43 → 46), so the skirt still covers the seam by 10 mm where it is notched round the larger knuckles, and by 13.5 mm elsewhere.

**Antenna ports.** These are rainproof by geometry, not by a seal:
1. **Bore:** the antenna's base sits in a snug 14.2 mm bore in the post top. Water that runs down into the bore drains out through a weep hole in the bore floor.
2. **Jack:** the SMA jack points up through the bore floor, held by its nut.
3. **Shaft:** below that floor the post is an **open shaft, not part of the box**. Water that gets past the jack falls straight out of the open bottom.
4. **Cable path:** the pigtail reaches the box through a slot that **climbs 13 mm at 45°** from the shaft into the box, through solid plastic under the lid skirt.
   - Its mouth is above the end of the jack's heat-shrink, so the cable hangs in a drip loop below it.
   - Water cannot climb the slot, so no path leads from the antenna port into the box while the box is mounted floor-down, as designed.
   - The slot is in the dry zone. Its RTV seal only keeps out insects and damp air.

**Antenna bore (owner, later the same day):** "the antenna ports must be the size of the largest hole on the gauge".
- The post bores go from 13.4 to 14.2 mm: `ant_base_d` 13.0 → 13.8, with `ant_fit` 0.4 unchanged.
- The wall round each bore drops from 3.3 to 2.9 mm, still above the 2.5 mm minimum. The posts' outside is unchanged.
- The jack nut's socket may now be up to 13.7 mm across.

## How it keeps the weather out

- **Lid:** caps the box, with a **13.5 mm skirt** hanging over the base walls as the rain shield. The seam sits up under the skirt.
- **Seal:** a **3 mm sponge cord** in the rim groove, under the lid. It stands 1.5 mm proud and is squeezed:
  - 33 % at the clips, since a clip holds the lid 0.5 mm off the rim;
  - at least 15 % at the hinge edge, because the cone hinge has 1.046 mm of radial play;
  - 50 % when the lid is pressed shut on the rim.
- **Clips:** two window straps on the side walls near the back hold the lid down (see the 2026-11-23 section).

| Port | Where | Fitting |
|---|---|---|
| HaLow A, the Orange Pi's M.2 card | bore of the left antenna post, pointing up | SMA-female D-flat bulkhead jack, **200 mm pigtail** |
| HaLow B, the Zero's HaLow HAT | bore of the right antenna post, pointing up | SMA-female D-flat bulkhead jack, 150 mm pigtail |
| RTK antenna lead | floor, back-left, facing down | SMA-female D-flat bulkhead jack |
| Power | floor, back near centre, facing down | 16.2 mm hole for a stock **M16 × 1.5 cable gland** |

- **Antenna spacing:** the two HaLow antennas stand 228 mm apart, more than half a wavelength at 915 MHz.
- **Why the posts are on the sides, not the lid:** the lid swings about 190° on its hinge, and that would flex the U.FL pigtails every time it opens. The posts are part of the base, so the pigtails never move.
- **RTK port:** a screw-on SMA bulkhead jack facing down from the floor, so water cannot pool on it. This is the same jack as the mower's GNSS port (owner decision 2026-11-02, `../mounts/antenna_mount.scad`). Its outdoor joint is taped.
- **Not requested, added because the box needs them:**
  - the power gland hole;
  - the hanger for the post mount (the mount itself was requested on 2026-11-23);
  - a weep hole in each post bore, a deliberate opening outside the sealed box;
  - each post's open shaft bottom, also outside the box;
  - the bore gauge, fit plate and coupon test prints.

  There is no drain hole in the box itself (see Limits).

## Hinge-side GNSS mast (first-article geometry)

`base_station_mast_print.stl` is a separate four-body print set. `base_station_print.stl` remains
the two-body enclosure and adds two 12 x 9.5 x 6 mm lugs on the front hinge face. Each lug embeds
through the 3.5 mm front wall and exposes 6 mm to the carrier; their centers are 45 mm apart.
The rear root spigot aligns the cable exit with the existing SMA-F bulkhead and is not structural.

The 381 mm lower tube runs under the box from the rear SMA-F cable route through the front carrier,
then extends about 278 mm beyond the hinge edge to a reinforced 90-degree elbow. The vertical
381 mm riser reaches about 396 mm above the box bottom. With the mast installed, the carrier is a
physical lid stop at approximately 130 degrees; without the mast, the enclosure retains its full
opening range. The former 45-degree diagonal section is removed.

| Part | Geometry |
|---|---|
| Tube sections (2) | 381 mm each; 40 x 40 mm outside; 4 mm walls; 32 mm lumen. One horizontal under-box section; one vertical riser. |
| Elbow (1) | 90-degree hollow elbow; 40 mm centreline radius; 52 mm reinforced outer bend; 31.2 mm spigots into 32 mm tube sockets. |
| Front carrier | Integral with the lower tube: 50 x 50 x 12 mm collar with a 38 mm throat and 12 x 12 mm support webs; snaps to front lugs and stops the installed lid. |
| Rear cable fitting (1) | 31.2 mm spigot with a 12 mm side exit beside the existing SMA-F bulkhead; cable route only. |
| Top | Solid, flat 50 x 50 mm cap. A 6 mm cable hole sits 20 mm off-centre, outside the tube's 32 mm bore, with an angled passage into the lumen. |

Tube socket clearance is 0.4 mm per face; snap leaves are 1.2 mm thick with 0.8 mm teeth. The
cap hole is sized for the project's generic 3 mm coax envelope, not a measured cable. Confirm the
actual lead and route it before attaching any connector larger than the hole. Retain outdoor-joint
tape at the existing bulkhead.

Process: PETG, 0.4 mm nozzle, 0.2 mm layers. Print the tubes flat, elbow side-down, and root spigot
upright. Envelope: 381 x 321.4 x 78.2 mm on a 400 x 400 x 490 mm usable printer; the 381 mm tubes
leave 19 mm total bed margin. Mast/lid CSG samples are empty every 2 degrees through 128 degrees;
the positive intersection volume is 1.04 mm^3 at 130 degrees and 36.97 mm^3 at 132 degrees.
Minimum positive gap through 128 degrees was not measured. The carrier therefore blocks further lid
opening at about 130 degrees; this geometric stop is not impact/load qualified. Layer-start analysis
found no mid-air islands but does not validate overhangs/bridges; inspect the slicer preview,
especially the 32 mm lumen roof. The 40 x 40 x 4 mm section provides 2.37x section modulus and
3.16x bending stiffness versus the previous ideal 30 x 30 x 3 mm section (same material); these
section comparisons are not an absolute load rating. Wind, fatigue, snap retention, UV life, antenna
adhesive footprint, and cable sealing remain unqualified. Print a joint coupon before outdoor use.

## Print order

0. **`base_station_bore_gauge.stl`**, roughly 20 min: eight post bores in 0.2 steps round the current bore, which is the 4th from the cut corner. **Done 2026-11-13:** the first gauge (12.8–14.2 mm) picked its largest hole, so the bores are now 14.2 mm, and a reprint of the gauge runs 13.6–15.0.
   - Pick the bore your antenna base slides into snugly and can still turn in.
   - If that isn't the current bore, set `ant_base_d` (or `ant_fit`) in the `.scad` so that `ant_base_d + ant_fit` equals it, and rerun the checks.
1. **`base_station_fit_plate.stl`**, roughly 40 min: the box floor with every standoff and floor port.
   - Drop the real Orange Pi, Zero and HaLow HAT on the posts.
   - Push the RTK jack and the gland through their holes.
2. **`base_station_coupon_print.stl`**, roughly 3 h, **and `base_station_saddle_test_print.stl`**, roughly 1 h. Print these two before anything else of the revised design: together they test all three 2026-11-23 changes. The coupon is a 77 × 79 mm box with the same rim, groove, relieved skirt, two clips and a short (44 mm) hanger, **one** hinge set and one antenna post. See "What to check on the coupon" below.
   - Check that the hinge breaks free and swings to its stop.
   - Fit a HaLow jack in the post:
     - push the U.FL end up the 45° slot into the box; the slot is 4.5 × 6.5 mm, so check the plug passes;
     - push the jack up the shaft from below until its thread comes through into the bore;
     - drop the O-ring and nut down the bore and tighten with an 8 mm deep socket of outside diameter ≤ 13.7 mm;
     - screw an antenna on and check that its base turns snugly in the bore.
   - Pour a little water into the bore and watch it leave by the weep hole and the open shaft bottom, not the slot.
3. **`base_station_print.stl`**, the enclosure: one job, two bodies; includes the front hinge-face
   mast lugs. It has three hinge sets; free the lid gently and verify the coupon first.
4. **`base_station_mast_print.stl`**, one separate job, four bodies. The lower tube includes the
   front carrier; fit it to the front lugs, seat the 90-degree elbow and riser, and check the rear
   cable exit beside the SMA bulkhead. With the mast installed, stop the lid at about 130 degrees.

The saddle for the real box is `base_station_saddle_print.stl`; it is the mount half of the interface and normally prints as part of the post clamp. Print it floor-down, exactly as exported.

All of them use the same settings:
- PETG, 0.4 mm nozzle, 0.2 mm layers, **no supports**.
- **Solid floor:** 18 bottom layers (3.5 mm).
- **Walls:** 7 wall loops, 6 top layers.
- **Seam:** rear (away from the hinge).
- **Colour:** white or another light colour (see Limits).

The clip straps stand 45 mm tall and 2 mm thick in the print pose (the lid prints upside down): keep the outer-wall speed moderate so they do not wobble.

## What to check on the coupon (and the saddle test piece)

Lid:
1. Close the lid slowly without the cord, watching the back edge: the skirt must come down over the base's back edge **without touching it**. Then push the lid backward and forward in its hinge play and close it again each way.
2. With the lid shut, measure the gap between the back skirt and the back wall at the skirt's bottom edge: about 3.51 mm on the coupon (2.87 on the box). At the sides and front: about 1.35 mm.
3. Fit a length of cord. Close with a firm push over each clip: each must click. Let go: the lid must stay down.

Clips:
4. Look at each peg from below. Its underside should be a clean V with a 2 mm flat keel. The outer 2.7 mm of that keel is printed in mid-air from one end: if it droops by more than about 0.5 mm the clip will not click; trim the keel with a blade and tell me, and the latch play gets raised.
5. Look at the window in each strap: the edge that sits under the peg is a 5 mm flat between two slopes. It must be straight.
6. Pull up on the back of the closed lid with about 5 kg (a luggage scale under the lid edge): the clips must hold, and the straps must not walk outward.
7. Open each clip by hooking a fingertip behind the strap's free end (below the pad) and pulling it 2–3 mm outward. Note whether there is enough finger room.
8. Flex each strap outward 3 mm ten times: no white stress marks at its root.

Saddle:
9. The spring leaf must be free of the saddle floor all the way round (0.6 mm gap at the bed side). Free it with a blade if the first layers have welded it.
10. Stand the saddle on the bench, lower the coupon's hanger onto the two tongues and press down: it must click. Lift: it must not come off. Reach into the notch in the saddle floor from below, push the leaf's bottom strip back, and lift: it must come off.
11. Rock the seated coupon: play should be under about 0.5 mm in every direction.

Freeing the hinge: let the print cool fully, then rock the lid 10–20° back and forth until all three hinges turn freely, then open it to its stop. The cone-face and axial gaps are both 0.6 mm; verify free movement on the coupon before printing the full enclosure.

## Parts to buy

| Qty | Part |
|---|---|
| 0.6 m | **3 mm sponge** silicone or EPDM cord. **Not solid cord:** solid cord needs about ten times the closing force. The loop is 599 mm. |
| 1 | **U.FL (IPEX1) to SMA-female bulkhead pigtail, 200 mm**, D-flat 1/4-36 thread, for HaLow A. The antenna pack's 150 mm pigtails reach HaLow B only. |
| 2 | SMA-female bulkhead pigtails: one 150 mm from the antenna pack for HaLow B, and the RTK HAT kit's IPEX-to-SMA for the RTK floor jack. **Confirm each is the panel-nut type.** |
| 3 | O-ring about 6 mm ID × 1 mm, or a bead of neutral-cure silicone. Post jacks: under the nut on the bore floor. RTK jack: in the floor seat under its body hex. |
| – | Neutral-cure RTV silicone, to seal the pigtails in the two cable slots (inside the box) |
| 1 | M16 × 1.5 nylon cable gland, IP68, with locknut, sized for your power cable (see Limits) |
| 10 | M2.5 screws, plus the HATs' M2.5 × 11 mm standoffs. Self-tap them into the 2.2 mm post pilots. |
| – | Self-amalgamating tape for the RTK floor joint |
| tool | 8 mm deep socket, outside diameter ≤ 13.7 mm, to tighten the jack nuts down the post bores |

## Assembly

1. **Cord:** press the cord into the rim groove. Butt the ends at the back with a dab of silicone, and add a few dabs along the front.
2. **HaLow jacks:** fit these before the boards.
   - Put the lock washer on the jack, against the body hex.
   - Feed the pigtail's U.FL end into the bottom of the post shaft and up the 45° slot into the box.
   - Push the jack up the shaft, thread first, until its thread comes through the D-hole into the bore. The D-flat stops it turning.
   - Drop the O-ring down the bore onto the thread, then the nut, and tighten with the 8 mm deep socket.
   - Leave the cable a little slack in the shaft so it hangs in a loop below the slot mouth.
   - Inside the box, fill the slot round the cable with RTV.
3. **RTK jack:** feed it through its D-hole from inside, with the O-ring in the floor seat under the body hex. Fit the lock washer and nut outside.
4. **Gland:** fit it from below, with the locknut inside.
5. **Orange Pi:**
   - It goes on the four 12 mm posts on the left, **header to the front**.
   - The 12 mm is for the M.2 card and its U.FL plug underneath.
   - Fit the RTK HAT on its header.
6. **Zero and HaLow HAT:**
   - The Zero goes on the four 4 mm posts on the right, header to the front.
   - The HAT goes on its header, on 11 mm standoffs at its front holes.
   - Its two back holes screw into the two 16 mm posts.
7. **Pigtails:**
   - HaLow A (left post) to the Orange Pi's M.2 card.
   - HaLow B (right post) to the Zero HAT's card.
   - RTK floor jack (back-left) to the RTK HAT.
8. **Close:** press down on the lid over each side clip until it clicks. The strap rides out over the peg and springs back with its window round the peg.
   - **Open:** hook a fingertip behind the free end of a strap (the 5 mm tab below the crossbar, reached from below or from the back), pull it 2–3 mm outward and lift that corner of the lid a few millimetres; the cord holds it up. Do the same on the other side, then lift the back of the lid. It swings forward over the hinge and rests on its three leaves a little past level, about 190°, like a shelf.
9. **Mount** (details in `MOUNT_INTERFACE.md`):
   - Fit the post mount to the post, saddle level, arms pointing away from the post.
   - **Hang:** hold the box level above the saddle, back wall toward the post, and lower it so the two tongues enter the two pockets behind the back wall. Press down until the leaf clicks over the lug. **Floor down:** the post shafts must point down to drain.
   - **Remove:** reach under the back of the box, push the leaf's bottom strip toward the post with one fingertip (through the notch in the saddle floor) and lift the box 25 mm. Unplug the antennas' leads first if they are short.
10. **Outside:**
    - Slide each antenna's base into its post bore and screw it onto the jack, so it stands vertical.
    - Screw the RTK antenna lead onto the floor jack, wrap that joint in self-amalgamating tape, and leave a drip loop in every cable.

## Measure before printing: these are assumptions, not data

1. **Orange Pi 4 Pro holes:**
   - Assumed: 89 × 56 board with the Pi HAT pattern 58 × 49.
   - Holes 3.5 mm from the header edge, at 27.5 and 85.5 mm from the RJ45 end.
   - No published drawing was found. Check it on the fit plate.
2. **Orange Pi USB-C edge:** assumed on the long edge opposite the header, as on a Pi 5, with the plug pointing into the back strip.
3. **Clearance under the Orange Pi:** 12 mm posts assumed for the M.2 card and U.FL plug.
4. **RTK HAT:**
   - Modelled as the Waveshare LC29H(BS) base-station HAT: 65 × 30.5 mm on the header, IPEX antenna socket, with an IPEX-to-SMA cable in its kit.
   - That model is **inferred** from "rtk gps basestation hat", and the size matters only for the clearance probes.
5. **HaLow HAT on the Zero: carrier unknown.**
   - The repo records AP1 as a Zero 2 W with a Seeed WM6108 mini-PCIe card on the SDIO driver, but not which board carries the card.
   - Modelled as a full-size HAT, 65 × 56.5 mm with 58 × 49 holes: its two back holes need the tall floor posts.
   - Heltec lists its HaLow HAT at 90 × 50 mm; a pHAT needs no tall posts. Either moves `hat_holes` and `hat_post_h`.
6. **Pigtail reach:**
   - Routes are estimated at 156 mm (HaLow A), 95 mm (HaLow B) and 118 mm (RTK), against 200, 150 and 170 mm cables.
   - Each estimate counts the slot, the drip loop and the jack's 25 mm of hex and heat-shrink.
   - Confirm on the fit plate and the coupon post.
7. **Cable slot:** 4.5 × 6.5 mm, sized for a U.FL plug of about 3 × 2.5 mm. If yours does not pass, raise `cab_h` or `cab_w` and rerun the checks: the asserts keep the slot climbing clear of its own height.
8. **Antennas and connectors:**
   - The antenna facts come from **reseller listings** for the Amazon item, B0CTXL61LY (Tenmory 915 MHz, 3 dBi, SMA-male, about 193 × 13 mm, 150 mm U.FL to SMA-F cables). The Amazon page itself was not opened.
   - The connector type and whether the antenna swivels are unconfirmed.
   - **Antenna base: set by the bore gauge (owner, 2026-11-13).** The base fits the gauge's largest hole, so the post bores are 14.2 mm: `ant_base_d` 13.8 plus the 0.4 mm `ant_fit`. The listing's 13 mm was its overall width, not the base.
   - The bores cannot go below about 12.4 mm, because the jack washer and an 8 mm socket must fit down them. A base much thinner than 12.6 mm needs a printed sleeve in the bore. Ask for one.
   - **Coupling nut:** if the antenna's SMA nut spins separately from its body, it cannot be turned inside a snug bore. The design assumes you turn the whole antenna to screw it on.
   - The antennas and the RTK lead must end in SMA-male. A TNC-ended survey lead needs a TNC-to-SMA adapter outside.
9. **The HaLow card in the Orange Pi's NVMe slot:**
   - The slot is M-key, which carries PCIe only.
   - The MM6108 mini-PCIe cards (Seeed WM6108, Heltec HT-HC01P) talk SPI/SDIO through their HATs.
   - `../halow/alta-pi/GOAL-halow-stable-mow-link.md` planned the Heltec HaLow HAT on AP2's header instead.
   - **Confirm the card works in that slot** before committing to this layout.

Every one of these is a named parameter at the top of the `.scad`: `opi_holes`, `opi_h`, `zero_xy`, `hat_holes`, `hat_post_h`, `port_rtk`, `port_power`, `tw_y` (where the posts sit along the end walls), `ant_base_d` and `ant_fit` (the post bores), `cab_h` and `cab_w` (the cable slots), `pig_a_len`, `ufl_*` and `gland_hole_d`. Change the value, then rerun the checks.

## Checks (`python3 probe_base_station.py`)

1. **Builds the six STLs** (box, coupon, fit plate, bore gauge, saddle, saddle test piece). It runs `../mounts/check_mesh.py` (read-only) on each:
   - closed solids, bed contact, printer volume;
   - the print-in-place gate: each body reaches the bed, every gap is ≥ 0.35 mm, and no flat overhang hangs over the other body.
2. **Island check on every print.** Each print is sliced every 0.2 mm, and each region of a layer must overlap the layer below. This catches a body's own mid-air starts, which the PIP gate does not look for.
3. **Hinge sweep.** It turns the lid about the hinge in 2° steps and measures how close the lid comes to the base near the axis (within 42 mm of it: this check is about the knuckles).
   - The hinge must stay clear (more than 0.3 mm; the axial knuckle gaps are 0.6) from 6° until 6° before the open stop.
   - The stop must lie past the 180° print pose.
4. **Full-swing check (`probe_swing.py`), added 2026-11-23.** It turns the whole lid from closed to 15° in 0.25° steps and measures, exactly, how far any lid point lies inside the base, and the smallest gap. Four cases: lid as drawn, and pushed the full 1.046 mm back, forward and down in its hinge play. It runs for the box and for the coupon.
   - Pass: no penetration in any case, and at least 0.35 mm of clearance while moving in the as-drawn case. The exact results are printed by each run.
   - It runs twice more, to 20°, with the clip straps moved 2.5 mm outward, as they are while they ride their pegs, and the clip zone included: nothing else in a clip touches anything.
   - And twice more from 18° (straps clear of the pegs) to 184°, just short of the open stop, in 2° steps with the straps as drawn: ribs past the rim, skirt and straps past the antenna posts. Smallest gap 1.0 mm (box), 0.5 mm (coupon).
   - Left out, each for a stated reason: the straps themselves in the first run (they flex by design); the lid plate's underside over the rim (it sits there when closed); the knuckles in the three displaced cases (the cones touch by construction).
   - **Self-test:** `python3 probe_swing.py --coupon -D relief=false` rebuilds the lid with a constant skirt gap and must FAIL (0.68 mm of interference as drawn, 1.22 mm pushed forward). `python3 probe_swing.py --coupon --scad ../base_station_as_printed_2026-11-13/base_station_enclosure.scad` shows the first print's 1.05 mm.
5. **Mount interface** (see `MOUNT_INTERFACE.md`): the hanger and both saddles pass the mesh gate and the island check in their print poses; the box drops 30 mm onto the saddle touching nothing but the spring leaf; seated, it is clear, and moving it 0.6 mm sideways, fore-aft or up hits solid (up: the leaf, and only the leaf).
6. **CSG probes on the closed box:**
   - the lid clears the base, and its plate seats on the rim;
   - both clip straps catch under their pegs when the lid is lifted past the 0.5 mm latch play;
   - the boards, HATs, plugs, jacks with their heat-shrink, the jack nuts, the 13.8 mm antenna bases in the post bores, and the gland all clear the box and each other.
7. **Previews:** `prev_base_station_*.png`.
   - `_tower` is a cut through the right antenna post: bore, jack, open shaft and the climbing cable slot.
   - `_section` is a cut through a hinge.
   - `_clip` is a cut across a clip: eave, strap, window, peg and pad.
   - `_relief` is a side cut through the back: the relieved skirt, the hanger and the saddle.
   - `_mounted` is the box on its saddle from behind; `_saddle` and `_saddle_test` are the saddle prints.

The model also asserts, at compile time:
- **SMA jacks:** panel ≤ 3.175 mm, with at least 5.54 mm of thread left outside for the antenna's coupling nut.
- **Print pose:** the flipped lid lands on the bed, and the lid leaves stay 3.5 mm off the base front wall.
- **Hinge:**
  - the knuckle wall round each cone socket is ≥ 1.2 mm;
  - every hinge set stays on the flat part of the front;
  - the notched skirt still covers the seam by ≥ 9.5 mm.
- **Seal:**
  - cord proud > hinge play + 0.3, with ≥ 0.6 mm of squeeze left at the clips;
  - the squeezed cord stays narrower than the groove;
  - skirt clearance ≥ hinge play + 0.3; back skirt wall ≥ 2.5 mm;
  - the lid ribs clear the rim's swing arc.
- **Rainproof chain:**
  - the cable slot climbs further than its own height, so no level path runs from the shaft into the box;
  - its mouth is above the jack's heat-shrink end;
  - it has 2 mm of solid above it;
  - the heat-shrink end has room for a drip loop.
- **Clips:** strap strain ≤ 0.6 %; retention ≥ 150 N; edge movement under 40 N < 25 % of the engagement; the peg has room fore-aft in the window for the hinge play; the straps clear the antenna posts when the lid swings, and pass 1.4 mm inside the antennas.
- **Mount** (`mount_interface.scad`): leaf strain ≤ 1.5 %; uplift capacity ≥ 100 N; arm, latch and tongue margins for the two 100 N pull cases; the hanger stays under the lid skirt.
- **Posts:** clear of the clips and the corner radius; each bore takes the washer and an 8 mm socket, holds ≥ 5 mm of the antenna base and keeps a 2.5 mm wall.
- **Pigtails:** every route ≤ its cable minus 20 mm.
- **Floor:** the floor jack and the gland clear the posts and the walls.

## Limits

- **Not physically validated.** The first print showed a catching lid and weak clips; the printed hinges subsequently fused. The 2026-11-24 revision widens the hinge and clip fits, but **the revised lid, clips, hanger and saddle have not been printed.** Print the coupon and the saddle test piece first and go through "What to check on the coupon".
- **Strength is calculated, not measured.** Clip retention, peel movement and the mount loads are hand calculations with assumed PETG strengths (40 MPa along layers, 12 MPa tension and 8 MPa shear across layers, E = 1900 MPa). No load test or FEA was run. The hinge and wall changes of 2026-11-13 are dimension increases only.
- **One overhang is not ideal:** the outer 2.7 mm of each clip peg's keel (now a 2 mm wide strip) prints from one end with nothing under it. Everything else that faces down is on the bed, a 50° slope, or a bridge held at both ends.
- **The open lid passes 1.4 mm inside the antennas.** The clip straps stand 7.2 mm out from the side walls; a fatter antenna than the 13.8 mm assumed would be brushed when the lid swings open.
- **Clip finger room is tight:** the strap's inner face stands 5.2 mm off the wall, leaving a 4.7 mm nominal gap behind the strap before it flexes. If that is awkward on the coupon, say so.
- **Rainproofing assumes floor-down mounting.** Mounted any other way, the post shafts no longer drain and the slots no longer climb.
- **Sun:** PETG softens near 80 °C. In direct sun a dark box gets close to that. Print it light-coloured and keep it in the porch shade.
- **The electronics' own heat** (unchecked estimate): about 5–8 W in a sealed 1-litre box runs roughly 11–18 °C above the air outside. The Orange Pi needs its heatsink.
- **Power entry:** a moulded USB-C or micro-USB plug will not pass through an M16 gland, and the two boards need two feeds. Use one of:
  - a bare-ended lead, for example 12 V to a buck converter inside;
  - two thin USB leads with the plugs fitted inside;
  - a larger gland: set `gland_hole_d` to 20.2 for M20 or 25.2 for M25.
- **Condensation:** the box is sealed. If water collects inside, drill a 2 mm weep hole at the lowest front corner of the floor, or fit an M12 membrane vent.
- **Not submersible:** at the hinge edge the cord is squeezed only about 15 %, so there the skirt is the main seal.

## Sources

- [915 MHz antenna listing (Newegg)](https://www.newegg.com/p/0XP-06T7-00514) and [desertcart listing](https://www.desertcart.co.za/products/666140616-915mhz-lora-antenna-indoor-3dbi-gain-omni-sma-male-ipex): Tenmory 3 dBi SMA-male with U.FL to SMA-F cables. The [Tenmory listing](https://www.desertcart.co.th/products/617903514-tenmory-915mhz-lora-antenna-indoor-3dbi-gain-omni-sma-male) gives 19.3 × 1.3 × 1.3 cm, which is the 13 mm the bores assume. These are reseller pages for the ASIN, not the Amazon page.
- [LC29H(BS) GPS/RTK HAT](https://thepihut.com/products/lc29hbs-gps-rtk-hat-for-raspberry-pi) and the [Waveshare wiki](https://www.waveshare.com/wiki/LC29H%28XX%29_GPS/RTK_HAT): 65 × 30.5 mm, IPEX antenna socket, IPEX-to-SMA cable in the kit.
- [Orange Pi 4 Pro (CNX Software)](https://www.cnx-software.com/2025/10/25/35-orange-pi-4-pro-an-allwinner-a733-edge-ai-sbc-with-up-to-16gb-lpddr5-wifi-6/): 89 × 56 mm, M.2 M-key PCIe 3.0 x1 NVMe, 40-pin header.
- [Seeed Wio-WM6108 mini-PCIe](https://thepihut.com/products/wio-wm6108-wi-fi-halow-mini-pcie-module) and [CNX on the WM1302 Pi HAT](https://www.cnx-software.com/2025/03/07/seeed-studio-wi-fi-halow-mini-pcie-module-for-raspberry-pi-add-on-board-for-xiao-boards/).
- [Heltec HT-HC01P datasheet](https://resource.heltec.cn/download/HT-HC01P/Datasheet/HT-HC01P.pdf): mini-PCIe, 50.95 × 30 mm, IPEX antenna.
