# Porch base-station enclosure

One weatherproof box for the porch that holds both base stations:

- **RTK base:** Orange Pi 4 Pro. It carries an RTK base HAT on its header and a HaLow card in the M.2 slot underneath.
- **HaLow AP:** Raspberry Pi Zero 2 W with its HaLow HAT.

The box prints as **three parts**: the base (floor down, no supports), the lid (top-up, **on supports**) and one printed hinge pin. Slide the pin through the nine knuckles of the three hinges along the front edge; it snaps in, so no screws or tools are needed. Until 2026-11-27 the box printed in place; the antenna hood on the lid ended that.

Source: `base_station_enclosure.scad` (box), `base_station_mast.scad` (mast), and the
`mount_interface.scad` / `mount_saddle.scad` post interface. OpenSCAD, mm, PETG. Run checks with
`python3 probe_base_station.py`.

**Lid antenna port and pin hinge added 2026-11-27, and later that day the port made more weatherproof, the clips strengthened and the post connection strengthened; hinge, seal and latch geometry revised 2026-11-25. None of these revisions has been physically print-tested.** Print the coupon and saddle test piece first (see Print order).

### Current lid: drained and sealed antenna port, flush clips

- The SMA seat is raised above a sump with three 4 mm outlets. A sloped tray under the jack
  spills water outside the lid, ahead of the seal. The 6 mm U.FL passage now ends in a keyed
  Ø8.4 × 6 mm sealant well at the top of the standpipe. Install the SMA O-ring and fill the
  well around the pigtail. The hood and drip loop are backups, not substitutes for either seal.
- The clips occupy the lid's outer edge instead of standing apart from it. Their upper spans
  are 3.6 mm thick with wider root feet; the 0.65 mm spring clearance is recessed behind each tab,
  outside the rain seal. The base, catches, hinge and gasket are unchanged. Reprint only the lid
  and coupon lid if you already have the option A base and pins.

### 2026-11-27 (later): more weatherproof lid port, stronger clips

Owner: "edit the antenna port on the enclosure lid to be more weatherproof" and "strengthen the tabs on the sides of the enclosure cover significantly".

- **Lid port.** The chamber in front of the jack was open for 30 mm below a 3 mm drip lip, and the cable pipe's mouth stood only 9 mm above the floor. Rain blowing in at more than about 44° from vertical could reach the open bore, and the pipe is the port's only way into the box. The drip lip is now a 2 mm **front curtain** that hangs from the roof's front edge to 3.5 mm above the pipe lip. The **pipe lip** is 16 mm above the chamber floor instead of 9, so the pigtail's drip loop rises 9 mm to it instead of 2. Straight-on rain moving downward through the 19.5 mm opening under the curtain, at up to 75° from vertical, meets the pipe's outside wall below its mouth. A new CSG gate checks that the lid shades the whole top of the pipe from rain at 45°, 60° and 75° from straight in front, and at 60° from 30° to either side; with the old drip lip it fails, as it should. The curtain and pipe stay inside the old hood outline; the mast stop and the floor drain path are unchanged (re-checked). The 19.5 mm opening is tighter than the old 30 mm one for fitting the jack and for clearing the chamber's supports: check both on the coupon.
- **Lid clips (option A, owner's choice):** both halves of each latch were enlarged for about 1.5× the
  hold. The lid straps are 25 × 2.8 mm instead of 2 mm, with 3.35 mm ribs beside the window and an
  8.6 mm full-thickness crossbar under it. They hang 56 mm from roots raised 22 mm above the lid top,
  so the thicker strap still releases at a modeled 0.56 % root strain (3.0 mm nominal travel plus
  axial play and a 0.3 mm print allowance). On the base, each peg pokes 0.8 mm further out and its
  vertical land is 8.3 mm instead of 5.5, so its root no longer limits the latch. The side antenna
  posts sit 0.65 mm further out so the thicker straps still pass 1.5 mm inside the antennas; their
  cable slots climb at 44° instead of 45° to keep the drip loop. Calculated hold: **742 N per clip,
  up from 484 N** (1.53×), limited by the window rails (strap 840, crossbar 1023, root 887, peg 745).
  These are PETG calculations, not a tested load rating. Reprint the base, the lid and the coupon.

### 2026-11-27: lid antenna port and assembled pin hinge

Owner: "two of the new antenna ports are clumped together. move the inner one to the middle of the opposite side of the box on the side where the hinges are on top of the lid with an overhang for waterproofing with a port for the antenna wire to enter the enclosure while maintaining weatherproofing". The owner chose a hood that is part of the lid, with the lid printed on supports and assembled pin hinges, over a separate clamped hood.

- The rear post at x = 56 (25 mm from the one at x = 81) is gone. The rear posts are at x = −72 and +81.
- **Lid antenna port:** a hood on the lid top, centred on the hinge side, 50.4 mm tall. The antenna base sits in a 14.2 mm bore with a forward weep hole. The SMA jack points up through a panel at the bore floor. Below the panel is a chamber that opens forward, under a front curtain, beneath the roof; the roof's front overhangs the hinge edge by 6.5 mm. A 6 mm cable pipe rises 16 mm from the chamber floor (the lid top) into the box, inside the seal line. The pipe's lip is 9 mm above the jack's heat-shrink end, so the pigtail hangs in a drip loop; water that gets past the jack drips onto the floor and runs off the hinge edge.
- The pigtail moves with the lid. Its travel is set by the cable pipe's inner mouth, 29 mm from the hinge axis: about 52.6 mm at the mast stop (about 129°) and about 58 mm fully open. Leave about 65 mm of slack inside the box.
- **Hinge:** the cone pins are gone. One 5 mm printed pin, 181.7 mm long (57.7 mm on the coupon), runs through 5.6 mm teardrop bores in all nine knuckles. A per-hinge pin cannot be inserted: the hinge sets are only 10.4 mm apart. Insert it from the left end, head first in your hand; its split, barbed tip snaps past the right-hand knuckle. To remove it, squeeze the two prongs together and pull it out by the head. Pin play is 0.6 mm, inside the 1.395 mm play the lid's clearances were sized for, so no clearance changed.
- On a bench, the hood reaches the bench at about 112° of lid opening; mounted on the post, the lid opens to the mast stop (about 129°) or the leaves' stop.

### 2026-11-25: wider hinge clearance, preserved seal, stronger latch tabs

- Cone-face normal and axial knuckle gaps: 0.6 -> **0.8 mm**. Pin radius remains 5.5 mm; socket wall is 1.45 mm; radial play is 1.395 mm.
- Front/side skirt gap is **1.7 mm**; `t_s` is 2.8 mm and `so` stays 4.5 mm. The rear rib is shortened to clear the back rim flange through full hinge play.
- The seal changes to **4 mm sponge cord**, 2 mm proud, in a 4.8 x 2 mm groove centered in a 7.2 mm rim (1.2 mm lips). Calculated squeeze: 33 % at clips, at least 15 % at the hinge, 50 % when pressed shut.
- Latch underlap increases 0.5 -> **0.7 mm**; strap width 24 -> **25 mm**, window 12.0 -> **12.8 mm**, bearing flat 5.0 -> **5.8 mm**, peg land 1.0 -> **1.5 mm**. Calculated retention 293 N per clip; strain 0.56 %.
- To preserve hinge and clip sweep clearance, antenna towers move outward and 1.9 mm forward; board, power/RTK ports and saddle stay fixed. Antenna spacing is 229.8 mm (2026-11-27).

| Size | |
|---|---|
| Closed | Base 197 x 117 x 46 mm; lid 206 x 126 mm; lid top z = 50 mm, hood top z = 100.4 mm, clip roots to z = 85.4 mm; 249.8 mm across towers. The skirt drops 13.3 mm. |
| Prints | Base, lid (99.4 mm tall top-up) and a 181.7 mm pin; each fits the 400 x 400 x 490 mm printer (sizes under Checks). |

### Four fixed antenna posts and the lid port

The full-size enclosure has two posts on the wall opposite the hinge, beside the two original side
posts. The center of the rear wall stays clear for the saddle: one rear post sits left of it at
x = −72 and one right at x = +81. They use the same Ø14.2 mm bore, SMA D-flat panel, open-bottom
shaft, and outward weep hole. The rear pigtail slots retain the upward rise into the box across the
longer bridge. The third rear post (x = +56) moved to the lid on 2026-11-27 (see above). With the
straps flexed and the clip zone included, a separate near-closure probe using a **0.35 mm** target
measured **0.30 mm** with and without the rear posts. These are interference checks, not a physical
fit or weather-sealing qualification.

## What changed on 2026-11-23, and why

Owner, after the first print: "The tollerences are a tiny bit too tight. When i close the lid cover, the edge of the bottom half of the enclosure catches, and even if you get it closed all the way, it wants to pop back open." / "make the closing clips that keep it closed more robust as well." / "The mounting holes on the enclosure must also be replaced with a print in place solution to attatch to a square post that is between 3.5 inches to 7 inches squared" / "no screws, bolts, or tools should be required".

### 1. Why the lid caught, and the fix

The lid hinges on the **front** edge, so its back edge comes down on an arc, not straight down. On that arc the bottom edge of the back skirt runs about 1 mm *inside* the top back edge of the base: for the last 6° of closing the skirt had to pass **through** that edge.
- The first model had a constant 0.6 mm skirt gap, less than the hinge's own 0.7 mm of play.
- Measured on the as-printed model by `probe_swing.py`: 0.64 mm of interference on the box and 1.05 mm on the coupon (1.19 and 1.61 mm with the lid pushed forward in its hinge play). The coupon is worse because it is shallower, and the coupon is what was test-printed.
- The old checks missed it because the hinge sweep only looked within 42 mm of the hinge.

As revised on 2026-11-25:
- The skirt cavity follows the base sweep. Front/side gap is 1.7 mm; back gap is 1.7 mm at the top and 3.2 mm at the bottom edge.
- Back skirt wall remains 4.0 mm at the top and 2.5 mm at the bottom; rain-shield drop is 13.3 mm.
- The 0.8 mm lead-in chamfer remains at the skirt's inner bottom edge.
- Antenna towers move 0.25 mm outward and 1.9 mm forward to maintain clearance with the wider hinge play and clips; ports, boards and mounting interface stay fixed.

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

The two keyhole ribs are gone. The back wall now carries a **hanger plate** (100 × 24 mm since 2026-11-27, standing 8 mm off the wall on three webs) with a lug. The post mount presents a **saddle**: the box drops onto it from above and a spring leaf clicks over the lug. No tools either way. The interface, its coordinates, clearances, loads and keep-out are in `MOUNT_INTERFACE.md`; the post clamp itself is a separate part (`post_mount.scad`).

**2026-11-27: the box-to-clamp connection was strengthened on both sides.** Inside the box, a floor-tied 3 mm backer takes the 3.5 mm rear wall to 6.5 mm behind the hanger, and a tapered tie joins the webs above the tongue tips. The hanger plate went from 3 to 5 mm, its webs from 3 to 4 mm, its pockets from 6 to 8 mm deep, and its width from 80 to 100 mm. On the clamp, the saddle tongues went from 5.1 to 7.1 mm, the latch leaf from 1.2 × 70 to 1.6 × 90 mm with a taller bridge, the floor and shelf arms from 6 to 10 mm, and the arms reach 85 mm under the box instead of 62. The load model now includes the GNSS mast (about 1.6 kg, 543 mm ahead of the back wall); with it, the old arms would have been overloaded. The calculated weakest margin is now 2.5 (see `MOUNT_INTERFACE.md`). **Reprint the enclosure base and the clamp's front half together**: neither fits its old counterpart. The lid, pin, mast and the clamp's rear half are unchanged.

## What changed on 2026-11-13

Owner: "strengthen the base station enclosure, especially the hinges. redesign the antenna ports so that they are completely rainproof and no water that goes down into them will end up inside the enclosure."

**Hinges.** These are dimension changes; no check measures strength.

| | Before | Now |
|---|---|---|
| Knuckle sets | 2 | 3, at x = −62, 0 and +62 |
| Knuckle radius | 5 mm | 7 mm |
| Knuckle lengths (base / lid / base) | 12 / 14 / 12 mm | 16 / 18 / 16 mm |
| Pin | cone pins, 3.3 mm base radius | 2026-11-13: 5.5 mm cone pins; 2026-11-27: one 5 mm through-pin in 5.6 mm bores |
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
4. **Cable path:** the pigtail reaches the box through a slot that **climbs 13.4 mm at 44°** from the shaft into the box, through solid plastic under the lid skirt.
   - Its mouth is above the end of the jack's heat-shrink, so the cable hangs in a drip loop below it.
   - Water cannot climb the slot, so no path leads from the antenna port into the box while the box is mounted floor-down, as designed.
   - The slot is in the dry zone. Its RTV seal only keeps out insects and damp air.

**Lid antenna port.** The same rules, on the lid: the antenna base sits in a snug bore with a weep;
the jack points up through a panel at the bore floor; below it, a chamber on the lid top, outside
the seal, opens forward under a front curtain that hangs from an overhanging roof. The cable leaves
the chamber through a pipe whose lip is 9 mm above the jack's heat-shrink end, so the pigtail hangs
in a drip loop and water past the jack drips onto the chamber floor and runs off the hinge edge.
The pipe's mouth faces up under the roof, which covers its whole footprint (CSG gate), and the
curtain shades it from rain blowing in at up to 75° from vertical (CSG gate). The hose test is
unvalidated.

**Antenna bore (owner, later the same day):** "the antenna ports must be the size of the largest hole on the gauge".
- The post bores go from 13.4 to 14.2 mm: `ant_base_d` 13.0 → 13.8, with `ant_fit` 0.4 unchanged.
- The wall round each bore drops from 3.3 to 2.9 mm, still above the 2.5 mm minimum. The posts' outside is unchanged.
- The jack nut's socket may now be up to 13.7 mm across.

## How it keeps the weather out

- **Lid:** caps the box, with a **13.5 mm skirt** hanging over the base walls as the rain shield. The seam sits up under the skirt.
- **Seal:** a **4 mm sponge cord** in a 4.8 x 2 mm rim groove. It stands 2 mm proud and is squeezed:
  - 33 % at the clips (0.7 mm latch underlap);
  - at least 15 % at the hinge edge (1.395 mm radial play);
  - 50 % when the lid is pressed shut on the rim.
- **Clips:** two window straps on the side walls near the back hold the lid down (see the 2026-11-23 section).

| Port | Where | Fitting |
|---|---|---|
| HaLow A, the Orange Pi's M.2 card | bore of the left antenna post, pointing up | SMA-female D-flat bulkhead jack, **200 mm pigtail** |
| HaLow B, the Zero's HaLow HAT | bore of the right antenna post, pointing up | SMA-female D-flat bulkhead jack, 150 mm pigtail |
| Two optional antennas | rear posts, opposite the hinge | Same SMA-female D-flat bulkhead; size each pigtail for its radio and leave a drip loop |
| One optional antenna | lid port over the middle hinge | SMA-female D-flat bulkhead, sealed with its panel O-ring; pigtail sealed in the keyed well, with ~65 mm slack inside |
| RTK antenna lead | floor, back-left, facing down | SMA-female D-flat bulkhead jack |
| Power | floor, back near centre, facing down | 16.2 mm hole for a stock **M16 × 1.5 cable gland** |

- **Antenna spacing:** the two HaLow antennas stand 228 mm apart, more than half a wavelength at 915 MHz.
- **Why the posts are on the sides, not the lid:** the lid swings about 190° on its hinge, and that would flex the U.FL pigtails every time it opens. The posts are part of the base, so their pigtails never move. The one lid port (owner 2026-11-27) is the exception: its cable pipe sits as near the hinge axis as the seal line allows (29 mm), so its pigtail moves about 58 mm fully open.
- **RTK port:** a screw-on SMA bulkhead jack facing down from the floor, so water cannot pool on it. This is the same jack as the mower's GNSS port (owner decision 2026-11-02, `../mounts/antenna_mount.scad`). Its outdoor joint is taped.
- **Not requested, added because the box needs them:**
  - the power gland hole;
  - the hanger for the post mount (the mount itself was requested on 2026-11-23);
  - the antenna-bore drains, deliberate openings outside the sealed box;
  - each post's open shaft bottom and the lid port's sloped spillway, also outside the box;
  - the bore gauge, fit plate and coupon test prints.

  There is no drain hole in the box itself (see Limits).

## Hinge-side GNSS mast (first-article geometry)

`base_station_mast_print.stl` is a separate 10-body print set: three tube sections, one 90-degree
elbow, the rear cable fitting, the snap-on drip hat and four captive print-in-place switch levers.
`base_station_print.stl` remains the two-body enclosure. Its floor carries the mast dock: a
channel under the floor, roofed inside the box by a floor pad (see *Dock* below). The rear root
spigot aligns the cable exit with the existing SMA-F bulkhead and is not structural.

The 381 mm lower tube runs under the box from the rear SMA-F cable route and out past the hinge
face.
The second 381 mm tube extends this horizontal run in line with it; its 30.2 mm spigot overlaps the
lower tube, adding 351.8 mm of exposed reach. The 90-degree, 40 mm-radius elbow sits about 630 mm
beyond the hinge edge; the 381 mm vertical riser reaches about 396 mm above the box bottom and the
hat plate about 401 mm. With the mast installed, a stop wedge on the lower tube limits lid travel
to about 129° in the CAD model (probes: clear at 128°, contact at 130°). Do not force the lid past
first contact on the printed part.

| Part | Geometry |
|---|---|
| Tube sections (3) | 381 mm each; 50 x 50 mm outside; 5 mm walls; 40 mm lumen. Two horizontal runs and one vertical riser. |
| Elbow (1) | 90-degree hollow elbow; 40 mm centreline radius; 62 mm reinforced bend. The inlet is flush with the 50 mm tube; the outlet seat is 46 mm, so the riser overhangs it by 2 mm. Both ends flare to 62 mm at 45°. 39.2 mm, 3 mm-wall spigots. |
| Dock rail and latch | On the lower tube's top face: an 89 mm hooked rail 12 mm wide and 6.5 mm high, and a 6 x 2 mm thumb latch along the tube's top -x edge. The rail slides into the floor channel; the latch snaps into a pocket under the box's front-left corner. |
| Lid stop | A 6 mm wedge on the lower tube's top face, about 35 mm in front of the hinge face; it meets the lid's top face at about 129°. |
| Rear cable fitting (1) | 39.2 mm spigot with a 12 mm side exit beside the existing SMA-F bulkhead; cable route only. |
| Riser top | Open. An 11.5 mm wide, 12 mm deep U-notch in the -x wall carries the cable out under the hat plate (11.5 mm = the 10 mm SMA plug estimate + 15%). Two catch bumps on the ±y faces hold the hat. |
| Drip hat (1) | 80 x 80 x 5 mm flat antenna plate with an underside drip kerf; a 2 mm skirt hangs 26 mm, 2.5 mm off the riser; a -x cable duct, 11.5 mm wide and 8 mm deep, open toward the riser and downward; a notched locating ring in the bore; two 14 x 20 mm snap tabs. |

### Dock (2026-12-04)

Owner, 2026-12-04: the old connection "looks puny and like it might have a conflict problem with
hinges". It was two 12 x 9.5 x 6 mm lugs on the hinge face, both inside the left hinge set's span
(x -87.8 to -36.2), and a carrier collar whose sockets were cut around the knuckles. It is replaced:

- **Channel (box half).** A channel runs from the front face 90 mm back under the box floor. Its
  roof is a floor pad inside the box with 2.5 mm walls; its +x side has a 2.5 mm lip. The channel
  enters the front face through the 18 mm gap between the left set's two base knuckles, under its
  lid knuckle, 0.8 mm clear of both knuckles. The box still prints floor down: the channel is a
  cut, so nothing hangs below the floor. The -x side and roof lean 47° so they print without
  support. Standoff pilots over the channel stop 2.2 mm above its roof.
- **Rail (tube half).** An 89 mm rail on the lower tube's top face: a 12 mm root, 6.5 mm high, with
  a 2.5 mm hook on its +x side that runs over the channel lip. It has 0.5 mm running clearance and
  a 2 mm lead-in at its back end. Seated, it starts 1 mm behind the front face, so nothing of the
  dock stands in front of the hinge face above the box's bottom plane.
- **Thumb latch.** A 6 x 2 mm spring finger along the tube's top -x edge, rooted 23 mm behind the
  front face. Its 0.8 mm tooth snaps into a pocket under the box's front-left corner. Its front
  8 mm stands out in front of the box, left of the hinge span, as the press tab. It lies in a
  rabbet open to the top and to the tube's -x side, so water drains sideways out of it. Strain is
  0.69 % riding in and 0.66 % pressed; the thumb travel is 1.73 mm.
- **Docking.** Hold the latch tab down, slide the tube's rail into the channel from the front until
  it stops, then let go: the latch clicks. To release, press the tab down and slide the mast
  forward. No tools.

Calculated loads (hand calculation in `base_station_mast.scad`, echoed as `DOCKLOADS`, `DOCK` and
`OLDDOCK`; **calculated, not tested**). Design gust 35 m/s (126 km/h). Drag coefficients: 2.0 on
the tubes, elbow and hat, 1.2 on the antenna, assumed 70 mm across x 25 mm. Dead load: the 16.5 N at
560 mm the mount is sized for. Allowables as in `mount_interface.scad`: 40 MPa along the layers,
12 MPa in tension and 8 MPa in shear across them. Demand, wind plus dead load: yaw 41.4 N m,
roll 6.8 N m, pitch 15.3 N m (7.3 of it dead load), side force 86.9 N, pull-off 39.7 N.

| | Old wall lugs | New rail dock |
|---|---|---|
| Yaw capacity | 14.1 N m (upper bound) | 126.7 N m (rail root, layer shear) |
| Pitch capacity | 45.2 N m | 51.8 N m (hook line 19.6 N/mm over 89 mm) |
| Roll capacity | 13.8 N m | 20.9 N m |
| Pull-off (latch) | 113 N | 192 N |
| Margin: yaw | **0.34** (fails at about 20 m/s) | 3.06 (reaches 1 at about 61 m/s) |
| Margin: side and roll | 1.54 | 2.15 |
| Margin: fore-aft | 2.97 | 3.39 |
| Margin: pull-off | 2.84 | 4.84 |

The build asserts every new margin is at least 2. CSG gates (`probe_base_station.py`):
- nothing of the dock lies in any hinge knuckle set's span or the hinge pin's insertion path. The
  old lugs, as a negative control, fail this gate;
- nothing of the dock, with the latch at rest or pressed, lies in the lid at any 4° step of its
  0-184° swing;
- seated, the dock is clear of the base;
- with the latch pressed, the rail slides the whole way in, and the pressed latch slides out;
- with the latch at rest, the rail cannot go in;
- seated, moving the dock 0.6 mm forward hits the latch, and moving it 0.6 mm back, 1 mm down or
  1 mm sideways hits the rail;
- 2 mm of floor separates the channel from the air in the box;
- the finger's free span clears its rabbet through the full press, and its root is bonded;
- the rabbet keeps a floor over the cable lumen and drains to the side.

Not validated: latch feel and fatigue, creep under sustained load, actual gust loads and print
strength across layers. No separate dock test piece is exported: check the latch click, release
and play on the first printed base and lower tube before relying on it outdoors.

### Weather

The mast is a cable conduit outside the sealed box: the RTK lead leaves through the root's side exit
and lands on the floor jack, which faces down outside the box. The mast is designed to shed rain and
drain what gets in, not to be airtight; nothing is sealed. CSG gates in `probe_base_station.py`
check the hat (covers the riser from above, skirt gap, cable path), the riser drip seat, the
exposed joints' closed top and open bottom windows, the pocket floor and weep, and that each closed
window lever covers its socket window. The root-end openings are read from the model and not
gated. No gate models water, so drainage is design intent until the hose test:

- **Top:** the hat covers the riser's open top and cable notch. Its plate covers the whole riser
  from above; the skirt and duct stay at least 2 mm off the riser walls, beyond the few-millimetre
  capillary rise of a gap that wide. The cable leaves through the notch under the plate and enters
  the duct from below, so it hangs in a drip loop. The kerf stops water tracking under the plate
  back to the skirt.
- **Riser/elbow seam:** lapped like shingles (the riser socket is outside the elbow spigot). The
  riser's bottom edge overhangs the 46 mm seat by 2 mm, and the elbow slopes away below it at 45°.
- **Riser socket windows:** two, facing ±y sideways, 8 mm above the riser's drip edge. Each is
  covered by its closed captive lever's pad, 1 mm off the tube face, with no seal (gated: cover).
- **Horizontal joints:** the two exposed joints (lower tube to extension, extension to elbow) keep
  only their bottom snap leaf, window and lever, so no socket window faces up. The elbow inlet is
  flush with the tube, so no ledge dams water at that seam. The bottom windows drain each joint.
- **Dock:** the channel is open at the bottom and at the box front, so it drains under its own
  weight. The latch rabbet is open to the top and to the tube's -x side, and its floor keeps 1.8 mm
  over the cable lumen.
- **Root end, under the box floor:** the open end faces rearward and the cable exit faces +x; the
  root's top window sits directly under the floor and its bottom window faces down (not gated).
  This is the conduit's sheltered low drain and the cable exit.

Not validated: a hose or spray test, wind-driven rain into the duct, riser windows or root,
condensation, UV, freezing, wind load and hat-tab retention. Passing the hose test is necessary,
not sufficient. Tape the RTK SMA joint as before, and do the hose test before outdoor use.

![Hat and riser top cut at y = 0](prev_base_station_mast_hat.png)

![The dock from front-left: the rail in the channel mouth between the base knuckles, the lid stop wedge and the latch tab](prev_base_station_mast_dock.png)

![The dock cut 30 mm behind the box front face](prev_base_station_mast_dock_section.png)

Tube socket clearance is 0.4 mm per face; spigot walls are 3 mm; snap leaves are 1.2 mm thick with
0.8 mm teeth. Captive window-blocking levers: two on the riser joint, rotating about vertical axes,
and one under each exposed horizontal joint. In the print STL the lower-tube lever is closed (180°);
the extension and riser levers are open (0°). The snap leaves are the structural retention path; the
exposed horizontal joints now hold with one tooth each (CSG: clear when seated, caught after a 1 mm
pull). The window levers are gated in CAD: each closed lever's pad covers its whole socket window;
opened, it leaves a straight 15 mm release path into the window for a pen tip; it swings from open
to closed (riser levers outboard) without touching the mast; and slid along its pin it meets its
capture head, so it cannot come off. Lever friction, snap force, fatigue and finger access are
unqualified; print a first-article joint coupon.

Hat tabs: 2 mm thick with a 20 mm free length, deflecting 1.2 mm over the 3.5 mm bumps (0.90 %
strain). They catch after a 0.2 mm lift. Press the hat down until both tabs click; pull both tab lips
outward to remove it. Retention under wind load is not qualified.

Process: PETG, 0.4 mm nozzle, 0.2 mm layers, no supports. Every tube prints on a full 50 mm face. The
old layout held the riser 5 mm above the bed on its 60 mm cap and the lower tube 6.6 mm up on its
collar and left arm, with 486 and 240 mm² of bed contact; now the three tubes have 17,590, 18,979 and
19,050 mm². The elbow prints side-down, the root spigot upright and the hat plate-down. Envelope:
381.1 x 391.5 x 71.6 mm on a 400 x 400 x 490 mm usable printer. Each tube's 40 mm lumen roof is a
bridge; check it in the slicer preview. The 50 x 50 x 5 mm section has 1.95x section modulus and
2.44x bending stiffness versus the prior 40 x 40 x 4 mm revision; versus the original 30 x 30 x 3 mm
section, 4.63x and 7.72x respectively (same material). These are section comparisons, not a load
rating.

## Print order

0. **`base_station_bore_gauge.stl`**, roughly 20 min: eight post bores in 0.2 steps round the current bore, which is the 4th from the cut corner. **Done 2026-11-13:** the first gauge (12.8–14.2 mm) picked its largest hole, so the bores are now 14.2 mm, and a reprint of the gauge runs 13.6–15.0.
   - Pick the bore your antenna base slides into snugly and can still turn in.
   - If that isn't the current bore, set `ant_base_d` (or `ant_fit`) in the `.scad` so that `ant_base_d + ant_fit` equals it, and rerun the checks.
1. **`base_station_fit_plate.stl`**, roughly 40 min: the box floor with every standoff and floor port.
   - Drop the real Orange Pi, Zero and HaLow HAT on the posts.
   - Push the RTK jack and the gland through their holes.
2. **`base_station_coupon_print.stl`, `base_station_coupon_lid_print.stl` and `base_station_coupon_pin_print.stl`**, **and `base_station_saddle_test_print.stl`**, roughly 1 h. Print these before anything else of the revised design. The coupon is a 77 × 79 mm box with the same rim, groove, relieved skirt, two clips, a short (50 mm) hanger, **one** hinge set, one antenna post and the lid antenna port. Its lid prints top-up on supports, as the box lid does. See "What to check on the coupon" below.
   - Slide the pin in from the left until its tip snaps past the right knuckle; the lid must swing freely to its stop. Squeeze the prongs and pull: the pin must come out.
   - Fit a HaLow jack in the post:
     - push the U.FL end up the 44° slot into the box; the slot is 4.5 × 6.5 mm, so check the plug passes;
     - push the jack up the shaft from below until its thread comes through into the bore;
     - drop the O-ring and nut down the bore and tighten with an 8 mm deep socket of outside diameter ≤ 13.7 mm;
     - screw an antenna on and check that its base turns snugly in the bore.
   - Pour a little water into the bore and watch it leave by the weep hole and the open shaft bottom, not the slot.
   - Fit and seal the lid jack as described under Assembly. With the coupon closed, electronics
     removed and unused openings sealed, put dry paper under the port. Temporarily dam the tray
     outlet and fill the chamber just above the cured seal. Drain it, then spray the assembled
     antenna from the front, sides and below while upright. Block one bore drain and repeat.
     No water may reach the paper; fix any leak and retest before installing electronics.
3. **`base_station_print.stl`** (the base, floor down; includes the mast dock channel under its floor), **`base_station_lid_print.stl`** (top-up, on supports) and **`base_station_pin_print.stl`** (on its flat). Clear the supports from the lid's underside, ribs, skirt, knuckles and the hood chamber (through the opening under its front curtain), then fit the pin. Verify the coupon first.
4. **`base_station_mast_print.stl`**, one separate job, 10 bodies: three tubes, elbow, cable
   fitting, drip hat and four captive switches. Slide the lower tube's rail into the box's floor channel with the latch tab held down until it clicks, insert the
   horizontal extension, close the switches, seat the 90-degree elbow and riser, and check the rear
   cable exit beside the SMA bulkhead. Feed the antenna lead down the open riser, lay it in the
   riser notch, leave a drip loop below the hat, and press the hat down until both tabs click.
   With the mast installed, stop at first lid contact.

The saddle for the real box is `base_station_saddle_print.stl`; it is the mount half of the interface and normally prints as part of the post clamp. Print it floor-down, exactly as exported.

All of them use the same settings:
- PETG, 0.4 mm nozzle, 0.2 mm layers, **no supports**, except the two lids: they print top-up and need supports under the plate, ribs, skirt, knuckles, clip straps and inside the hood chamber. Tree supports touching the build plate and the part are fine; keep them off the bore and the pipe.
- **Solid floor:** 18 bottom layers (3.5 mm).
- **Walls:** 7 wall loops, 6 top layers.
- **Seam:** rear (away from the hinge).
- **Colour:** white or another light colour (see Limits).

The lid prints top-up. Support each clip on the outside and keep supports out of its 0.65 mm
recess and the window. Clear the recess completely so the tab can move without pulling the skirt
with it. Clear the bore drains, spillway and potting well. Knuckle bores print teardrop-roofs up.

## What to check on the coupon (and the saddle test piece)

Lid:
1. Close the lid slowly without the cord, watching the back edge: the skirt must come down over the base's back edge **without touching it**. Then push the lid backward and forward in its hinge play and close it again each way.
2. With the lid shut, measure the gap between the back skirt and wall at its bottom edge: about 3.83 mm on the coupon (3.2 mm on the box). At the front and sides: about 1.7 mm.
3. Fit a length of cord. Close with a firm push over each clip: each must click. Let go: the lid must stay down.

Clips:
4. Look at each peg from below. Its underside should be a clean V with a 2 mm flat keel. The outer 3.5 mm is unsupported from one end; if it droops more than about 0.5 mm, the latch may not click. The current latch underlap is 0.7 mm; do not increase it without rechecking the tab-floor clearance.
5. The window bearing edge is a 5.8 mm flat between the two slopes. It must be straight and clear the peg.
6. Pull up on the back of the closed lid with about 5 kg (a luggage scale under the lid edge): the clips must hold, and the straps must not walk outward.
7. Hook a fingertip behind each beveled tab and pull it outward until it clears the peg: about 3 mm
   (3.0 mm in CAD; 3.5 mm if the lid has slid sideways, away from that clip, in its hinge play).
   Lift that corner a few millimetres, past the keel, and let go: the strap then rides up the peg's
   outer face and ramp. Open slowly and verify the straps slide off the pegs without a catch or extra pull.
8. Open and close ten times. Check both clips still latch and there are no white stress marks at either root.

Saddle:
9. The spring leaf must be free of the saddle floor all the way round (0.6 mm gap at the bed side). Free it with a blade if the first layers have welded it.
10. Stand the saddle on the bench, lower the coupon's hanger onto the two tongues and press down: it must click. Lift: it must not come off. Reach into the notch in the saddle floor from below, push the leaf's bottom strip back, and lift: it must come off.
11. Rock the seated coupon: play should be under about 0.5 mm in every direction.

Fitting the hinge: close the lid on the base so the knuckles interleave, push the pin in from the left until the barbed tip clicks past the right-hand knuckle, then swing the lid through its range. Pin play is 0.6 mm in the 5.6 mm bores. If the printed bores are tight, run a 5.6 mm drill through by hand rather than forcing the pin. Confirm on the coupon before printing the full enclosure.

## Parts to buy

| Qty | Part |
|---|---|
| 0.6 m | **4 mm sponge** silicone or EPDM cord. **Not solid cord:** solid cord needs about ten times the closing force. The calculated loop is 595 mm. |
| 1 | **U.FL (IPEX1) to SMA-female bulkhead pigtail, 200 mm**, D-flat 1/4-36 thread, for HaLow A. The antenna pack's 150 mm pigtails reach HaLow B only. |
| 2 | SMA-female bulkhead pigtails: one 150 mm from the antenna pack for HaLow B, and the RTK HAT kit's IPEX-to-SMA for the RTK floor jack. **Confirm each is the panel-nut type.** |
| Up to 3 | Additional SMA-female D-flat bulkhead pigtails and jack seals for the rear posts and the lid port used. The lid port's pigtail needs ~65 mm of slack for the lid's swing. |
| 3 | O-ring about 6 mm ID × 1 mm, or a bead of neutral-cure silicone. Post jacks: under the nut on the bore floor. RTK jack: in the floor seat under its body hex. |
| – | Neutral-cure RTV silicone to seal pigtails and plug unused cable slots from the inside; leave all post drains and shafts open |
| 1 | M16 × 1.5 nylon cable gland, IP68, with locknut, sized for your power cable (see Limits) |
| 10 | M2.5 screws, plus the HATs' M2.5 × 11 mm standoffs. Self-tap them into the 2.2 mm post pilots. |
| – | Self-amalgamating tape for the RTK floor joint |
| tool | 8 mm deep socket, outside diameter ≤ 13.7 mm, to tighten the jack nuts down the post bores |

## Assembly

1. **Cord:** press the cord into the rim groove. Butt the ends at the back with a dab of silicone, and add a few dabs along the front.
2. **Antenna post jacks:** fit these before the boards.
   - Put the lock washer on the jack, against the body hex.
   - Feed the pigtail's U.FL end into the bottom of the post shaft and up its sloped slot into the box.
   - Push the jack up the shaft, thread first, until its thread comes through the D-hole into the bore. The D-flat stops it turning.
   - Drop the O-ring down the bore onto the thread, then the nut, and tighten with the 8 mm deep socket.
   - Leave the cable a little slack in the shaft so it hangs in a loop below the slot mouth.
   - Inside the box, fill the slot round the cable with RTV.
   - **Lid jack:** feed the U.FL end down the standpipe, leaving the wet-side drip loop below
     its lip. Seat the jack from under the hood with its panel O-ring on the raised land; tighten
     from above. Using a fine nozzle through the curtain opening, pack the keyed well around
     the cable without voids, using outdoor waterproof sealant compatible with PETG and the
     cable jacket. Back the 6 mm passage temporarily on the dry side if needed to stop uncured
     sealant running into the box. Let the seal cure before pulling the pigtail or testing with
     water. Keep the spillway and bore drains clear; blank and seal the passage if unused.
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
   - **Open:** hook a fingertip behind the beveled tab below the crossbar, pull the strap outward just far enough to clear the peg (about 3 mm; 3.5 mm if the lid has slid sideways, away from that clip, in its hinge play), and lift that corner of the lid a few millimetres. Do the same on the other side, then lift the back of the lid. It swings forward over the hinge and rests on its three leaves a little past level, about 190°, like a shelf.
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
   - Routes are estimated at 154 mm (HaLow A), 93 mm (HaLow B) and 118 mm (RTK), against 200, 150 and 170 mm cables.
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

1. **Builds the STLs** (box base, lid and pin; coupon base, lid and pin; fit plate, bore gauge, saddle, saddle test piece). It runs `../mounts/check_mesh.py` (read-only) on each:
   - closed solids, bed contact, printer volume;
   - the print-in-place gate on multi-body prints: each body reaches the bed, every gap is ≥ 0.35 mm, and no flat overhang hangs over the other body.
2. **Island check on every print except the two lids** (they print top-up on supports by design). Each print is sliced every 0.2 mm, and each region of a layer must overlap the layer below. This catches a body's own mid-air starts, which the PIP gate does not look for.
3. **Hinge sweep.** It turns the lid about the hinge in 2° steps and measures how close the lid comes to the base near the axis (within 42 mm of it: this check is about the knuckles).
   - The hinge must stay clear (more than 0.3 mm; the axial knuckle gaps are 0.8 mm) from 6° until 6° before the open stop.
   - The stop must lie past 184°.
4. **Full-swing check (`probe_swing.py`), added 2026-11-23.** It turns the whole lid from closed to 15° in 0.25° steps and measures penetration and moving clearance. Four cases: lid as drawn, and shifted by the full 1.395 mm radial hinge play back, forward and down. It runs for the box and coupon.
   - Pass: no penetration in any case, and at least 0.35 mm of clearance while moving in the as-drawn case. The exact results are printed by each run.
   - Clip-flex subruns to 26° translate the straps 3.3 mm outward (3.0 mm release plus 0.3 mm) with
     the clip zone included: the coupon's toe clears the taller peg only at about 22°. This checks
     clearance after release; it does not model bending.
   - Wide runs from 24° to 184° check ribs, skirt, straps and antenna posts with the straps relaxed.
   - Axial-play runs repeat the release and wide runs with the lid shifted 0.8 mm to either side along
     the hinge: released straps held out by the full 4.1 mm design travel, and relaxed straps 0.35 mm
     out, as they ride on their pads (see Limits). The suite fails if the strap offsets fall below the
     release travel the model echoes.
     With the straps as drawn instead (no offset), the coupon's run fails as it should: 0.30 mm
     into the pad at 24°.
   - Left out, each for a stated reason: the straps themselves in the first run (they flex by design); the lid plate's underside over the rim (it sits there when closed); the knuckles in the three displaced cases (the knuckle notches touch by construction, because the 1.395 mm play allowance exceeds their clearance).
   - **Skirt self-test:** `python3 probe_swing.py --coupon --min-deg 7.5 --max-deg 8.5 -D relief=false`
     must exit 1. On the current coupon it detected 0.30 mm nominal, 0.60 mm forward and 0.58 mm
     downward penetration. The same arc without the override exited 0 with no sampled penetration
     in any of the four poses.
5. **Mount interface** (see `MOUNT_INTERFACE.md`): the hanger and both saddles pass the mesh gate and the island check in their print poses; the box drops 30 mm onto the saddle touching nothing but the spring leaf; seated, it is clear, and moving it 0.6 mm sideways, fore-aft or up hits solid (up: the leaf, and only the leaf). The installed mast's CAD weight and centroid must stay within the dead load the mount is sized for (16.5 N at 560 mm).
6. **CSG probes on the closed box:**
   - the lid clears the base, and its plate seats on the rim;
   - Both clip straps catch under their pegs when the lid is lifted past the **0.7 mm** latch underlap;
   - the boards, HATs, plugs, jacks with their heat-shrink, the jack nuts, the 13.8 mm antenna bases in the post bores, and the gland all clear the box and each other.
   - the hinge pin clears every knuckle when installed; pulled out 1 mm its barb catches the last base knuckle, pushed in 1 mm its head lands on the first;
   - lid port: rain shadows, three open bore drains, the outward spillway, plug/socket/nozzle and
     cable access, a solid deck outside the pigtail bore, and no through-path at the filled well.
     The old short curtain and the empty sealant well are separate expected-failure controls.
   - clip tabs occupy the side-edge plane along their full width while their recessed springs
     remain free of the fixed skirt.
7. **Previews:** `prev_base_station_*.png`.
   - `_tower` is a cut through the right antenna post: bore, jack, open shaft and the climbing cable slot.
   - `_section` is a cut through a hinge.
   - `_lid_port` is a cut through the bore, sump, wet chamber, sloped tray and cable well (gold
     shows the installed sealant, not printed material).
   - `_lid_print` is the lid in its top-up print pose.
   - `_clip` is a cut across a clip: eave, strap, window, peg and pad.
   - `_relief` is a side cut through the back: the relieved skirt, the hanger and the saddle.
   - `_mounted` is the box on its saddle from behind; `_saddle` and `_saddle_test` are the saddle prints.

The model also asserts, at compile time:
- **SMA jacks:** panel ≤ 3.175 mm, with at least 5.54 mm of thread left outside for the antenna's coupling nut.
- **Prints:** the base, the top-up lid (with its hood) and the pin each fit the printer.
- **Hinge:**
  - pin play (0.6 mm) ≤ the 1.395 mm play allowance; knuckle wall over the pin bore's teardrop ≥ 2.5 mm;
  - pin prong strain ≤ 1.2 % through each bore, and the slot stays inside the last knuckle;
  - every hinge set stays on the flat part of the front;
  - the notched skirt still covers the seam by ≥ 9.5 mm.
- **Lid port:** the standpipe is inside the gasket line, the keyed well clears the back wall and
  has at least 1.6 mm of wall, the sump has at least 1.2 mm of floor below each outlet, and the
  sloped tray reaches past the lid edge. The curtain shades the well and leaves 18 mm of access.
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
- **Clips:** modeled root strain ≤ 0.6 % at the 4.1 mm design travel, lid and peg capacity ≥ 700 N each,
  and at least 0.5 mm of modeled overlap with the stop after axial play, print allowance and gasket load.
- **Mount** (`mount_interface.scad`): leaf strain ≤ 1.5 %; uplift capacity ≥ 100 N; with the box and the mast's dead load, margins of 2 on the arms, 3 on the latch and 3 on the tongues for the two 100 N cases; the hanger stays under the lid skirt; the rear antenna posts' root gussets clear the saddle.
- **Posts:** clear of the clips and the corner radius; each bore takes the washer and an 8 mm socket, holds ≥ 5 mm of the antenna base and keeps a 2.5 mm wall.
- **Pigtails:** every route ≤ its cable minus 20 mm.
- **Floor:** the floor jack and the gland clear the posts and the walls.

## Limits

- **Not physically validated.** The first print showed a catching lid and weak clips; the printed hinges subsequently fused. The 2026-11-25 revision increases hinge/cord clearances and latch engagement, but **the revised enclosure, clips, hanger and saddle have not been printed.** Print the coupon and the saddle test piece first and go through "What to check on the coupon".
- **Strength is calculated, not measured.** Clip retention, peel movement and the mount loads are hand calculations with assumed PETG strengths (40 MPa along layers, 12 MPa tension and 8 MPa shear across layers, E = 1900 MPa). No load test or FEA was run. The hinge and wall changes of 2026-11-13 are dimension increases only.
- **One overhang is not ideal:** the outer 3.5 mm of each clip peg's keel (a 2 mm wide strip) prints from one end with nothing under it. Everything else that faces down is on the bed, a 50° slope, or a bridge held at both ends.
- **Antenna clearance:** the relaxed clips pass 1.50 mm inside the modeled 13.8 mm antenna bases
  (0.70 mm allowing the full 0.8 mm axial shift). Confirm with the actual antennas.
- **Clip against its pad:** each strap clears its pad by 0.5 mm, less than the hinge's 0.8 mm axial
  play. With the lid pushed fully to one side, the strap on the other side rests on its pad and bends
  about 0.3 mm outward (about 0.5 N) until the lid has opened about 16° (box) or 26° (coupon). That
  strap has moved 0.8 mm away from its antenna, so it still passes it with about 2.0 mm
  (1.5 + 0.8 − 0.3). A wider gap would lengthen the peg's unsupported keel from 3.5 to 4.1 mm.
- **Clip release:** pull only as far as needed to clear the stop: 3.0 mm nominal, 3.5 mm if the lid
  has slid away from that clip (that strap then starts 0.3 mm bent against its pad). The beam model
  checks the full 4.1 mm design travel, including axial play and a 0.3 mm print allowance. Print and
  cycle the PETG coupon first; stop if a clip binds or shows stress whitening.
- **Waterproofing is not certified.** The printed lid alone cannot seal a cable. The O-ring,
  complete potting, waterproof antenna connection and sound print layers are all required.
  CAD checks do not test leaks through layer lines, capillary leakage or sealant adhesion.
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
