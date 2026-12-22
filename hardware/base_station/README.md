# Porch base-station enclosure

One weatherproof box for the porch that holds both base stations (owner, 2026-12-15):

- **Orange Pi 4 Pro:** a HaLow HAT on its header and an Intel 5300 WiFi card (three antennas) underneath. Its onboard WiFi keeps its small antenna, loose inside the box.
- **Raspberry Pi Zero 2 W:** the LC29H(BS) RTK base HAT, with a HaLow HAT on top.

The box prints as **three parts**: the base (floor down, no supports), the lid as one piece (top-up, **on supports**) and one printed hinge pin. Slide the pin through the nine knuckles of the three hinges along the front edge; it snaps in, so no screws or tools are needed. Until 2026-11-27 the box printed in place; the lid's antenna hood ended that (the hood is gone since 2026-12-21; the pin hinge stays). With the flat-floor base, the power box and its cord keeper are two more prints (2026-12-15).

**2026-12-21: on a round pole the base and the front half of the pole clamp are one print**
([`base_station_round_8in_print.stl`](base_station_round_8in_print.stl) for the 7.60 in pole,
[`base_station_round_11_5in_print.stl`](base_station_round_11_5in_print.stl) for 10.925 in). The
jaw grows out of the flat-floor base's back wall; a rear jaw and two keys close it round the pole.
See [ROUND_POST_MOUNT.md](ROUND_POST_MOUNT.md). The base with the board posts in its floor is no
longer printed: the boards stand on the drop-in insert,
[`base_station_fit_plate_no_pad.stl`](base_station_fit_plate_no_pad.stl). The flat-floor base
with the hanger stays for the square-post mount.

**2026-12-21 (mast): the mast's lower tube is 3 in longer.** Owner: "within the
base_station_mast_print.stl file, there are three mast sections, the one that connects to the
basestation box needs to be 3 inches longer"; "All i want is the section of the mast that connects
to the basestation box using the groove on the bottom of the box to be 3 inches longer".

- **Lower tube:** 457.2 mm (18 in; was 381). It grows at its front end. Its rail, latch and lid
  stop stay where they were under the box, so it docks as before; the extension, elbow and riser
  are unchanged and stand 76.2 mm further out, the elbow about 706 mm beyond the hinge edge. The
  RTK lead runs 76.2 mm further.
- **Print:** the lower tube stands 457.2 mm tall on the mast plate, so the printer needs 458 mm of
  usable Z (it has 490). If the other five mast parts are already printed, print the lower tube
  alone from [`base_station_mast_print.stl`](base_station_mast_print.stl).
- **Load:** the printed mast is 16.4 N centred 695 mm ahead of the back wall (was 15.6 N at 650).
  The mount's calculations now use 17.5 N at 715 mm (was 16.5 N at 660): the printed parts plus
  about 1 N for the antenna, cable and bolts, counted at the riser, as much room as the old figure
  left. Every asserted margin still holds, and no other print changed. At the 35 m/s design gust
  the dock's yaw margin falls from 3.06 to 2.63 (it reaches 1 at about 57 m/s, was 61; the build
  asserts at least 2). A 100 N outward pull at the lid top loads the latch to 236 N of 576, a
  margin of 2.44 (was 2.6; under the rule of 3, as before). On the round pole the keys hold 4.8
  times the design load on the 7.60 in pole (was just under 5) and 4.6 on the 10.925 in pole.
- **Reprint:** the mast's lower tube only.

**2026-12-21 (last): the power box is 4 in wide.** Owner: "make the power block enclosure 4 inches
wide (instead of about 6 which it is now) (moving the second slot it fits into on the bottom of the
basestation box away from the edge of the wall)"; asked what plugs in inside the power box, "My cord
end has three outlets: both bricks plug straight into it". The box itself keeps its 106.25 mm from
the floor to the rim inside: a 2.5 in shorter box was tried the same day and reverted (owner: "we
need to revert it so the inside depth of the basestation box is returned to 4 inches deep").

- **Power box:** [`base_station_power_box_print.stl`](base_station_power_box_print.stl),
  101.6 × 110 × 138 mm (inside 95.6 × 104 × 130 mm; was 150 mm wide). Its left wall and slot stay
  put; the right ones moved 48.4 mm toward the middle, so its right side now stands 61 mm in from
  the box's right end wall (was 12.6 mm). The cord keeper's flange is 92 mm across (was 96), so it
  goes in past the walls. In CAD it holds a three-outlet socket end (assumed 38 × 57 × 70 mm), the
  Orange Pi's brick on its end outlet and the Zero's on a side outlet. A single-socket end with a
  cube tap and a brick each side (110 mm across) does not fit.
- **Fit** (owner: "make sure the power brick enclosure will mate with it correctly"): the box's
  rails are 1 mm shorter than the slots were cut for, and its front and back walls' tops 1 mm
  lower, so lifted over the gate it has 1.3 mm to spare before it meets the slab (was 0.3 mm).
  The rails hang on wedge flanks: a print that comes out tight (rails fat, slots narrow, the first
  layer squeezed into the slot mouths) hangs the box higher, by 1.19 times the interference on
  each side, and 0.25 mm a side used up the old 0.3 mm. The base is unchanged. Measured on the
  exported files, on both round-pole bases and the base with the hanger: slots and rails share
  centres and widths; seated, both rails bear on both flanks; the gate needs a 1.2 mm lift; the
  walls meet the slab at 2.5 mm and the rails' tops the slots' roofs at 2.7 mm; 0.5 mm of play in
  front and behind. Keep the brim out of the slots (see the flat-floor base's print notes).
- **Reprint:** the base (the right slot in its underside moved), the power box and the cord
  keeper. The lid, insert, rear jaw, keys, pin and mast are unchanged.

**2026-12-21 (later): every antenna post stands on the print bed, the back wall carries three
posts, and the lid has no antenna port.** Owner: "the antenna mounts on each side does not go all
the way to the floor and leaves floating points. make those go all the way to the print bed. Also
on the side that has the pole mount move those antenna mounts further towards the edges and put
one in the middle as well so that antenna mount on the cover is no longer necessary".

- **Posts on the bed:** the flat-floor bases print on the slab's underside, 11.5 mm below the box
  floor, but their antenna posts and bridge blocks started at the box floor. Each end-wall post
  (and each rear post on the base with the hanger) hung 11.5 mm above the bed on a flat underside
  about 26 × 32 mm. Every post and its bridge now stands on the bed. The shafts stay open at the
  bottom, now at the bed, so the jacks still go in from below and water still falls out. The
  coupon's post already stood on its bed.
- **Rear posts:** on the round-pole base, x = −120.6, 0 and +120.6 mm: one at each end of the
  back wall's straight run and one in the middle, standing in the pole jaw, its shaft open through
  the jaw to the bed. The jaw now spans the wall between the end posts and merges into their
  bridges: 210.2 mm wide at the wall and one 261.2 mm block with them (was 126 and 184.4 mm). On
  the base with the hanger, the square post's saddle needs the middle of the wall, so its third
  post stands just right of the saddle: x = −120.6, +70 and +120.6 mm.
- **Lid:** the antenna port is gone: the hood, jack panel, chamber, curtain, standpipe, sealant
  well and tray. The lid prints 84.4 mm tall (was 99.4), still top-up on supports. Without the
  hood the open lid rests on its hinge leaves' stop at 188° (the hood used to land on the front
  wall at about 183.9°). The Intel 5300's three antennas stand on the three rear posts.
- **Reprint:** the base and the lid (and the coupon lid, which lost its port too).
- The flat-print lid kit (`LID_SUPPORT_FREE.md`) is deleted: it fitted only the box from before
  2026-12-15 and was built on the lid port.

Source: `base_station_enclosure.scad` (box), `base_station_mast.scad` (mast),
`round_post_mount.scad` (the round-pole clamp; the round-pole base builds its front jaw from it),
and the `mount_interface.scad` / `mount_saddle.scad` post interface (square post). OpenSCAD, mm,
PETG. Run checks with `python3 probe_base_station.py`.

**Pin hinge added 2026-11-27, and later that day the clips and the post connection strengthened; hinge, seal and latch geometry revised 2026-11-25; the lid's antenna port (2026-11-27) removed on 2026-12-21. None of these revisions has been physically print-tested.** Print the coupon first, and the saddle test piece if you mount on the square post (see Print order).

### 2026-12-15: bigger, deeper box, new board layout and a power box

Owner: "extend the basestation box to be 2.5 times as deep, and 3 inches wider long ways, and
4 inches wider on the short side"; "place the mounting risers so that the pizero is placed next to
the wall on the left. move the orangepi as well so that the usb cables plugged into the orangepi
have clearance space"; "shorten the orangepi standoffs by 1.6mm so it sits at the original height";
"add a enclosure under the basestation box that is large enough to hold the power bricks for the
orangepi and pizero with a hole large enough for a 3 pronged extension cord end to pass through".
The lid is reprinted.

- **Box:** inside 266.2 × 211.6 mm (was 190 × 110) and 106.25 mm from the floor to the rim
  (2.5 × 42.5 mm). Outside 273.2 × 218.6 mm, 113.75 mm tall with the lid; 326 mm across the
  end-wall posts. The rim, seal, hinge, clips and post tops keep their sections and sit
  63.75 mm higher; the lid grows with the box to 282.2 × 227.6 mm. The lid is still one piece,
  [`base_station_lid_print.stl`](base_station_lid_print.stl): one closed solid, 289.2 × 238.8 ×
  99.4 mm on the bed (84.4 mm since its hood went, 2026-12-21), printed top-up on supports like
  the lid printed before. It fits the 400 × 400 × 490 mm usable volume with 110 mm to spare. The
  hinge pin is unchanged.
- **Boards** ([`prev_base_station_layout.png`](prev_base_station_layout.png), front edge down;
  red is the room kept free for plugs and cables): the Pi Zero and its two HATs stand at the back
  left, the Zero's camera end 7 mm off the left wall, header to the front. The Orange Pi is turned 90°:
  its RJ45/USB block faces the back wall with 70 mm of free floor for plugs and cable bends, its
  USB-C and HDMI face the right wall (57 and 50 mm), and its SD slot and buttons face the front
  (15 mm). The Zero keeps 60 mm free behind its micro-USB and mini-HDMI edge and 15 mm beside its
  SD card. A CSG gate checks that this room clears the box, the lid, the ports and the other board.
- **No-pad fit plate:** 257.8 × 203.2 mm. The Orange Pi's four posts are 1.6 mm shorter (15.4 mm),
  so it sits 17 mm above the floor, as on the standard base. The Zero and HAT posts are unchanged.
- **Power box** ([`prev_base_station_power_box.png`](prev_base_station_power_box.png)):
  [`base_station_power_box_print.stl`](base_station_power_box_print.stl), 150 × 110 × 139 mm
  (163 mm wide over its rails; inside 144 × 104 × 130 mm). It hangs under the front right of the
  flat-floor base on two dovetail rails, in front of the saddle arms and right of the RTK jack
  and the mast. Slide it in
  from the front until it drops about 1.2 mm into its seat; to take it off, lift it about 1.5 mm
  and pull. Its Ø72 mm floor hole passes the extension cord's socket end (any section up to
  57 × 38 mm: single-socket and three-outlet ends). Slip
  [`base_station_cord_keeper_print.stl`](base_station_cord_keeper_print.stl) round the cord
  inside, spigot down into the hole: the socket end cannot pull back out through it. In CAD the
  box holds a single-socket end, a three-outlet cube tap and a brick on each side of the tap.
- **Power entry:** the M16 gland hole is now a Ø25.2 mm pass-through (M25 knockout) over the power
  box. Each moulded plug passes it; seal round both leads with duct-seal putty.
- **Antennas:** the two HaLow antennas on the end-wall posts (the Orange Pi's on the right, the
  Zero's on the left); the Intel 5300's three on the two rear posts and the lid port (on three
  rear posts since 2026-12-21); the RTK floor jack for the RTK HAT on the Zero. The posts' cable
  slots sit about 50 mm above the radios, so the antennas' own pigtails (4 in for HaLow, 8 in for
  WiFi) do not reach. Buy 300 mm HaLow and 500 mm WiFi pigtails (Parts to buy).
- **Mast:** unchanged print. The hinge stands 63.75 mm higher, so the lid passes over the mast's
  stop wedge. The CAD probes find it clear of the mast every 4° from 0° to 184° on the standard
  base, and at 90°, 128°, 164° and 184° on the flat-floor base with the power box.
- **Open stop:** until 2026-12-21 the lid stopped on its hood. Past level, the top of the hood
  (the solid 17.5 mm block round the lid antenna bore) landed on the base's front wall at about
  183.9° (182.8° with the lid back in its hinge play, past 184° with it forward), before the
  hinge leaves reached their own stop at 188°. With the hood gone, the open lid rests on the
  leaves at 188°; do not lean on it.
- **Post mount:** unchanged prints. The loaded box is 4.43 kg in CAD: the printed parts as solid
  PETG (2.86 kg) plus 1.57 kg of assumed hardware (the boards and radios, the five antennas with
  their pigtails, the bricks and 1.5 m of hanging cord; Measure before printing, item 11),
  centred 119 mm ahead of the back wall. The mount is sized for 5 kg centred up to 130 mm ahead;
  the mast's printed parts are now 650 mm out. All asserted margins hold. One case does not keep
  the latch margin of 3: a 100 N outward pull at the new lid top (113.75 mm, was 50) loads the lug
  to 221 N of its 576 N calculated capacity, a margin of 2.6. Restoring 3 needs a stronger lug and
  window, which means a new clamp front half; that was not done (see
  [the mount interface](MOUNT_INTERFACE.md)).
- **Reprint:** the flat-floor base (or the standard base), the one-piece lid and the no-pad fit
  plate; the standard fit plate changed too.
  New: the power box and the cord keeper. The pin, mast, saddle and clamps are unchanged. The
  snap-together lid kit fitted only the previous 197 × 117 mm box (deleted 2026-12-21).

### 2026-12-12: antenna fit from the bore gauge

With the diagonal notch on the left, the owner selected the “second hole” from the left.
On the unchanged Ø13.6–15.0 mm gauge, that hole is **Ø13.8 mm**. The model uses a Ø13.4 mm
antenna base and 0.4 mm diametral clearance. The listing's 13 mm width was not a measurement
of the mating base. The post walls are now 3.1 mm thick; the SMA seats and drains are unchanged.

Updated prints: both bases, the one-piece lid, the coupon base and lid, and the snap-together
lid's antenna roof. Keep the existing gauge, pins and mast. Use an 8 mm deep socket with
outside diameter **≤ 13.3 mm** to reach the SMA nuts.

### 2026-11-27 lid: drained and sealed antenna port (removed 2026-12-21), flush clips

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
- **Lid antenna port:** a hood on the lid top, centred on the hinge side, 50.4 mm tall. It originally had a 14.2 mm antenna bore with a forward weep hole. The SMA jack points up through a panel at the bore floor. Below the panel is a chamber that opens forward, under a front curtain, beneath the roof; the roof's front overhangs the hinge edge by 6.5 mm. A 6 mm cable pipe rises 16 mm from the chamber floor (the lid top) into the box, inside the seal line. The pipe's lip is 9 mm above the jack's heat-shrink end, so the pigtail hangs in a drip loop; water that gets past the jack drips onto the floor and runs off the hinge edge.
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
| Closed (2026-12-21) | Base 273.2 x 218.6 x 109.75 mm; lid 282.2 x 227.6 mm; lid top z = 113.75 mm, clip roots to z = 149.15 mm (the hood, to z = 164.15 mm, is gone); 326 mm across towers. The skirt drops 13.3 mm. Until 2026-12-15: base 197 x 117 x 46 mm, lid top z = 50 mm. |
| Prints | Base, lid (84.4 mm tall top-up) and a 181.7 mm pin; each fits the 400 x 400 x 490 mm printer (sizes under Checks). |

### Five fixed antenna posts (2026-12-21)

Two posts stand on the end walls (HaLow) and three on the wall opposite the hinge (the Intel
5300's WiFi). On the round-pole base the rear posts are at x = −120.6, 0 and +120.6 mm: one at
each end of the back wall's straight run and one in the middle, in the pole jaw. On the base with
the hanger the saddle needs the middle, so its third post stands just right of it, at x = +70.
Every post has the same Ø13.8 mm bore, SMA D-flat panel, open-bottom shaft and outward weep hole,
and every post and its bridge block stand on the print bed. The rear pigtail slots keep the upward
rise into the box across their longer bridges. The CAD probes check that the posts clear the
clips, the lid and the jaw; they are interference checks, not a physical fit or weather-sealing
qualification. Before 2026-12-21 the rear posts were at x = −72 and +81, the third antenna was on
the lid (from 2026-11-27), and on the flat-floor bases the posts started 11.5 mm above the bed.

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

For round poles, use the [fully printed 10.925 in or 7.60 in circumference clamp](ROUND_POST_MOUNT.md). Since 2026-12-21 its front jaw is built into the round-pole base, which has no hanger; a rear jaw and two dovetail locking keys close it round the pole by hand.

The current mount interface uses **11.1 mm tongues** and **12 mm hanger pockets**. Reprint the enclosure base and the chosen mount front together; the original lid and the mount rear parts still fit. See [the mount interface](MOUNT_INTERFACE.md#current-reinforced-saddle).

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
1. **Bore:** the antenna base sat in a snug 14.2 mm bore in the post top at this revision. Water that runs down into the bore drains out through a weep hole in the bore floor.
2. **Jack:** the SMA jack points up through the bore floor, held by its nut.
3. **Shaft:** below that floor the post is an **open shaft, not part of the box**. Water that gets past the jack falls straight out of the open bottom.
4. **Cable path:** the pigtail reaches the box through a slot that **climbs 13.4 mm at 44°** from the shaft into the box, through solid plastic under the lid skirt.
   - Its mouth is above the end of the jack's heat-shrink, so the cable hangs in a drip loop below it.
   - Water cannot climb the slot, so no path leads from the antenna port into the box while the box is mounted floor-down, as designed.
   - The slot is in the dry zone. Its RTV seal only keeps out insects and damp air.

**Lid antenna port (2026-11-27 to 2026-12-21).** The same rules, on the lid: a snug bore with a
weep, the jack through a panel at the bore floor, and below it a chamber outside the seal under an
overhanging roof and curtain, its cable rising through a pipe into the box. It was removed on
2026-12-21; its antenna stands on the third rear post.

**Antenna bore (owner, later the same day):** “the antenna ports must be the size of the
largest hole on the gauge.” The 12.8–14.2 mm gauge raised the bore from 13.4 to 14.2 mm
and the modeled base from 13.0 to 13.8 mm, keeping 0.4 mm clearance. The wall round the bore
went from 3.3 to 2.9 mm; the posts' outside was unchanged. The jack socket could be up to
13.7 mm across. This fit was [superseded on 2026-12-12](#2026-12-12-antenna-fit-from-the-bore-gauge).

## How it keeps the weather out

- **Lid:** caps the box, with a **13.5 mm skirt** hanging over the base walls as the rain shield. The seam sits up under the skirt.
- **Seal:** a **4 mm sponge cord** in a 4.8 x 2 mm rim groove. It stands 2 mm proud and is squeezed:
  - 33 % at the clips (0.7 mm latch underlap);
  - at least 15 % at the hinge edge (1.395 mm radial play);
  - 50 % when the lid is pressed shut on the rim.
- **Clips:** two window straps on the side walls near the back hold the lid down (see the 2026-11-23 section).

| Port | Where | Fitting |
|---|---|---|
| HaLow, the Orange Pi's HaLow HAT | bore of the right end-wall post, pointing up | SMA-female D-flat bulkhead jack, **300 mm pigtail** |
| HaLow, the Zero's HaLow HAT | bore of the left end-wall post, pointing up | SMA-female D-flat bulkhead jack, **300 mm pigtail** |
| WiFi, the Intel 5300's three antennas | bores of the three rear posts, opposite the hinge | RP-SMA-female D-flat bulkhead jacks, **500 mm pigtails** |
| RTK antenna lead (the RTK HAT is on the Zero) | floor, left of centre, facing down | SMA-female D-flat bulkhead jack |
| Power | floor, between the boards, over the power box | Ø25.2 mm pass-through (M25 knockout) for both bricks' leads; seal with duct-seal putty |

- **Antenna spacing:** the two HaLow antennas stand 306 mm apart, more than half a wavelength at 915 MHz. The three WiFi antennas stand 120.6 mm apart on the round-pole base; on the base with the hanger the right two are 50.6 mm apart, less than half a wavelength at 2.4 GHz (62.5 mm).
- **The Orange Pi's onboard WiFi** keeps its small pigtail antenna, loose inside the box; it has no port.
- **Why the posts are on the base, not the lid:** the lid swings 188° on its hinge, and that would flex the U.FL pigtails every time it opens. The posts are part of the base, so their pigtails never move. From 2026-11-27 to 2026-12-21 one antenna stood on a lid port, and its pigtail moved about 58 mm as the lid opened.
- **RTK port:** a screw-on SMA bulkhead jack facing down from the floor, so water cannot pool on it. This is the same jack as the mower's GNSS port (owner decision 2026-11-02, `../mounts/antenna_mount.scad`). Its outdoor joint is taped.
- **Not requested, added because the box needs them:**
  - the power pass-through and the power box's cord keeper;
  - the hanger for the post mount (the mount itself was requested on 2026-11-23);
  - the antenna-bore drains, deliberate openings outside the sealed box;
  - each post's open shaft bottom, also outside the box;
  - the bore gauge, fit plate and coupon test prints.

  There is no drain hole in the box itself (see Limits).

## Hinge-side GNSS mast (first-article geometry)

[`base_station_mast_print.stl`](base_station_mast_print.stl) contains six parts: three upright
tubes, an elbow, the rear cable fitting and the drip hat. Each structural joint uses one
side-to-side through-bolt instead of a friction switch and snap leaf. The box-dock thumb
latch and the clips for the rear cable fitting and drip hat are unchanged.

The base, printed floor down, carries the mast dock in its flat underside: a channel with a 4 mm
roof (see *Dock* below; the standard base, which roofed it inside the box with a floor pad, is no
longer printed). The rear root spigot aligns the cable exit with the existing SMA-F bulkhead and
is not structural.

The 457.2 mm (18 in) lower tube runs under the box from the rear SMA-F cable route and out past
the hinge face (381 mm until 2026-12-21).
The second 381 mm tube extends this horizontal run in line with it; its 30.2 mm spigot overlaps the
lower tube, adding 351.8 mm of exposed reach. The 90-degree, 40 mm-radius elbow sits about 706 mm
beyond the hinge edge; the 381 mm vertical riser reaches about 396 mm above the box bottom and the
hat plate about 401 mm. On the 46 mm deep box a stop wedge on the lower tube limited lid travel
to about 129°. The 2026-12-15 box's hinge stands 63.75 mm higher: its lid passes over the wedge
and opens to its hinge leaves' stop at 188° (until 2026-12-21 its hood met the base's front wall
at about 183°), clear of the mast in the CAD probes (see the 2026-12-15 section).

| Part | Geometry |
|---|---|
| Tube sections (3) | The lower tube 457.2 mm, the extension and the riser 381 mm; 50 x 50 mm outside; 5 mm walls; 40 mm lumen. Two horizontal runs and one vertical riser. |
| Elbow (1) | 90-degree hollow elbow; 40 mm centreline radius; 62 mm reinforced bend. The inlet is flush with the 50 mm tube; the outlet seat is 46 mm, so the riser overhangs it by 2 mm. Both ends flare to 62 mm at 45°. 39.2 mm, 3 mm-wall spigots. |
| Dock rail and latch | An 89 mm T-rail with a 12 mm neck, a 17 mm two-sided head and a 6 × 2 mm thumb latch. Either existing two-lip base fits; the older single-lip base does not. |
| Tube joint fasteners (3) | One Ø4.6 mm passage through both socket walls and the seated spigot at each structural joint. Use M4 × 60 bolts. The reinforced spigot webs keep the bolts out of the cable path. |
| Lid stop | A 6 mm wedge on the lower tube's top face, about 35 mm in front of the hinge face; it met the 46 mm deep box's lid at about 129°. The deeper box's lid does not reach it. |
| Rear cable fitting (1) | 39.2 mm spigot with a 12 mm side exit beside the existing SMA-F bulkhead; cable route only. |
| Riser top | Open. An 11.5 mm wide, 12 mm deep U-notch in the -x wall carries the cable out under the hat plate (11.5 mm = the 10 mm SMA plug estimate + 15%). Two catch bumps on the ±y faces hold the hat. |
| Drip hat (1) | 80 x 80 x 5 mm flat antenna plate with an underside drip kerf; a 2 mm skirt hangs 26 mm, 2.5 mm off the riser; a -x cable duct, 11.5 mm wide and 8 mm deep, open toward the riser and downward; a notched locating ring in the bore; two 14 x 20 mm snap tabs. |

### Dock (2026-12-04)

Owner, 2026-12-04: the old connection "looks puny and like it might have a conflict problem with
hinges". It was two 12 x 9.5 x 6 mm lugs on the hinge face, both inside the left hinge set's span
(x -87.8 to -36.2), and a carrier collar whose sockets were cut around the knuckles. It is replaced:

- **Channel (box half).** A centered T-slot runs 90.4 mm back from the front face. Both sides
  have 4.8 mm-thick retaining lips. The standard base's pad has 5 mm side and end walls and
  a 4 mm roof. The mouth keeps 0.8 mm clearance to each base knuckle. Check the 18 mm roof
  bridge in the slicer and keep supports out of the channel and latch pocket. Standoff pilots
  stop 2.2 mm above the channel. Check the fit plate with the actual Orange Pi and its Intel 5300.
- **Rail (tube half).** The 89 mm rail is 10.2 mm tall with a 2.5 mm square hook on each side.
  It has 0.5 mm running clearance per side, 0.8 mm over the head and a tapered rear lead-in.
  Seated, it starts 1 mm behind the box's front face. Use the new mast plate with either
  revised base; do not mix the old single-lip rail or base with these parts.
- **Thumb latch.** A 6 x 2 mm spring finger along the tube's top -x edge, rooted 23 mm behind the
  front face. Its 0.8 mm tooth snaps into a pocket under the box's front-left corner. Its front
  8 mm stands out in front of the box, left of the hinge span, as the press tab. It lies in a
  rabbet open to the top and to the tube's -x side, so water drains sideways out of it. Strain is
  0.69 % riding in and 0.66 % pressed; the thumb travel is 1.73 mm.
- **Docking.** Hold the latch tab down, slide the tube's rail into the channel from the front until
  it stops, then let go: the latch clicks. To release, press the tab down and slide the mast
  forward. No tools.

Standard-base dock loads (hand calculation in `base_station_mast.scad`, echoed as `DOCKLOADS`,
`DOCK` and `OLDDOCK`; **calculated, not tested**). Design gust 35 m/s (126 km/h). Drag coefficients: 2.0 on
the tubes, elbow and hat, 1.2 on the antenna, assumed 70 mm across x 25 mm. Dead load: the 17.5 N at
715 mm the mount is sized for (16.5 N at 660 mm until the lower tube grew 3 in on 2026-12-21;
560 mm on the 117 mm deep box). Allowables as in `mount_interface.scad`: 40 MPa along the layers,
12 MPa in tension and 8 MPa in shear across them. Demand, wind plus dead load: yaw 48.2 N m,
roll 6.6 N m, pitch 16.6 N m (8.7 of it dead load), side force 92.6 N, pull-off 39.7 N.

| | Old wall lugs | New rail dock |
|---|---|---|
| Yaw capacity | 14.1 N m (upper bound) | 126.7 N m (rail root, layer shear) |
| Pitch capacity | 45.2 N m | 101.4 N m (hook line 38.4 N/mm over 89 mm) |
| Roll capacity | 13.8 N m | 82.9 N m |
| Pull-off (latch) | 113 N | 192 N |
| Margin: yaw | **0.29** (fails at about 19 m/s) | 2.63 (reaches 1 at about 57 m/s) |
| Margin: side and roll | 1.49 | 6.04 |
| Margin: fore-aft | 2.72 | 6.09 |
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
- the standard-base probe checks at least 2 mm of solid above the channel;
- the finger's free span clears its rabbet through the full press, and its root is bonded;
- the rabbet keeps a floor over the cable lumen and drains to the side.

Both `probe_base_station.py` and `probe_mast_slice.py` check that each lip catches the rail
independently on both bases, and that the three seated bolt holes and adjacent cable passages
are open.

Not validated: latch feel and fatigue, creep under sustained load, actual gust loads and print
strength across layers. No separate dock test piece is exported: check the latch click, release
and play on the first printed base and lower tube before relying on it outdoors.

### Weather

The mast is a cable conduit outside the sealed box: the RTK lead leaves through the root's side exit
and lands on the floor jack, which faces down outside the box. The mast is designed to shed rain and
drain what gets in, not to be airtight; nothing is sealed. CAD checks cover the hat, the riser
drip seat, the closed release-window locations, the open underside weeps and the dock latch
rabbet. No gate models water, so drainage is design intent until the hose test:

- **Top:** the hat covers the riser's open top and cable notch. Its plate covers the whole riser
  from above; the skirt and duct stay at least 2 mm off the riser walls, beyond the few-millimetre
  capillary rise of a gap that wide. The cable leaves through the notch under the plate and enters
  the duct from below, so it hangs in a drip loop. The kerf stops water tracking under the plate
  back to the skirt.
- **Riser/elbow seam:** lapped like shingles (the riser socket is outside the elbow spigot). The
  riser's bottom edge overhangs the 46 mm seat by 2 mm, and the elbow slopes away below it at 45°.
- **Bolted joints:** the release windows are gone. The bolts enter from the sides and are not
  seals. The lower tube and extension each have a Ø3 mm underside weep beyond the spigot tip,
  clear of the inserted part. Leave the weeps open.
- **Dock:** the channel is open at the bottom and at the box front, so it drains under its own
  weight. The latch rabbet is open to the top and to the tube's -x side, and its floor keeps 1.8 mm
  over the cable lumen.
- **Root end, under the box floor:** the open end faces rearward and the cable exit faces +x; the
  root's top window sits directly under the floor and its bottom window faces down (not gated).
  This is the conduit's sheltered low drain and the cable exit.

Not validated: a hose or spray test, wind-driven rain into the duct, bolt holes or root,
condensation, UV, freezing, wind load and hat-tab retention. Passing the hose test is necessary,
not sufficient. Tape the RTK SMA joint as before, and do the hose test before outdoor use.

![Hat and riser top cut at y = 0](prev_base_station_mast_hat.png)

![The dock from front-left: the rail in the channel mouth between the base knuckles, the lid stop wedge and the latch tab](prev_base_station_mast_dock.png)

![The dock cut 30 mm behind the box front face](prev_base_station_mast_dock_section.png)

Tube socket clearance is 0.4 mm per face. Push each spigot to its shoulder and align the
cross-hole. Fit one **M4 × 60 stainless through-bolt** at each of the three joints, with
a flat washer on both sides and a locknut. Snug the nut without crushing the print.
Check that the connector passes beside the reinforced webs. Remove the bolts to pull the
structural joints apart; there are no release switches.

Hat tabs: 2 mm thick with a 20 mm free length, deflecting 1.2 mm over the 3.5 mm bumps (0.90 %
strain). They catch after a 0.2 mm lift. Press the hat down until both tabs click; pull both tab lips
outward to remove it. Retention under wind load is not qualified.

Print in PETG with a 0.4 mm nozzle and 0.2 mm layers. The lower tube stands rear end down,
the extension spigot end down, and the riser elbow end down. Print the elbow side-down, the
rear fitting upright and the drip hat plate-down, as exported. Use an outer brim on each
tube. The lower tube's cable exit interrupts the first-layer rim, and the extension
lands on the narrower spigot ring. Paint removable supports on the tube parts only:

- **Lower tube:** under the dock rail and lid stop. Check the rear cable-exit arch.
- **Extension:** under the shoulder **29.3 mm above the bed**, where the collar steps out
  **5.4 mm per side**.
- **Riser:** under both hat catches.

Keep supports out of the bolt passages, weeps, cable bores and snap gaps. The plate measures
233.0 × 187.8 × 457.2 mm before brims; allow 458 mm of usable Z and leave room for the brims.

The printed mast alone is estimated at 16.4 N, centred 695 mm ahead of the back wall (15.6 N at
650 mm until the lower tube grew 3 in on 2026-12-21; 548 mm on the 117 mm deep box; solid PETG in
CAD; excludes the antenna, cable and fasteners). The mount is sized for 17.5 N at 715 mm. Check
the complete assembly's weight and balance, and load-test it before mounting outdoors.

![Three upright tubes, elbow, rear cable fitting and drip hat on the mast print plate](prev_base_station_mast_print.png)

The 50 x 50 x 5 mm section has 1.95x section modulus and
2.44x bending stiffness versus the prior 40 x 40 x 4 mm revision; versus the original 30 x 30 x 3 mm
section, 4.63x and 7.72x respectively (same material). These are section comparisons, not a load
rating. Upright printing puts tube bending tension across layer bonds; the calculated dock
margins do not qualify the upright tubes for wind loading.

## Print order

0. **`base_station_bore_gauge.stl`**, roughly 20 min: the eight bores increase from Ø13.6 to
   Ø15.0 mm in 0.2 mm steps, starting at the diagonal notch. With the notch on the left,
   the owner selected the **second hole (Ø13.8 mm)**. The gauge file is unchanged.
   - Pick the bore your antenna base slides into snugly and can still turn in.
   - If that isn't the current bore, set `ant_base_d` (or `ant_fit`) in the `.scad` so that `ant_base_d + ant_fit` equals it, and rerun the checks.
1. **`base_station_fit_plate_no_pad.stl`**, the insert the boards stand on, which is also their
   fit check: put the real Orange Pi with its Intel 5300 and HaLow HAT, and the Zero with its RTK
   and HaLow HATs, on its posts.
2. **`base_station_coupon_print.stl`, `base_station_coupon_lid_print.stl` and `base_station_coupon_pin_print.stl`** (and, for the square-post mount, **`base_station_saddle_test_print.stl`**), roughly 1 h. Print these before anything else of the revised design. The coupon is a 77 × 79 mm box with the same rim, groove, relieved skirt, two clips, a short (50 mm) hanger (for the square post's saddle test; the round-pole base has none), **one** hinge set and one antenna post. Its lid prints top-up on supports, as the box lid does. See "What to check on the coupon" below.
   - Slide the pin in from the left until its tip snaps past the right knuckle; the lid must swing freely to its stop. Squeeze the prongs and pull: the pin must come out.
   - Fit a HaLow jack in the post:
     - push the U.FL end up the 44° slot into the box; the slot is 4.5 × 6.5 mm, so check the plug passes;
     - push the jack up the shaft from below until its thread comes through into the bore;
     - drop the O-ring and nut down the bore and tighten with an 8 mm deep socket of outside diameter ≤ 13.3 mm;
     - screw an antenna on and check that its base turns snugly in the bore.
   - Pour a little water into the bore and watch it leave by the weep hole and the open shaft bottom, not the slot.
3. **The base, floor down:** on a round pole, **`base_station_round_8in_print.stl`** (7.60 in pole)
   or **`base_station_round_11_5in_print.stl`** (10.925 in), with the matching rear jaw and two
   keys ([ROUND_POST_MOUNT.md](ROUND_POST_MOUNT.md#print): solid infill over the jaw and the floor
   in front of it); on the square post, **`base_station_print_no_risers.stl`**, with the hanger.
   Then **`base_station_lid_print.stl`** (top-up, on supports) and **`base_station_pin_print.stl`**
   (on its flat). Clear the supports from the lid's underside, ribs, skirt and knuckles, then fit
   the pin. Verify the coupon first. Also print **`base_station_power_box_print.stl`** (floor
   down, rails up, no supports)
   and **`base_station_cord_keeper_print.stl`** (flange down).
4. **`base_station_mast_print.stl`**, one separate job: three upright tubes, elbow, cable
   fitting and drip hat. Remove the tube brims and supports. Hold the latch tab down and slide
   the lower tube's rail into the box's floor channel until it clicks. Seat the extension,
   elbow and riser, then fit one through-bolt per joint. Check the rear cable exit beside the SMA bulkhead.
   Feed the antenna lead down the open riser, lay it in the riser notch, and leave a drip loop below the hat.
   Press the hat down until both tabs click.
   The 2026-12-15 box's lid opens past the mast's stop wedge to its own stop.

For the square post, the saddle is `base_station_saddle_print.stl`; it is the mount half of the interface and normally prints as part of the post clamp. Print it floor-down, exactly as exported. The round-pole base needs none.

Default print settings:
- PETG, 0.4 mm nozzle, 0.2 mm layers. Use supports on the upright mast tubes as described above
  and under the lids' plates, ribs, skirts, knuckles and clip straps.
- **Solid floor:** 18 bottom layers (3.5 mm).
- **Walls:** 7 wall loops, 6 top layers.
- **Seam:** rear (away from the hinge).
- **Colour:** white or another light colour (see Limits).

The lid prints top-up. Support each clip on the outside and keep supports out of its 0.65 mm
recess and the window. Clear the recess completely so the tab can move without pulling the skirt
with it. Knuckle bores print teardrop-roofs up.

### The flat-floor base, the insert and the power box

- [Flat-floor base](base_station_print_no_risers.stl), here with the hanger for the square
  post's saddle; the round-pole bases are the same base with the jaw instead of the hanger and a
  solid slab where the saddle seats were. Against the old standard base (no longer printed) it
  has no board posts, pilot holes or raised interior mast-dock pad. The main underside
  prints flat on the same plane as the mast receiver, **11.5 mm below** the standard base.
  The two-lip T-slot has a 4 mm roof without an interior pad. Recesses keep the post saddle
  and cable fittings at their original seats. Use the revised
  two-hook mast; it sits 11.5 mm lower on this base. The lid clears the mast over its whole swing
  in CAD. Print as exported, main underside down; the antenna posts stand on the bed. Support the
  saddle-seat and cable-well roofs where needed (the saddle recess is a flat 107 mm roof 11.5 mm up).
  Keep supports out of the mast slot, the latch pocket
  and the power box's two dovetail slots (they print without supports: 50° flanks and a 19 mm
  roof bridge). The mast slot and both power box slots open onto the bed at the front edge: if
  you use a brim, keep it out of them (it follows the outline in and fills them), and use the
  slicer's elephant-foot compensation so their mouths print true.
  Clean the recesses so both saddle arms seat. The Ø25.2 mm power pass-through
  runs straight through the 15 mm slab into the power box; seal it round the two leads from
  inside with duct-seal putty. Check the latch and lid travel unloaded before mounting. The
  standard dock's load estimates do not qualify this variant.
  To keep the original board elevations, use 17 mm supports at all four Orange Pi positions,
  4 mm at the four Pi Zero positions and 28.6 mm at the two rear HaLow HAT positions. Check
  clearance with the actual Intel 5300 under the Orange Pi before fastening.
- [Fit plate without the dock pad](base_station_fit_plate_no_pad.stl): the boards' plate for the
  flat-floor base, 257.8 × 203.2 mm. It drops straight in through the rim flange's
  258.8 × 204.2 mm opening with 0.5 mm all round and lies on the floor. Its back edge is
  notched round the hanger backing (the 108 mm block 5 mm in from the back wall); push the
  plate back against the backing and the notch centres it. All ten standoffs, their pilot holes
  and both port centres keep their box coordinates. The ports are Ø13 and Ø37 mm clear holes,
  so fit the floor jack first: it seats on the box floor as on the bare base, and the plate fits
  over it. The Orange Pi's four posts are 15.4 mm, so it sits at its standard-base height; the
  Zero and its HAT stand 1.6 mm higher than on the standard base's posts.
- [Power box](base_station_power_box_print.stl) and [cord keeper](base_station_cord_keeper_print.stl)
  for the flat-floor base: see the 2026-12-15 section at the top, and the 2026-12-21 (last) one
  for its 4 in width and its fit. Only the flat-floor base has the slots the power box hangs from.

`python3 probe_base_station.py` regenerates the round-pole bases, the flat-floor base with the
hanger and the no-pad fit plate, along with the other prints listed under [Checks](#checks-python3-probe_base_stationpy).
For individual exports, use OpenSCAD 2021.01 with `--export-format binstl` and `-D 'coupon=false'`:
- **Round-pole base:** use [the enclosure source](base_station_enclosure.scad) with
  `-D 'part="print_round"' -D 'round_pole_in=7.60'` (or `10.925`). Export to
  `base_station_round_8in_print.stl` (or `base_station_round_11_5in_print.stl`).
- **Flat-floor base with the hanger:** use the enclosure source with
  `-D 'part="print_no_risers"'`. Export to `base_station_print_no_risers.stl`.
- **No-pad fit plate:** use the enclosure source directly with `-D 'part="fit_plate_no_pad"'`.
  Export to `base_station_fit_plate_no_pad.stl`.
- **Power box and cord keeper:** `-D 'part="power_box_print"'` and `-D 'part="cord_keeper_print"'`.
  Export to `base_station_power_box_print.stl` and `base_station_cord_keeper_print.stl`.

Published STL SHA-256 prefixes (2026-12-21, last): round-pole base `15de23b9faa0` (7.60 in pole,
326 × 314.8 × 125.7 mm) and `6e5b52a9e213` (10.925 in, 326 × 328.3 × 125.7 mm), flat-floor base
with the hanger `958aab8ea9aa` (326 × 260.7 × 125.7 mm), power box `4adfb7cd62eb` (113.0 × 110 ×
138 mm), cord keeper `6daf8ea6ddca`, lid `08f15c3c94e3` (289.2 × 238.8 × 84.4 mm), coupon lid
`83b7a0f36165`, mast print `996b4b2cdc68`, no-pad fit plate `077fd6e02849`.
These identify the published files. Re-exporting can reorder identical facets and change the
hash. Compare mesh bounds, volume and facets without relying on facet order, and check critical
sections such as the Ø13.8 mm antenna bore.

The bolt-only mast's canonical mesh SHA-256 (with the 457.2 mm lower tube, 2026-12-21) is
`1693b522fbb9d4777d8c464ed8bd371f1bab70892cbd4c9307e3f4b0e2fa5816`.
`canonical_mesh_digest` in `../mounts/build_printables.py` ignores facet and vertex order,
not changes to the triangulation.

The flush-bottom base and lid cleared the rigid mount from near seat through the full 30 mm
descent in CAD on the square mount. Both saddle-arm bearing faces remain at their original height. The spring leaf is designed to
flex past the lug; check seating and latch engagement unloaded at ground level before
installing the box.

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

Saddle (square-post mount only):
9. The spring leaf must be free of the saddle floor all the way round (0.6 mm gap at the bed side). Free it with a blade if the first layers have welded it.
10. Stand the saddle on the bench, lower the coupon's hanger onto the two tongues and press down: it must click. Lift: it must not come off. Reach into the notch in the saddle floor from below, push the leaf's bottom strip back, and lift: it must come off.
11. Rock the seated coupon: play should be under about 0.5 mm in every direction.

Fitting the hinge: close the lid on the base so the knuckles interleave, push the pin in from the left until the barbed tip clicks past the right-hand knuckle, then swing the lid through its range. Pin play is 0.6 mm in the 5.6 mm bores. If the printed bores are tight, run a 5.6 mm drill through by hand rather than forcing the pin. Confirm on the coupon before printing the full enclosure.

## Parts to buy

| Qty | Part |
|---|---|
| 1.0 m | **4 mm sponge** silicone or EPDM cord. **Not solid cord:** solid cord needs about ten times the closing force. The calculated loop is 951 mm. |
| 2 | **U.FL (IPEX1) to SMA-female bulkhead pigtails, 300 mm**, D-flat 1/4-36 thread, for the two HaLow antennas. Their own 4 in (100 mm) pigtails do not reach. |
| 3 | **U.FL to RP-SMA-female bulkhead pigtails, 500 mm**, D-flat 1/4-36 thread, for the Intel 5300's three antennas. Its 8 in (200 mm) pigtails do not reach. |
| 1 | The RTK HAT kit's IPEX-to-SMA pigtail for the RTK floor jack. **Confirm each pigtail is the panel-nut type.** |
| 6 | O-ring about 6 mm ID × 1 mm, or a bead of neutral-cure silicone. Post jacks (five): under the nut on the bore floor. RTK jack: in the floor seat under its body hex. |
| – | Neutral-cure RTV silicone to seal pigtails and plug unused cable slots from the inside; leave all post drains and shafts open |
| – | Duct-seal putty for the power pass-through round the two power leads |
| 1 | An extension cord whose grounded socket end has three outlets and passes the Ø72 mm floor hole (sections up to 57 × 38 mm) |
| 10 | M2.5 screws, plus the HATs' M2.5 × 11 mm standoffs. Self-tap them into the 2.2 mm post pilots. |
| 3 sets | M4 × 60 stainless mast through-bolt, two flat washers and one locknut per structural joint |
| – | Self-amalgamating tape for the RTK floor joint |
| tool | 8 mm deep socket, outside diameter ≤ 13.3 mm, to tighten the jack nuts down the antenna bores |

## Assembly

On a round pole, the base goes on the pole first, empty
([ROUND_POST_MOUNT.md](ROUND_POST_MOUNT.md#mount)); do the steps below with it there, skipping
step 9.

1. **Cord:** press the cord into the rim groove. Butt the ends at the back with a dab of silicone, and add a few dabs along the front.
2. **Antenna post jacks:** fit these before the boards.
   - Put the lock washer on the jack, against the body hex.
   - Feed the pigtail's U.FL end into the bottom of the post shaft and up its sloped slot into the box.
   - Push the jack up the shaft, thread first, until its thread comes through the D-hole into the bore. The D-flat stops it turning.
   - Drop the O-ring down the bore onto the thread, then the nut, and tighten with the 8 mm deep socket.
   - Leave the cable a little slack in the shaft so it hangs in a loop below the slot mouth.
   - Inside the box, fill the slot round the cable with RTV.
   - On the round-pole base the middle rear post's shaft opens under the jaw, beside the pole:
     its jack is easier to fit before the base goes on the pole.
3. **RTK jack:** feed it through its D-hole from inside, with the O-ring in the floor seat under the body hex. Fit the lock washer and nut outside.
4. **Power:** pass both bricks' plugs up through the Ø25.2 mm pass-through, one at a time. Seal
   round the two leads with duct-seal putty once the boards are wired.
5. **Orange Pi:**
   - It goes on the four 17 mm posts right of centre (15.4 mm on the no-pad fit plate), **turned
     so its RJ45/USB block faces the back wall** and its USB-C and HDMI face the right wall.
   - The 17 mm is for the Intel 5300 and its three U.FL plugs underneath: plug in its three
     pigtails first.
   - Fit the HaLow HAT on its header, on 11 mm standoffs.
6. **Zero, RTK HAT and HaLow HAT:**
   - The Zero goes on the four 4 mm posts by the left wall, header to the front.
   - The RTK HAT goes on its header, on 11 mm standoffs; plug in its IPEX pigtail first.
   - The HaLow HAT goes on top, on 11 mm standoffs at its front holes.
   - Its two back holes screw into the two 28.6 mm posts.
7. **Pigtails:**
   - HaLow: the right end-wall post to the Orange Pi's HaLow HAT, the left end-wall post to the
     Zero's.
   - WiFi: the three rear posts to the Intel 5300.
   - RTK: the floor jack (left of centre) to the RTK HAT on the Zero.
   - The Orange Pi's own WiFi antenna stays loose inside the box.
8. **Close:** press down on the lid over each side clip until it clicks. The strap rides out over the peg and springs back with its window round the peg.
   - **Open:** hook a fingertip behind the beveled tab below the crossbar, pull the strap outward just far enough to clear the peg (about 3 mm; 3.5 mm if the lid has slid sideways, away from that clip, in its hinge play), and lift that corner of the lid a few millimetres. Do the same on the other side, then lift the back of the lid. It swings forward over the hinge until its hinge leaves stop on the base's front wall, a little past level (188°). Do not lean on the open lid.
9. **Square-post mount** (details in `MOUNT_INTERFACE.md`):
   - Fit the post mount to the post, saddle level, arms pointing away from the post.
   - **Hang:** hold the box level above the saddle, back wall toward the post, and lower it so the two tongues enter the two pockets behind the back wall. Press down until the leaf clicks over the lug. **Floor down:** the post shafts must point down to drain.
   - **Remove:** reach under the back of the box, push the leaf's bottom strip toward the post with one fingertip (through the notch in the saddle floor) and lift the box 25 mm. Unplug the antennas' leads first if they are short.
10. **Outside:**
    - Slide each antenna's base into its post bore and screw it onto the jack, so it stands vertical.
    - Screw the RTK antenna lead onto the floor jack, wrap that joint in self-amalgamating tape, and leave a drip loop in every cable.
11. **Power box** (flat-floor base):
    - Push the extension cord's socket end up through the Ø72 mm floor hole from below. Slip the
      cord keeper round the cord inside the box, flange up, and seat its spigot in the hole.
    - Plug both bricks into the cord end's outlets, coil the spare
      lead inside and leave a drip loop in the extension cord below the box.
    - Tie the extension cord to the post below its drip loop, so the box does not carry its
      weight (the mount check allows for 1.5 m of it).
    - Lift the box under the base's front right, rails in the two slots at the front edge, and slide
      it back. Near the front it rides up about 1.2 mm over the gate, then drops into its seat.
    - **Remove:** lift the box about 2 mm (1.2 mm clears the gate; it has room for 2.5) and pull
      it forward.

## Measure before printing: these are assumptions, not data

1. **Orange Pi 4 Pro holes:**
   - Assumed: 89 × 56 board with the Pi HAT pattern 58 × 49.
   - Holes 3.5 mm from the header edge, at 27.5 and 85.5 mm from the RJ45 end.
   - No published drawing was found. Check it on the fit plate.
2. **Orange Pi USB-C and HDMI:** on the long edge opposite the header, about 15 and 32 mm from the
   button end (read off the user manual's photo). The cable room (`usb_reach`, `usbc_reach`,
   `hdmi_reach`, `sd_reach`, `zero_reach`) is measured from each port face.
3. **Clearance under the Orange Pi:** 17 mm posts for the Intel 5300, modelled on an M.2-to-mini-PCIe
   adapter as 51 × 30 × 7.5 mm with its three U.FL plugs below it, 6.5 mm above the floor.
4. **RTK HAT** (on the Zero, under its HaLow HAT, since 2026-12-15):
   - Modelled as the Waveshare LC29H(BS) base-station HAT: 65 × 30.5 mm on the header, IPEX antenna socket, with an IPEX-to-SMA cable in its kit.
   - That model is **inferred** from "rtk gps basestation hat", and the size matters only for the clearance probes.
5. **HaLow HATs: models unknown.**
   - Both are modelled as full-size HATs with the card's U.FL 45 mm from the header edge: 65 × 56.5 mm on the Zero (its two back holes need the 28.6 mm floor posts), 65 × 56 mm on the Orange Pi's four holes.
   - Heltec lists its HaLow HAT at 90 × 50 mm; a pHAT needs no tall posts. Either moves `hat_holes` and `hat_post_h`.
6. **Pigtail reach:**
   - Routes are estimated from the assumed U.FL positions (items 3 to 5) at 212 mm (the Orange Pi's HaLow) and 262 mm (the Zero's) against 300 mm cables; 442, 321 and 356 mm (Intel 5300 to the left, middle and right rear posts; 305 mm to the post at x = +70 on the base with the hanger) against 500 mm; 88 mm (RTK) against 170 mm.
   - Each estimate counts the slot, the drip loop and the jack's 25 mm of hex and heat-shrink.
   - Confirm on the fit plate and the coupon post.
7. **Cable slot:** 4.5 × 6.5 mm, sized for a U.FL plug of about 3 × 2.5 mm. If yours does not pass, raise `cab_h` or `cab_w` and rerun the checks: the asserts keep the slot climbing clear of its own height.
8. **Antennas and connectors:**
   - The antenna facts come from **reseller listings** for the Amazon item, B0CTXL61LY (Tenmory 915 MHz, 3 dBi, SMA-male, about 193 × 13 mm). The Amazon page itself was not opened. The owner's HaLow antennas came with 4 in (100 mm) U.FL to SMA-F cables.
   - **WiFi antennas:** their bases sit in the same Ø13.8 mm post bores. A base much thinner than 12.6 mm needs a printed sleeve (below).
   - The connector type and whether the antenna swivels are unconfirmed.
   - **Antenna fit:** the owner selected the second hole on the Ø13.6–15.0 mm gauge, counting
     from the diagonal notch. The bore is Ø13.8 mm; the model assumes a Ø13.4 mm antenna base
     plus 0.4 mm of diametral clearance.
   - The bores cannot go below about 12.4 mm, because the jack washer and an 8 mm socket must fit down them. A base much thinner than 12.6 mm needs a printed sleeve in the bore. Ask for one.
   - **Coupling nut:** if the antenna's SMA nut spins separately from its body, it cannot be turned inside a snug bore. The design assumes you turn the whole antenna to screw it on.
   - The HaLow antennas and the RTK lead must end in SMA-male, the WiFi antennas in RP-SMA-male to match their bulkheads. A TNC-ended survey lead needs a TNC-to-SMA adapter outside.
9. **The Intel 5300 in the Orange Pi's M.2 slot:** the slot is M-key (PCIe) and the 5300 is a
   mini-PCIe card, so it sits on an adapter whose size is assumed. Measure the card, adapter and
   plugs against the 17 mm posts. (The HaLow cards are on HATs: the MM6108 mini-PCIe cards talk
   SPI/SDIO through their HATs, not PCIe.)
10. **Power box contents:** sized for a three-outlet grounded socket end 38 × 57 × 70 mm with the
    Orange Pi's 5 V 3 A USB-C brick (65 × 48 × 32 mm) on its end outlet and the Raspberry Pi
    12.5 W micro-USB supply (45.1 × 45.1 × 27 mm) on a side outlet; the Zero's supply then
    stands 1.8 mm off the box's right wall. A single-socket end with a cube tap and a brick each
    side needs 110 mm across and does not fit the 95.6 mm inside. The floor hole passes sections
    up to 57 × 38 mm; the keeper fits cords up to 10.9 mm (12/3 SJTW). Check yours against
    `pb_cord_end`, `pb_brick_opi`, `pb_brick_zero` and `pb_cord_d`.
11. **Weights:** the mount check adds 1.57 kg of hardware to the printed parts, each item where
    it sits and each pigtail at the front end of its route (`BOX_HARDWARE` in
    `probe_base_station.py`): the Orange Pi with heatsink, HaLow HAT and
    its own antenna 0.14 kg; the Intel 5300 on its adapter 0.03; the Zero with both HATs 0.07;
    standoffs, screws and seals 0.07; the two HaLow antennas with pigtails and jacks 0.16; the
    three WiFi antennas with theirs 0.18; the RTK pigtail 0.02; the bricks and socket end
    0.7; and 1.5 m of cord hanging below the box 0.2. Only the Orange Pi 4 Pro board (58 g, a
    reseller listing) and the Intel 5300 card (7 g, Intel's figure) are published; the rest are
    rounded-up guesses. Weigh yours. If a group is heavier, put your figure in `BOX_HARDWARE` and
    rerun the checks: the mount is sized for 5 kg in all, centred at most 130 mm ahead of the back
    wall.

Every one of these except the weights is a named parameter at the top of the `.scad`: `opi_xy`, `opi_holes`, `opi_h`, `zero_xy`, `hat_holes`, `hat_post_h`, `port_rtk`, `port_power`, `tw_y` (where the posts sit along the end walls), `ant_base_d` and `ant_fit` (the post bores), `cab_h` and `cab_w` (the cable slots), `pig_halow_len`, `pig_wifi_len`, `ufl_*`, `gland_hole_d` and the power box's `pb_*`. Change the value, then rerun the checks.

## Checks (`python3 probe_base_station.py`)

1. **Builds the STLs** (the round-pole bases for both pole sizes and the flat-floor base with the hanger, lid and pin; coupon base, lid and pin; the no-pad fit plate, the power box and cord keeper, bore gauge, saddle, saddle test piece and mast; the standard base, with the board posts in its floor, only for the probes). It runs `../mounts/check_mesh.py` (read-only) on each:
   - closed solids, bed contact, printer volume;
   - the print-in-place gate on multi-body prints: each body reaches the bed, every gap is ≥ 0.35 mm, and no flat overhang hangs over the other body.
2. **Island check on every print except the two lids** (they print top-up on supports by design). Each print is sliced every 0.2 mm, and each region of a layer must overlap the layer below. This catches a body's own mid-air starts, which the PIP gate does not look for.
3. **Hinge sweep.** It turns the lid about the hinge in 2° steps and measures how close the lid comes to the base near the axis (within 42 mm of it: this check is about the knuckles).
   - The hinge must stay clear (more than 0.3 mm; the axial knuckle gaps are 0.8 mm) from 6° until 6° before the open stop.
   - The stop must lie past 184° (the leaves' stop, 188°).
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
5. **Mount interface** (see `MOUNT_INTERFACE.md`): the hanger and both saddles pass the mesh gate and the island check in their print poses; the box drops 30 mm onto the saddle touching nothing but the spring leaf; seated, it is clear, and moving it 0.6 mm sideways, fore-aft or up hits solid (up: the leaf, and only the leaf). The installed mast's CAD weight and centroid must stay within the dead load the mount is sized for (17.5 N at 715 mm), and so must the loaded box (5 kg, centred up to 130 mm ahead): the flat-floor base, lid, no-pad plate, pin, power box and keeper as solid PETG, plus the assumed hardware, each item where it sits (Measure before printing, item 11). The round-pole box is counted the same way without its jaw, which belongs to the clamp; the box and the jaw together must tip the pole no harder than the rated box would.
6. **CSG probes on the closed box:**
   - the lid clears the base, and its plate seats on the rim;
   - Both clip straps catch under their pegs when the lid is lifted past the **0.7 mm** latch underlap;
   - the boards, HATs, jacks with their heat-shrink, the jack nuts, the 13.4 mm modeled antenna bases in the post bores, and the pass-through's putty all clear the box and each other.
   - the cable room beside each board (owner 2026-12-15) clears the box, the lid, the ports and the
     other board; on the flat-floor base the boards on the no-pad plate do too.
   - the dock clears the lid every 4° from 0° to 188°; so does the mast on the standard base. On
     the flat-floor base the mast and the power box clear it at 90°, 128°, 164° and 188°.
   - the hinge pin clears every knuckle when installed; pulled out 1 mm its barb catches the last base knuckle, pushed in 1 mm its head lands on the first;
   - antenna posts, on the standard base, the coupon, the flat-floor base with the hanger and the
     round-pole base at both sizes: each post's and bridge's footprint, less the open shaft, is
     solid in its first 0.2 mm above the bed (with the posts starting 11.5 mm up, as before
     2026-12-21, it fails: negative control); a 10.8 mm column, the jack hex's path, runs clear
     from below the bed to 0.2 mm under each panel (run 0.5 mm into the panels, it hits: negative
     control); and the lid, opening from 0.25° to 60°, clears everything behind the back wall's
     outer face (the round-pole jaw without its skirt cut is hit at 0.25°: negative control).
   - clip tabs occupy the side-edge plane along their full width while their recessed springs
     remain free of the fixed skirt.
   - flat-floor base: the no-pad fit plate's footprint drops from above the rim to the floor
     without touching the base; seated, it clears the base, the floor jack and the pass-through.
     Moved 0.6 mm back, or 0.6 mm sideways once pushed back, it bears on the hanger backing.
   - power box, under the base with the hanger and both round-pole bases: seated it clears the
     base and hangs on its seat flanks (0.05 mm lower is contact); pulled 1 mm forward the gate
     holds it, pushed 1 mm back the slots' ends stop it; lifted 1.25 mm its rails and body slide
     all the way out clear, but not unlifted; lifted 2.45 mm (the gate's 1.2 plus the 1.3 to
     spare, from the model's echo) it is still clear of the slab, and at 2.55 mm it meets it. It
     clears the mast, and the flat-floor saddle, port and lid probes include it; the three-outlet
     cord end and both bricks fit inside it; the cord keeper sits clear in its hole and is
     located by it.
   - round-pole base, both pole sizes: the lid closes on its rim clear of the jaw (with the cut
     under the lid's back skirt removed, it hits the jaw: negative control) and stays clear of it
     opening; the rear jaw, both keys' paths from fully above the jaws down to seated, and the
     pole clear the box, the lid and the rear posts' antennas; the jacks, nuts and antenna bases
     of all three rear posts clear the base and the lid; inside, the box is the flat-floor base,
     solid for solid.
7. **Previews:** `prev_base_station_*.png`.
   - `_tower` is a cut through the right antenna post: bore, jack, open shaft and the climbing cable slot.
   - `_section` is a cut through a hinge.
   - `_lid_print` is the lid in its top-up print pose.
   - `_clip` is a cut across a clip: eave, strap, window, peg and pad.
   - `_relief` is a side cut through the back: the relieved skirt, the hanger and the saddle.
   - `_mounted` is the box on its saddle from behind; `_saddle` and `_saddle_test` are the saddle prints.
   - `_round_mounted` is the round-pole base on its pole with the rear jaw and keys; `_print` is
     that base in its print pose, and `_fit_plate` the insert.
   - `_layout` is the round-pole base from above, front edge down: boards green, cable room red.
   - `_power_box` is the round-pole base with the power box under it and its contents.

The model also asserts, at compile time:
- **SMA jacks:** panel ≤ 3.175 mm, with at least 5.54 mm of thread left outside for the antenna's coupling nut.
- **Prints:** the base, the top-up lid and the pin each fit the printer.
- **Round-pole jaw:** the slab and floor in line with the jaw and the end posts' bridges alone hold
  at least 3 times the design load (12.2 calculated); the jaw stays under the rim. The clamp's own
  sections: keys 3 times, rails and jaw walls 2 times (`round_post_mount.scad`).
- **Hinge:**
  - pin play (0.6 mm) ≤ the 1.395 mm play allowance; knuckle wall over the pin bore's teardrop ≥ 2.5 mm;
  - pin prong strain ≤ 1.2 % through each bore, and the slot stays inside the last knuckle;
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
- **Clips:** modeled root strain ≤ 0.6 % at the 4.1 mm design travel, lid and peg capacity ≥ 700 N each,
  and at least 0.5 mm of modeled overlap with the stop after axial play, print allowance and gasket load.
- **Mount** (`mount_interface.scad`): leaf strain ≤ 1.5 %; uplift capacity ≥ 100 N; with the box and the mast's dead load, margins of 2 on the arms, 3 on the latch and 3 on the tongues for the two 100 N cases (the outward one at z = 50); the hanger stays under the lid skirt; the rear antenna posts' root gussets clear the saddle. The enclosure echoes the latch load for the outward pull at its own lid top (2.44 with the 2026-12-21 mast; 2.6 before).
- **Power box:** its slots stay clear of the saddle arm seats, the RTK jack's well and the end
  wall, with ≥ 4 mm of slab over them; the pass-through opens inside it, clear of the slots; the
  socket end's section passes the cord hole and the keeper fits inside; lifted over the gate it
  has ≥ 1 mm to spare before it meets the slab.
- **Posts:** clear of the clips and the corner radius; the rear posts stay on the back wall's straight run, their shafts apart and, on the hanger's bases, clear of the saddle; each bore takes the washer and an 8 mm socket, holds ≥ 5 mm of the antenna base and keeps a 2.5 mm wall.
- **Pigtails:** every route ≤ its cable minus 20 mm.
- **Floor:** the floor jack and the pass-through clear the posts and the walls.

## Limits

- **Not physically validated.** The first print showed a catching lid and weak clips; the printed hinges subsequently fused. The 2026-11-25 revision increases hinge/cord clearances and latch engagement, but **the revised enclosure, clips, hanger and saddle have not been printed.** Print the coupon and the saddle test piece first and go through "What to check on the coupon".
- **Strength is calculated, not measured.** Clip retention, peel movement and the mount loads are hand calculations with assumed PETG strengths (40 MPa along layers, 12 MPa tension and 8 MPa shear across layers, E = 1900 MPa). No load test or FEA was run. The round-pole base's joint and clamp figures also assume solid plastic in those sections (see its print notes) and an assumed split of the load between the jaws and the keys. The hinge and wall changes of 2026-11-13 are dimension increases only.
- **One overhang is not ideal:** the outer 3.5 mm of each clip peg's keel (a 2 mm wide strip) prints from one end with nothing under it. Everything else that faces down is on the bed, a 50° slope, or a bridge held at both ends.
- **Antenna clearance:** the relaxed clips pass 1.70 mm inside the modeled 13.4 mm antenna bases
  (0.90 mm allowing the full 0.8 mm axial shift). Confirm with the actual antennas.
- **Clip against its pad:** each strap clears its pad by 0.5 mm, less than the hinge's 0.8 mm axial
  play. With the lid pushed fully to one side, the strap on the other side rests on its pad and bends
  about 0.3 mm outward (about 0.5 N) until the lid has opened about 16° (box) or 26° (coupon). That
  strap has moved 0.8 mm away from its antenna, so it still passes it with about 2.2 mm
  (1.7 + 0.8 − 0.3). A wider gap would lengthen the peg's unsupported keel from 3.5 to 4.1 mm.
- **Clip release:** pull only as far as needed to clear the stop: 3.0 mm nominal, 3.5 mm if the lid
  has slid away from that clip (that strap then starts 0.3 mm bent against its pad). The beam model
  checks the full 4.1 mm design travel, including axial play and a 0.3 mm print allowance. Print and
  cycle the PETG coupon first; stop if a clip binds or shows stress whitening.
- **Waterproofing is not certified.** The printed lid alone cannot seal a cable. The O-ring,
  complete potting, waterproof antenna connection and sound print layers are all required.
  CAD checks do not test leaks through layer lines, capillary leakage or sealant adhesion.
- **Rainproofing assumes floor-down mounting.** Mounted any other way, the post shafts no longer drain and the slots no longer climb.
- **Sun:** PETG softens near 80 °C. In direct sun a dark box gets close to that. Print it light-coloured and keep it in the porch shade.
- **The electronics' own heat** (unchecked estimate): about 5–8 W in the sealed 6-litre box. It has three times the surface of the previous 1-litre box, so its rise should be about a third of the 11–18 °C estimated for that box. The bricks sit outside it, in the power box. The Orange Pi needs its heatsink.
- **Power box:** not sealed. The cord hole faces down and the keeper narrows it, but insects and
  damp air get in; the bricks' own heat leaves through it. The pass-through putty is all that
  separates it from the board box. Keep the extension cord's drip loop below the box.
- **Latch margin on the taller box:** see the 2026-12-15 section at the top (2.44 for a 100 N
  outward pull at the lid top with the 2026-12-21 mast; 2.6 before it grew).
- **Box weight:** calculated, not weighed. The 4.34 kg (4.42 kg on the base with the hanger) rests
  on assumed hardware weights (Measure before printing, item 11), and the 5 kg rating (centred up
  to 130 mm ahead of the back wall) on assumed PETG strengths; no mount has been load-tested. On a
  round pole the box and its jaw (1.51 kg; 1.76 kg on the 10.925 in pole) tip the pole with
  9.3 N m (10.2), 89 % (92 %) of what the rated box would: hardware heavier than assumed uses that
  margin up first. Weigh the hardware, and load-test the loaded box on its mount before relying on
  it outdoors.
- **Condensation:** the box is sealed. If water collects inside, drill a 2 mm weep hole at the lowest front corner of the floor, or fit an M12 membrane vent.
- **Not submersible:** at the hinge edge the cord is squeezed only about 15 %, so there the skirt is the main seal.

## Sources

- [915 MHz antenna listing (Newegg)](https://www.newegg.com/p/0XP-06T7-00514) and [desertcart listing](https://www.desertcart.co.za/products/666140616-915mhz-lora-antenna-indoor-3dbi-gain-omni-sma-male-ipex): Tenmory 3 dBi SMA-male with U.FL to SMA-F cables. The [Tenmory listing](https://www.desertcart.co.th/products/617903514-tenmory-915mhz-lora-antenna-indoor-3dbi-gain-omni-sma-male) gives 19.3 × 1.3 × 1.3 cm, which is the 13 mm the bores assume. These are reseller pages for the ASIN, not the Amazon page.
- [LC29H(BS) GPS/RTK HAT](https://thepihut.com/products/lc29hbs-gps-rtk-hat-for-raspberry-pi) and the [Waveshare wiki](https://www.waveshare.com/wiki/LC29H%28XX%29_GPS/RTK_HAT): 65 × 30.5 mm, IPEX antenna socket, IPEX-to-SMA cable in the kit.
- [Orange Pi 4 Pro (CNX Software)](https://www.cnx-software.com/2025/10/25/35-orange-pi-4-pro-an-allwinner-a733-edge-ai-sbc-with-up-to-16gb-lpddr5-wifi-6/): 89 × 56 mm, M.2 M-key PCIe 3.0 x1 NVMe, 40-pin header.
- [Seeed Wio-WM6108 mini-PCIe](https://thepihut.com/products/wio-wm6108-wi-fi-halow-mini-pcie-module) and [CNX on the WM1302 Pi HAT](https://www.cnx-software.com/2025/03/07/seeed-studio-wi-fi-halow-mini-pcie-module-for-raspberry-pi-add-on-board-for-xiao-boards/).
- [Heltec HT-HC01P datasheet](https://resource.heltec.cn/download/HT-HC01P/Datasheet/HT-HC01P.pdf): mini-PCIe, 50.95 × 30 mm, IPEX antenna.
