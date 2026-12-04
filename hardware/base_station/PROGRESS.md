# Base-station enclosure and mast: progress (revisions 2026-11-25 to 2026-12-04)

2026-11-25: cone-face normal and axial gaps 0.6 -> 0.8 mm; knuckle radius 7.0 -> 7.2 mm; skirt gap
1.35 -> 1.7 mm with `so = 4.5 mm` held fixed. Rear lid ribs were shortened to clear the back rim
flange through the larger hinge play. Tower clearance is 1.25 mm; towers shifted 0.25 mm outward and
1.9 mm forward. 4 mm cord, 4.8 x 2 mm groove, 1.2 mm lips. Latch underlap 0.5 -> 0.7 mm; strap
width 24 -> 25 mm; retention 288 -> 293 N; strain 0.57 -> 0.56 %. No physical print or load test.

## Verification status (2026-11-25, superseded for the full suite on 2026-11-26)

On 2026-11-25, `python3 probe_base_station.py` ran with a 900 s timeout and exited 124 after the
enclosure sweep without completing. On 2026-11-26 the full suite ran to completion on the sources as
of that run (finished 22:15): `ALL CHECKS PASS`, exit 0, 1,674 s (see the 2026-11-26 section below).
After the final antenna-position and rear-rib changes, both regenerated STLs pass `check_mesh.py`:
2 bodies, 0.8 mm PIP gap, zero islands; closed/latch/ghost CSG probes pass.
Targeted `probe_swing.py` clip-flex (2.5 mm strap deflection) and 18..184 degree sweeps pass for
box and coupon with no penetration. The closest clip-flex gap is 0.30 mm; wide-arc gaps are
0.63 mm (box) / 0.50 mm (coupon).
The coupon default 0.25-degree run and box `--step 1` run pass all four hinge-play states; the box
gaps are 1.00 mm nominal, 0.45 back, 0.30 forward, and 1.00 down. On 2026-11-25 a 0.5-degree box
attempt timed out after three states; the 2026-11-26 full suite completed all six swing runs.
The `relief=false` coupon negative control still fails as intended (0.30 mm nominal, 1.09 mm forward,
0.58 mm down penetration). Current print, coupon, hinge, clip and relief previews were regenerated
and inspected. No physical print or load test.

## Current CAD status

| Step | State | Proof | Open issues |
|---|---|---|---|
| 0. Reproduce the catch | done | Original as-printed model collides in the full-swing probe | - |
| 1. Hinge/skirt relief | CAD pass | 5 mm pin in 5.6 mm bores; 0.8 mm axial gap; hinge-only sweep clears to the 190° stop | physical print |
| 2. Window-strap latch | Focused CAD pass (flush lid) | Both tabs occupy the lid edge and have free recessed springs. Seat, catch, release and open-arc checks pass on both sizes. | physical release/strength |
| Lid antenna port | Focused CAD pass (sealed lid) | Three drains, sloped spillway, service access and filled-well bypass probes pass; the empty well shows a leak path. | fit and spray-test the assembled coupon |
| 3. Hanger + saddle | CAD pass | Reinforced interface; clamp fit, capture and box-descent gates pass | physical mount |
| 4. Full probe | CAD pass (2026-12-04) | `probe_base_station.py`: `ALL CHECKS PASS`, 296 OK, on the current lid, clips, port, mount and rail dock; `probe_post_mount.py --no-render` passes | physical prints |
| 5. Mast weather redesign | CAD pass (2026-11-26) | 28 mast gates; gated openings listed under "Weather status" below | hose/spray test, then the open physical list below |
| 6. Mast mechanisms | CAD pass (2026-11-26; dock replaced 2026-12-04) | one-tooth joint holds, hat tabs; the box-to-mast rail dock's gates are in the 2026-12-04 section | joint coupon: snap force; dock latch feel and fatigue; one-tooth joints, hat tabs; wind retention; real plug and jacket in the 11.5 x 8 mm duct |
| 7. Box-to-mast rail dock | see the 2026-12-04 section | knuckle and pin keep-out with the old-lug negative control, the lid over 0-184°, insertion, retention, release, roof, latch rabbet; calculated margins, not tested | check on the first printed base and lower tube; latch feel; gust and creep behaviour |

## Current geometry decisions

- Enclosure: 190 x 110 mm interior; 197 x 117 x 46 mm base; 206 x 126 mm lid; board mounts and floor ports unchanged.
- Skirt: `c_s = 1.7`, `t_s = 2.8`, `so = 4.5`; rear relief swept with the hinge axis. Rear ribs clear the flange by hinge play + 0.3 mm.
- Seal: 4 mm sponge cord, 2 mm proud, 4.8 mm wide x 2 mm deep groove, 1.2 mm lips.
- Clips: the 3.6 mm upper spans occupy the former lid edge; the spring relief is recessed
  0.65 mm behind the tabs. The 66.2 mm free length keeps the modeled strain at 0.51% for 4.1 mm
  release. Modeled root capacity rises from 887 to 1280 N; the unchanged window rails still
  limit the clip model to 742 N. Base pegs, 0.7 mm underlap and release travel are unchanged.
- Lid port: three 4 mm drains empty the sump below the SMA O-ring land. The chamber tray falls
  2.4 mm to the outside. The 6 mm cable passage ends in a keyed Ø8.4 × 6 mm sealant well.
  An installed O-ring and fully potted cable are required; see the coupon procedure in `README.md`.
- Antenna towers: clearance gap 1.9 mm (0.65 mm further out for the 2.8 mm straps), 1.9 mm forward; antenna spacing 229.8 mm; slots climb at 44°; routes 155/94/118 mm fit their 200/150/170 mm pigtails.
- Mount: reinforced tool-free hanger and saddle; see [MOUNT_INTERFACE.md](MOUNT_INTERFACE.md) for mating dimensions and load assumptions.

## 2026-11-25: mast latch release validation

- Lowered the keeper-ramp root 0.2 mm. Focused post-edit CSG probes pass: seated tooth contact
  (0 mm³ intersection), tab release sweep and released-lug clearance, both 1 mm pull-off stops,
  and insertion from 6 mm out through the seated position.
- Regenerated `base_station_mast_print.stl`; `check_mesh.py` passes with 11 solids and 0 mid-air
  starts. The three tube sections measure 381.0, 381.0 and 381.1 mm.
- Rain containment was still open on 2026-11-25; the 2026-11-26 redesign below supersedes it.

## GNSS cable gland research (2026-11-25)

- The owner-provided [LC29H module listing](https://www.amazon.com/dp/B0CGX8V2JF?ref=fed_asin_title)
  identifies a Waveshare LC29H GPS module; its listed contents are the module and Pi header, not an antenna
  cable.
- The supplied [GNSS antenna listing](https://www.amazon.com/dp/B0CH88LFS4?ref=fed_asin_title) identifies
  a Waveshare L1+L5 active antenna with SMA-J. It says cable length/connector can be customized, but
  gives no coax outside diameter.
- Local `hardware/mounts/carrier_77603/wiring_overlay.py` says the GNSS antenna is “not on record
  (SMA-male lead).” `hardware/mounts/antenna_mount.scad:64` gives a generic 1.13 mm pigtail, not a
  confirmed outside GNSS cable.
- The riser notch and the hat duct are 11.5 mm wide: the 10 mm straight SMA plug envelope estimate
  from `../mounts/antenna_mount.scad` + 15%. The duct is 8 mm deep, which assumes a jacket OD of
  7.5 mm or less (RG174, RG316, RG58 and LMR-195/240 class leads). The real plug and jacket are
  unmeasured.
- The owner chose a latch that stays releasable while installed. After the 2026-11-26 leaf fix, the
  socket front stays open, and release takes a pen tip pressed onto the leaf.

## 2026-11-26: mast weatherproofing redesign and fixes

Problems found and fixed:

- **Dock latch could not flex (CAD model).** In the CAD model each 1.2 mm spring leaf was bonded to
  its own socket along both sides (68 % of the side-gap volume was solid) and at the hook end, so
  the modelled hook could not drop 1.6 mm to snap on or release. Nothing had been printed, so this
  is a model defect, not an observed failure. Earlier probes moved the leaf rigidly and never tested it
  against its own socket. Each leaf now roots on its outboard 3 mm and runs free with 0.4 mm side
  and under clearance; strain at full travel is 0.52 %. Docking stays tool-free; release takes a pen
  tip.
- **Two tubes floated above the bed.** The riser rested on its 60 mm cap (486 mm² of contact, flat
  face at z = 5 mm). The lower tube rested on its collar and left arm (240 mm², z = 6.6 mm). The cap
  is gone and the carrier is trimmed flush with the tube's -x face; contact is now 17,590, 19,050
  and 19,547 mm².
- **Upward cable hole into the riser.** Replaced by the snap-on drip hat over an open riser with an
  11.5 mm notch. The hat has an 80 mm plate with a drip kerf, a 2.5 mm skirt gap, an 11.5 x 8 mm
  downward cable duct, a locating ring and two snap tabs.
- **Leaf pocket opened into the cable lumen.** It now keeps a 1.6 mm floor and drains through a
  4 x 2 mm weep.
- **Upward socket windows on the exposed horizontal joints.** Those joints keep only their bottom
  leaf, window and lever: 4 levers instead of 6, and 10 print bodies instead of 11.
- **Elbow ledges at both seams.** The inlet is flush with the tube; the outlet seat is 46 mm, so the
  riser overhangs it by 2 mm. The elbow's end slices now sit inboard, so its faces lie on the seams
  (they overlapped the extension and the riser by 0.1 mm).
- **Harness holes.** Removed the side-seam diagnostic, the dormant residual-void branch and the
  bore probe. An unknown part now fails an assertion, and `scad()` rejects any run with a
  stale-name warning or an `ERROR:` line: an unknown part used to render empty and pass as "clear".
  Added a tube bed-contact check.

Verification: `python3 probe_base_station.py` ran to completion on the sources as of the run
(finished 22:15): `ALL CHECKS PASS`, exit 0, no FAIL lines, 1,674 s. That run covers:

- 28 mast mechanism and weather gates;
- lug insertion from 6 mm out to the seat;
- lid clearance every 2° from 0° to 128°, and stop contact at 130° and 132°;
- every export's mesh and island checks; the mast set has 10 solids, a 0.5 mm print-in-place gap,
  0.0 mm droop, zero mid-air starts and tubes of 381.0, 381.0 and 381.1 mm;
- tube bed contact, both saddle insertions, and all six hinge-swing runs.

After that run, the carrier trim box was bounded so it no longer shrinks the preview framing. The
re-export is geometrically identical (5,206 faces, 1,249,971 mm³, same vertex set) and is the
published STL.

At 22:39 another agent working on the post mount added one line to `base_station_enclosure.scad`:
`function enclosure_depth_mm() = Do;` (used by `probe_post_mount.py`). It is a function definition
and changes no geometry. `probe_mast_slice.py` was re-run on the sources after that edit: 36/36 mast
probes pass, and the STL has zero mid-air starts, tubes of 381.0, 381.0 and 381.1 mm, and passing
bed contact. The SCAD hashes were unchanged across the run. The full suite was not re-run after
that edit.

**Weather status: designed, not tested. Nothing is sealed.** Openings into the cable lumen, as
installed. "Gated" names the CSG probe; "model" means read from the model geometry, with no gate.

| Opening | Faces | Protection | Checked by |
|---|---|---|---|
| Riser top, cable notch | up / -x | hat-covered: plate over the whole top; cable leaves via the downward duct | gated: `hat_sky_closed`, `hat_skirt_gap`, `hat_cable_path` |
| Riser socket windows (2) | ±y, sideways | lever-covered only (captive levers, no seal); 8 mm above the riser's drip edge | gated (2026-11-27): `lever_cover`, with the open-lever negative control |
| Riser/elbow seam | down | shingle lap; riser overhangs the seat by 2 mm | gated: `riser_drip_seat` |
| Exposed horizontal joint windows (2) | down | down-facing; no top windows | gated: `exposed_tops_closed`, `exposed_bottom_windows_open` |
| Horizontal seams (2) | around the tube | butt joint, flush elbow inlet; spigot lap inside | seat gated (`joints_seated_clear`); flush inlet from model |
| Dock leaf pocket weep | -x, sideways | under the carrier, at the pocket floor | gated: `pocket_floor`, `pocket_weep_open` |
| Lower tube root windows | up / down | up window under the box floor; down window down-facing | model (one-off check: floor solid directly over the up window) |
| Root side cable exit | +x, sideways | under the box floor | model |
| Root open end | +y, rearward | under the box floor | model |

The gates test geometry only (an opening exists, is closed, or is covered from above); none
models water. Drainage (the bottom windows, the pocket weep, the open root end) is design intent.

**Not rain-qualified** until a hose or spray test passes, and the hose test alone does not qualify
it. Still open, all physical:

- hose/spray test;
- wind-driven rain into the duct, the riser windows and the root;
- condensation, UV and freezing;
- a joint coupon: dock snap force, the one-tooth horizontal joints, the hat tabs;
- wind load and hat-tab retention;
- the real antenna lead's OD and plug against the 11.5 x 8 mm duct;
- the antenna's footprint on the 80 mm plate.

## 2026-11-27: lid antenna port and assembled pin hinge

Owner request: move the inner of the two clumped rear posts (x = 56, 25 mm from x = 81) to the middle
of the hinge side, on top of the lid, with a weatherproof overhang and a wire port into the box.
The owner chose a hood that is part of the lid, with the lid printed on supports and assembled
pin hinges. The lid can print without supports only lying on its top face, so a hood standing on
that face needs supports whether the lid prints with the base or alone.

- Rear posts: x = −72 and +81.
- Lid port: hood centred at x = 0 on the lid top, 50.4 mm tall, x ±12.5, y −11…21.5. The 14.2 mm
  bore has a forward weep. The roof and boss front (y −11) overhangs the lid's front edge
  (y −4.5) by 6.5 mm, with a 3 mm drip lip. The chamber is open at the front. A 6 mm cable pipe
  at y = 12 runs inside the seal line and clear of the front lid rib; its lip (z 59) is 2 mm
  above the jack's heat-shrink end (z 57). The pipe's inner mouth is 29 mm from the hinge axis:
  it moves 52.6 mm at the 130° mast stop and about 58 mm fully open, so leave about 65 mm of
  pigtail slack inside the box.
- Hinge: cone pins removed. One 5 mm printed pin (181.7 mm; coupon 57.7 mm) runs in 5.6 mm
  teardrop bores through all nine knuckles. It has a head at −x and a split barbed tip at +x
  (1 mm barb, 14 mm slot, 0.86 % prong strain), and prints on a 0.5 mm D-flat. Pin play is
  0.6 mm. `hinge_play` stays the 1.395 mm allowance the lid clearances were sized for, so no
  existing clearance moved.
- Prints: base (`print`), lid (`lid_print`, top-up, 99.6 mm tall, on supports) and pin
  (`pins_print`), for the box and the coupon. The coupon also carries the lid port.
- Removed: the cone geometry, its socket-rim and print-pose asserts, and the
  `probe_mast_lugs_pip_clear` gate (it checked the lugs against the flipped lid in the old
  print-in-place pose).
- New gates: `probe_lid_port_sky_closed`, `_drain_open`, `_cable_path`, `_chamber_walls`
  (negative control), `probe_hinge_pin_clear`, `_hold_1mm` and `_seat_1mm`, each run for the box
  and the coupon. The islands check skips only the two lid prints.
- Caller check: the post-mount agent's `probe_post_mount.py --no-render` passes against the new
  enclosure, including its 24 mm setback collision control.

Verification: `python3 probe_base_station.py` ran to completion on source `a3a40f3e7a14ec76`
(the hash was the same before and after the run): `ALL CHECKS PASS`, exit 0, 0 FAIL lines,
2,102 s.
- Every print STL passes `check_mesh.py` as one solid on the bed, and all fit the printer: base
  248.5 × 159.8 × 50.5, lid 211.4 × 137.9 × 99.6, pin 181.7 × 10 × 7, coupon base, coupon lid
  and coupon pin. Islands: 0 mid-air starts on every print except the two lids (skipped: they
  print on supports).
- All seven new gates pass on the box and the coupon (empty where clearance is expected, solid
  for the pin holds and the chamber-wall negative control).
- Hinge sweep: open stop at 190°; minimum gap 0.80 mm from 6° to 184°.
- `probe_swing.py` sweeps: no penetration in any of the four play cases. The smallest moving gaps
  in the 1.39 mm displaced cases are 0.18 mm (box) and 0.03 mm (coupon), lid down. Those cases
  use the full 1.395 mm allowance, while the pin allows 0.6 mm.
- Mast: lid clear from 0° to 128° (65 steps), stop contact at 130° and 132°, lug insertion from
  6 mm out to the seat, tubes 381.0/381.0/381.1 mm, bed contact 17,590/19,050/19,547 mm² (each
  ≥ 14,000).

After the run, the `open` preview showed the lid port's jack ghost floating at its closed
position: `ghost_ports()` drew it with the fixed posts. It now takes `lid_angle` (default 0, which
every probe uses) and swings that one jack with the lid; the `open` view passes `open_deg`. A slack
comment was also corrected. New source `8b5baa7a8300a8ec`. No print part uses the ghosts, so
the published STLs stand. `probe_ghosts_clear`, `probe_ghost_pairs_clear` and
`probe_mast_ports_clear` were re-run on the new source (all empty), and the `open` preview was
re-rendered with the harness's arguments and inspected.

Not tested physically: the pin's snap-in force and barb retention, the supported lid's surface
inside the hood chamber, the hood under a hose, and the real pigtail's slack and bend through
the lid swing.

## 2026-11-27: reinforced mount, rain hood and clip release correction

- The reinforced hanger and saddle pass the mount fit and capture probes.
  `python3 probe_post_mount.py --no-render` passed square fit, dovetail capture, latch, enclosure descent
  and mesh checks. The mast CAD load is 15.6 N at 543 mm, within the 16.5 N at 550 mm design case.
- The lid port passed the sky cover, wind shade, drain, cable clearance and chamber-wall probes on both sizes.
  The old drip lip failed the wind shade gate as intended. Actual jack insertion and water ingress are not tested.
- `python3 probe_base_station.py` completed before the last clip correction: exit 1, 195 OK lines and
  11 failures, all in swing checks around the latches. The first rib layout swept into the pads and pegs,
  and the coupon's relaxed tab could still hit the tall peg at 18°.
- After relocating both ribs and beveling the tab, the focused `probe_swing.swing()` checks on exported
  clip surfaces found zero sampled penetration in the four hinge-play cases on both sizes: 0–15° with
  the intended catch contact masked, 0–20° at 2.5 mm clip deflection, and 18–184° with relaxed clips.
  The flexed gap was 0.30 mm; the coupon's minimum sampled open-arc clip gap was 0.25 mm.
  The full-height box sweep found no sampled interference. Its 2.70 mm minimum is lateral,
  from the rib at x = 101.20 mm to the flat side wall at x = 98.50 mm, not to an antenna.
  At 18° the exact nearest points share y and z in each pose; their (y, z) coordinates in mm
  are (84.242, 38.989) nominal, (85.637, 38.989) back, (82.847, 38.989) forward, and
  (84.242, 37.594) down. The radial shifts change y or z, not the X gap. A near-rim control
  was 0.50 mm clear nominally and 0.40 mm inside the wall under the same downward shift.
  With the pin hinge's nominal 0.60 mm radial play, the coupon's relaxed clips had a minimum
  sampled gap of 0.50 mm from 18–24° across nominal and eight radial directions, with no
  sampled interference. Neither measurement includes axial play or print error.
- Closed clearance, rim seating and latch catch passed for both sizes. The mast still cleared at 128°
  and stopped the lid at 130°. Both base meshes matched the published triangles. Both regenerated lid
  STLs passed `check_mesh.py` as one solid on the bed, 98.6 mm tall, top-up on supports. The clip cutaway
  shows the beveled toe below the bearing crossbar.
  The 99.6 mm lid dimension in the earlier entry refers to the pre-correction prints.

No physical print or load test; print the coupon first. The complete suite was not rerun after the clip fix.

## 2026-11-27: stronger lid clips (option A)

Owner: "the clips that hook/go over the retention stops, on the lid with the lid is on the enclosure
in the closed position need to be significantly strengthened". The owner chose option A: enlarge
both halves of each latch.

- Lid straps 25 x 2.8 mm (were 25 x 2) hang 56.2 mm from roots raised 22 mm above the lid top, with
  3.35 mm window rail ribs (were 2.5) and an 8.6 mm full-thickness crossbar (was 7). Base pegs reach
  0.8 mm further out and their vertical land is 8.3 mm (was 5.5). The side antenna posts sit 0.65 mm
  further out (antennas 229.8 mm apart, 249.8 mm across) and their cable slots climb at 44°.
  Hinge, seal, rim, lid port, board mounts and mount interface are unchanged.
- Calculated hold 742 N per clip, up from 484 N: window rails 742, peg root 745, anchor 887, strap
  840, crossbar 1023. Release 3.0 mm nominal (was 2.2), 4.1 mm with allowances, at 0.56 % root
  strain; about 4.5 N to push each clip over its peg. PETG hand calculations, not a tested load rating.
- `python3 probe_base_station.py` on the final SCAD with the earlier probe scripts:
  `ALL CHECKS PASS`, 206 OK, 0 FAIL, 32 min. It
  republished every print STL and preview: base 249.8 x 159.8 x 50.4 mm, lid 213.0 x 137.9 x 99.4 mm
  (top-up on supports), coupon base 111.6 x 109.7 x 50.4 mm, coupon lid 93.0 x 100.5 x 99.4 mm.
  `python3 probe_post_mount.py --no-render` passes against the new box.
- Axial play: when the lid has slid 0.8 mm away from a clip, that strap needs 3.5 mm of pull, and
  once let go it rests 0.3 mm into its pad. `probe_swing.py --axial` and four new suite runs cover
  both ends of the play: straps held out 4.1 mm to 26°, and relaxed straps 0.35 mm out from 24° to
  the open stop. All pass on both sizes; the smallest sampled gaps are 0.09 mm released and 0.22 mm
  (box) / 0.05 mm (coupon) relaxed. With the straps as drawn, the coupon's run fails as it should
  (0.30 mm into the pad at 24°). The strap leaves its pad at about 16° (box) and 26° (coupon).
  The four runs used the `FLEX_AXIAL` and `WIDE_AXIAL` arguments from `probe_base_station.py`
  outside the earlier full-suite run. [Saved probe output](axial_play_2026-11-27.txt).
- The suite also checks that its strap offsets cover the release travel the SCAD echoes (3.0 + 0.3
  and 4.1 mm).
- The full suite reported a 0.01 mm minimum moving gap for the box with the lid shifted 1.39 mm
  down. A separate diagnostic measured 0.019 mm at 4.75° (x = 0.32, y = 7.22, z = 46.00 mm), at
  the lid-port bore edge near the base rim, not at the clips. The probe excludes the lid's seating
  surface because it rests on the rim when closed.

No physical print or load test; print the coupon first.

## 2026-11-27: sealed lid port and flush clip tabs

- Focused OpenSCAD probes pass on the full-size lid and coupon: the deck has no bypass outside
  the cable bore, the modeled filled well has no through-path, and the three bore drains and
  tray outlets stay open. The unfilled-well and short-curtain controls expose the expected paths.
  Plug, socket, nozzle and cable envelopes clear. Mast clearance at 128° and contact at 130° pass.
- Clip seating, retention contact, edge fill and spring relief pass. The changed regions show
  no sampled interference in `probe_swing.swing()` at 2° steps from 0–26° released and 4° steps
  from 24–184° open, including ±0.8 mm axial cases. With the lid laterally shifted, the minimum
  sampled clearance at the coupon's pad is 0.05 mm with 0.35 mm spring deflection as modeled.
- Both regenerated lid STLs pass `check_mesh.py` as one solid each, 99.4 mm tall. Regenerated box
  and coupon base triangles match the existing base STLs; neither base needs reprinting.
- The sections show the recessed clip relief, keyed well and outward-falling tray.
  No physical fit, load or spray test has been run.

## 2026-12-04: rail dock replaces the hinge-face mast lugs

Owner: the box-to-mast connection "looks puny and like it might have a conflict problem with
hinges". It did: both 12 x 9.5 x 6 mm lugs (x = -85 and -40) sat inside the left hinge set's span
(x -87.8 to -36.2), and the carrier's sockets had to be cut round the knuckles. The lugs, the
carrier collar, its snap leaves and their pocket weeps are gone. In their place:

- an 89 mm hooked rail on the lower tube's top face (12 mm root, 6.5 mm high, 2.5 mm hook over a
  2.5 mm lip), sliding into a channel cut up into a floor pad under the box. The channel enters
  the front face through the 18 mm gap between the left set's base knuckles, 0.8 mm clear of each;
- a 6 x 2 mm thumb latch along the tube's top -x edge, its tooth snapping into a pocket under the
  box's front-left corner, its press tab outside the hinge span. Its rabbet drains sideways;
- a lid stop wedge on the tube top, separate from the dock, first contact at about 129°;
- every dock wall, lip and finger at least 2 mm (two widths of the owner's 1.0 mm nozzle); the
  -x faces of rail and channel lean 47° so both print unsupported (rail on the tube printed on its
  -x face, channel in the base printed floor down). The rear cable spigot at the SMA port is
  unchanged.

Strength, hand calculation in `base_station_mast.scad` (calculated, not tested): 35 m/s gust plus
the dead load gives yaw 41.4 N m, roll 6.8 N m, pitch 15.3 N m, side 86.9 N, pull-off 39.7 N.
Margins old -> new: yaw 0.34 -> 3.06, side and roll 1.54 -> 2.15, fore-aft 2.97 -> 3.39,
pull-off 2.84 -> 4.84. The old lugs' yaw margin reached 1 at about 20 m/s; the rail's at about
61 m/s. The build asserts each new margin >= 2.

The installed mast's CAD centroid moved from 543 to 550 mm ahead of the back wall (the carrier
collar near the box is gone), past the 550 mm the mount was sized for. `mount_interface.scad` now
sizes for 16.5 N at 560 mm: arms 16 MPa of 40 (margin 2.5), latch 127 N of 576 (4.5), tongues
3.2 MPa of 12 (3.8). The box-to-clamp interface is still not checked for wind on the mast.

Verification (this revision's sources):

- `python3 probe_base_station.py`: `ALL CHECKS PASS`, exit 0, 1,786 s, 296 OK lines. Dock gates
  in it: knuckle and pin keep-out clear, old lugs solid (negative control); dock clear of the lid
  at every 4° step 0-184° (47 steps); seated clear; inserts the full 92 mm with the latch pressed
  (3.7°) and releases with it pressed over 25 mm; latch at rest blocks insertion; held 0.6 mm
  forward (latch), 0.6 mm back, 1 mm down and 1 mm either side (rail); channel roof 2 mm; latch
  free span clear, root bonded, rabbet floor over the lumen, rabbet drains. Mast/lid clear at
  0-128° in 2° steps, contact at 130° and 132°. Both full-swing sweeps without the mast: open stop
  190°, minimum gap 6-184° 0.80 mm. All print STLs pass `check_mesh.py` (mast set 10 bodies) and
  the island check; mast dead load 15.3 N at 550 mm, within 16.5 N at 560 mm.
- `python3 probe_post_mount.py --no-render`: pass (fit, capture, wall, latch, descent, meshes,
  no unsupported starts).
- A first full run failed two gates, both fixed before the passing run: the recessed latch tooth
  touched its bar only on a face (11 bodies in the mast print), and the centroid exceeded the
  550 mm sizing.

No physical print or load test. No separate dock test piece is exported: check the latch click,
release and play on the first printed base and lower tube before outdoor use.
