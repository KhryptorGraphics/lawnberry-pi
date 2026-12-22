# Base-station enclosure and mast: progress (revisions 2026-11-25 to 2026-12-21)

Current mast print and assembly instructions: [upright tubes and through-bolt joints](README.md#hinge-side-gnss-mast-first-article-geometry).
The structural through-bolts replace the switch cartridges and snap leaves described in the
historical revisions below.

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
| Lid antenna port | Focused CAD pass (2026-12-12) | Ø13.8 mm bore, open drains and Ø13.3 mm socket access checked; the filled-well bypass check passes | fit and spray-test the assembled coupon |
| 3. Hanger + saddle | CAD pass | Reinforced interface; clamp fit, capture and box-descent gates pass | physical mount |
| 4. Full probe | Historical pass (2026-12-04) | `probe_base_station.py`: `ALL CHECKS PASS`, 296 OK, on the 2026-12-04 single-lip dock sources; `probe_post_mount.py --no-render` also passed on that revision | not rerun on the two-lip dock and Ø13.8 mm bore; current evidence is focused |
| 5. Mast weather | Focused CAD pass (2026-12-12) | Closed socket windows, two open underside weeps, riser drip seat and hat fit checked | hose/spray test |
| 6. Structural mast joints | Focused CAD pass (2026-12-12) | [Bolt-only revision](#2026-12-12-bolt-only-mast-joints): both ends of each passage are open, the unbolted joints pull apart, and the cable clears the webs | physical bolt fit, wind and load testing |
| 7. Box-to-mast rail dock | Focused CAD pass (2026-12-12) | Both bases pass insertion, release and independent lip contact; see [two-lip dock and bolted joints](#2026-12-12-two-lip-mast-dock-and-bolted-joints) for stop checks and calculated margins | printed fit, latch feel, gust and creep behaviour |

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
Margins for this first rail: yaw 0.34 -> 3.06, side and roll 1.54 -> 2.15, fore-aft 2.97 ->
3.39, pull-off 2.84 -> 4.84. The [2026-12-12 two-lip dock](#2026-12-12-two-lip-mast-dock-and-bolted-joints)
supersedes these rail values. The old lugs' yaw margin reached 1 at about 20 m/s; the rail's
at about 61 m/s.
The build asserts each new margin >= 2.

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

## 2026-12-11: upright mast print layout (superseded center-post cartridges)

The lower tube prints rear end down, the extension spigot end down, and the riser elbow end down.
All four switches are two-body print-in-place cartridges: a carrier with a compliant jaw and a
lever on an integral pivot. The lever prints flat and open; no supports. The exported plate
measures 247.0 × 222.85 × 381.1 mm and contains 14 watertight solids (three tubes, elbow, cable
fitting, hat, four carriers, four levers). The mesh gate found all 14 on the bed, a 0.459 mm
minimum PIP gap and 0.0 mm² of cross-part droop area. The focused mast slice passes 47/47. The
lever is retained against lifting only: with the cartridge off the tube it can slide off the
pivot, so push it back on from below. The closed position is a stiff jaw stop, not a finger
snap. Grip strength and cycling are unmeasured; bench-cycle each switch before outdoor use.

| Tube | Bed contact | Print constraint |
|---|---:|---|
| Lower | 856 mm² | Rear cable exit interrupts the rim; keep the cable alignment and use a brim. |
| Extension | 282 mm² | Brim the spigot ring and support the 5.4 mm shoulder step at Z = 29.3 mm. Flipping gives 900 mm² of bed contact, but its free snap leaf starts in mid-air at Z ≈ 358 mm. |
| Riser | 900 mm² | Brim the open rim and support the pivot shelves and hat catches. |

`mast_print_layout_ok` replaces the horizontal full-face contact check. It checks the upright
tube heights, end contact and the four switches' full flat faces. It also checks that the seven
parts printed without supports have zero mid-air starts. The old side-down plate fails this
layout gate as expected. The mesh gate, all 42 focused mast probes and Ruff passed; the full
`probe_base_station.py` suite was not rerun for this revision.

Use at least 382 mm of usable Z. The [print instructions](README.md#hinge-side-gnss-mast-first-article-geometry)
identify where to paint tube supports and where to keep them out. The CAD checks do not qualify
the upright layer bonds for wind loading. No physical print or load test has been run.

## 2026-12-12: two-lip mast dock and bolted joints

- Both bases use an 89 mm T-rail in a matching slot with two 4.8 mm retaining lips. The
  flat-floor base retains its flush underside and 4 mm roof with no interior pad. The old
  one-sided rail and groove do not mate with the revised parts.
- The three structural mast joints take M4 × 60 through-bolts through reinforced passages
  beside the cable. The rear cable fitting and drip hat do not take bolts.
- Standard dock calculation at the same modeled gust and dead load: yaw margin 3.06, side
  and roll 6.51, fore-aft 6.64, pull-off 4.84. The last single-lip model gave 36 N/mm hook
  line capacity, with margins of 3.96 for side and roll and 6.23 fore-aft. These are not
  tested loads and do not qualify the flat-floor base, bolted joints, or post clamp.
- The original dock revision passed 58 CSG checks across several focused runs and four STL
  mesh gates, before the probe lists were consolidated. The later focused rerun passed
  43 CSG checks: 36 from `mast_dock_cases`, three standard lid-stop cases, and four antenna
  service and drain cases (lid and coupon). Neither total is a full-suite or mast-slice count.
- The standard lid cleared at 128° and contacted its mast stop at 130° and 132°. The
  flat-floor lid cleared at 162° and contacted at 164°. Neither a physical print nor a
  load test was performed.

SHA-256 prefixes for the dock revision: standard base `4eb1220c4a78`, flat-floor base
`648a2e516ecd`, mast `eb26677b2f1a`, standard fit plate `f1ed9b7757a3`. The bore-size correction
below replaces those two base exports but not the mast or fit plate.

## 2026-12-12: Ø13.8 mm antenna bore

On the Ø13.6–15.0 mm gauge, the second hole from the diagonal notch is Ø13.8 mm. That is
the owner's selected fit. The model uses a Ø13.4 mm antenna base plus 0.4 mm clearance.
The gauge range and STL are unchanged. The recommended 8 mm deep socket is at most
Ø13.3 mm on the outside.

| Regenerated print | SHA-256 prefix |
|---|---|
| `base_station_print.stl` | `083bf0969907` |
| `base_station_print_no_risers.stl` | `0db660eff56c` |
| `base_station_lid_print.stl` | `83e7ad566f26` |
| `base_station_coupon_print.stl` | `43a3ece09bc1` |
| `base_station_coupon_lid_print.stl` | `15286e603328` |
| `base_station_lid_support_free_roof.stl` | `7ba86778fff5` |

Mesh sections measured Ø13.8 mm at three depths in each bore; all six mesh gates passed.
The antenna service, drain and clearance checks passed on the revised CAD. The split-lid
deck and tray did not change. The revised enclosure has not been physically print- or spray-tested.

## 2026-12-12: bolt-only mast joints

The three structural joints now use one Ø4.6 mm side-to-side passage each for an M4 × 60
through-bolt. The cartridges, mounting studs, release windows and structural snap leaves
are gone. Each horizontal tube has a Ø3 mm underside weep clear of the seated spigot.
The dual-lip rail, box latch, rear cable fitting and drip hat are unchanged.

`base_station_mast_print.stl` (`499fe039530c`) is 233.0 × 187.8 × 381.1 mm, with six closed
solids on the bed. The scoped CSG checks passed: 26 for mast, joint and nearby clearances
and 11 for the dock on both bases. A Ø4.2 mm virtual gauge traversed all six mating
bolt-hole halves on the exported mesh. No physical print or load test was performed.

## 2026-12-13: no-pad fit plate fits inside the flat-floor box

`base_station_fit_plate_no_pad.stl` was the whole 190 × 110 mm interior floor. It could not
pass the rim flange's 182.6 × 102.6 mm opening, and its back edge overlapped the hanger
backing, the 108 × 5 mm block on the back wall that stands 25 mm above the floor. The plate now
has its own selector, `part="fit_plate_no_pad"`: 181.6 × 101.6 × 18.6 mm, 0.5 mm inside the
opening all round and notched round the backing with 0.5 mm each side. The ten standoffs and
pilots keep their box coordinates and heights. The jack and gland holes keep their centres and
grow to Ø13 and Ø28 mm (the floor jack seat and the gland keep-out, plus 0.5 mm a side), so
both seat on the box floor under the plate.

CSG checks on this target only: seated, the plate clears the flat-floor base, the floor jack
and the gland; its footprint clears the base from the floor to 1 mm above the rim. Moved
0.6 mm back, or 0.6 mm sideways after 0.4 mm back, it bears on the backing. With `fp_c=-0.3`
both clear checks report contact. Swept through `base_station_print_no_risers.stl` from the
floor to the top, the exported plate footprint overlapped nothing, with 0.50 mm minimum
clearance. `check_mesh.py` found one closed solid; the island check found no mid-air starts.
The post sections at 4.5, 10 and 17 mm match the previous file.

Boards on the plate stand 1.6 mm higher than on the standard posts. Lifted 1.87 mm, the board
ghosts clear the closed lid, the flat-floor base, the plate and the port hardware; lifted
1.89 mm, they touch. The 0.28 mm left is the Orange Pi's assumed 16 mm RJ45/USB block under
the lid ribs. SHA-256 prefix `01414ab64030`. No physical print was performed.

## 2026-12-15: larger, deeper box, board layout and power box

Owner: "shorten the orangepi standoffs by 1.6mm so it sits at the original height"; "extend the
basestation box to be 2.5 times as deep, and 3 inces wider long ways, and 4 inches wider on the
short side"; the Zero against the left wall and the Orange Pi moved so its USB cables have room,
with "necessary clearence on all sides"; "add a enclosure under the basestation box" for the two
power bricks, "with a hold large enough for a 3 pronged extension cord end to pass through"; the
lid "can be printed as one piece" (supports are fine). The lid is reprinted.

- **Box:** interior 266.2 × 211.6 mm, 106.25 mm from floor to rim (`deep = 2.5`). Every
  lid-interface height follows the rim (`rim_dz` = 63.75 mm), so rim, seal, hinge, clips and post
  tops keep their sections. The lid is still one print, `base_station_lid_print.stl`: one closed
  solid, 289.2 × 238.8 × 99.4 mm top-up on supports, standing on the two strap toes as before.
- **Boards:** the Zero 7 mm off the left wall; the Orange Pi turned 90° with its RJ45/USB block
  toward the back wall. The cable room (70 mm RJ45/USB, 57 mm USB-C, 50 mm HDMI, 15 mm SD and
  buttons, 60 mm behind the Zero's ports) is a keep-out; `probe_keepouts_clear` and
  `probe_plate_ghosts_clear` hold it clear of the box, lid, ports and the other board on both
  bases. On the no-pad plate the Orange Pi's posts are 15.4 mm.
- **Ports:** HaLow A on the right end-wall post (250 mm pigtail, 228 mm route), HaLow B on the
  left rear post (200 mm, 178 mm), 282 mm apart. The M16 gland hole is a Ø25.2 mm pass-through
  over the power box.
- **Power box:** 150 × 110 × 139 mm on two dovetail rails in slots in the flat-floor base's slab,
  held by a 1.2 mm gate, with a Ø72 mm cord hole and a slotted cord keeper. Eight CSG probes cover
  the seat, gate, slot ends, the slide lifted and unlifted, and the keeper; two more cover the
  mast and the contents. The flat-floor saddle, port and lid probes include it.
- **Mast:** the stop wedge keeps its place, so the print is unchanged (canonical mesh digest
  `7e00b6e2…`). The deeper box's lid passes over it.
- **Open stop:** the first full run failed the box's wide swing runs at 184°: 0.15 mm (nominal)
  to 1.54 mm (lid back in its play) into the base's front wall at the hood. Single-angle runs put
  first contact at 183.9° nominal and 182.8° with the lid back, before the leaves' 188° stop. The
  lid now rests on its hood's 17.5 mm roof block. The box's wide runs end at 182°, and
  `probe_lid_hood_stop` checks the contact at 184°.
- **Mesh:** the same run failed `check_mesh.py` on both bases: one zero-area facet on each end
  wall, from the end-wall cable slot's hull. Its lead-in `e` went from 1.5 to 1.6 mm. The slot's
  ends lie in air, so no surface moved; the coupon prints are identical with either value.
- **Mount:** `mount_interface.scad` now carries a 4 kg box at v = -120 and the mast at v = -660.
  The probe gates the loaded box (3.86 kg at 117 mm) and the mast (15.6 N at 650 mm). The asserted
  margins hold; the outward 100 N at the new lid top is echoed at margin 2.7, under the rule of 3.
  The pin, saddle and both post clamps match their previous meshes (canonical digests).

After the last model change: `probe_post_mount.py` and `probe_round_post_mount.py` pass,
`probe_mast_slice.py` passes 60 of 60, and `probe_base_station.py` ends ALL CHECKS PASS: 320
checks, with the two lids' island checks skipped as they print on supports. No physical print
or load test was performed.

## 2026-12-15 (later): the owner's board stacks and antennas

Owner: the HaLow antennas have "4 inches of antenna cables", the regular WiFi "twice that long";
"the regular wifi antennas connect to the intel 5300 card on the bottom of the orangepi" (three
antennas); the Orange Pi's own WiFi "will keep its small pigtail antenna and be housed inside the
box"; "the halow card is on hats as the top most hats on the pizero and orangepi"; the end-wall
posts "will be the halow antenna holders"; "the rtk hat is on the pizero". The hinge pin "needs
to be the correct lenth and curcumfrence".

- **Stacks:** the Zero carries the LC29H(BS) RTK pHAT with the HaLow HAT on top, so the HaLow
  HAT's two back floor posts grow from 16 to 28.6 mm. The Orange Pi carries a HaLow HAT on its
  four holes and the Intel 5300 underneath (assumed 51 × 30 × 7.5 mm on an M.2 adapter, plugs
  6.5 mm above the floor). Board positions and cable room are unchanged.
- **Antennas:** HaLow on both end-wall posts (306 mm apart), the Intel 5300 on the two rear posts
  and the lid port, RTK on the floor jack. Routes from the assumed U.FL sockets: HaLow 212 and
  262 mm, Intel 5300 316, 393 and 326 mm (lid port with 65 mm of swing slack), RTK 88 mm. The
  owner's 4 in and 8 in pigtails cannot reach slots 50 mm above the radios; the owner chose to buy
  300 mm (HaLow) and 500 mm (WiFi) pigtails rather than move the boards or the posts.
- **Pin:** unchanged and correct. The hinge sets did not move: the pin is 181.7 mm overall for the
  175.6 mm knuckle run (-87.8 to 87.8), its shank 5.0 mm (circumference 15.7 mm, a 0.5 mm print
  flat) in bores measured Ø5.59 mm in all nine knuckles of both bases and the lid. The CSG probes
  pass: clear installed, the barb holds 1 mm out, the head seats 1 mm in.

After these changes `probe_base_station.py` ends ALL CHECKS PASS (320 checks; the two lids'
island checks skipped as they print on supports), including the board, plug and keep-out
clearance gates with the new stacks. No physical print or load test was performed.

## 2026-12-15 (later): weight of the radios and antennas

Review: the loaded-box check still added a flat 0.3 kg of boards, set before the Intel 5300, the
five outside antennas and their pigtails were in the design.

- **Hardware:** `probe_base_station.py` now adds the hardware item by item (`BOX_HARDWARE`), at
  box-frame y values the enclosure echoes as `LOADPOINTS`: antennas on their jacks, each pigtail
  at the front end of its route (the Intel 5300's U.FL sockets for the two rear posts), the
  bricks in the power box and the hanging cord at the cord hole. That is 0.67 kg of boards,
  radios, antennas, pigtails and fittings, and 0.9 kg in and under the power box (bricks, socket
  end, cube tap and 1.5 m of hanging cord). Only the Orange Pi 4 Pro board (58 g, a reseller
  listing) and the Intel 5300 card (7 g, Intel) are published figures; the rest are rounded-up
  assumptions (README, Measure before printing, item 11).
- **Result:** 4.43 kg centred 119 mm ahead of the back wall (3.86 kg at 117 mm before): over the
  4 kg the mount was sized for, and within 1 mm of its 120 mm. `mount_interface.scad` now sizes
  the saddle for a 5 kg box centred up to 130 mm ahead, and its asserts hold there: latch 160 N
  (3.6 on 576 N), arms 11.3 MPa (3.5 on 40). The outward pull at the lid top, echoed but not
  asserted, rises to 221 N: margin 2.6 (was 2.70), still under the rule of 3.
- **Prints:** unchanged. Against a copy of the enclosure with these edits reverted, both bases'
  and the board ghosts' CSG trees differ only by one empty group from the new echo. The box
  load feeds only the mount's asserts and echoes; the saddle and post clamp CSG trees matched
  before and after the 5 kg change.

Checked after the change: every file that includes `mount_interface.scad` compiles without a
warning or a failed assert, and the gate passes on the published STLs at 5 kg and 130 mm and fails
at 4 kg. The full `probe_base_station.py` run was not repeated. No hardware was weighed and no
physical load test was performed.

## 2026-12-20: stronger round-pole front jaw and clamp

Owner: the 8 in front jaw (`round_post_mount_8in_print.stl`) "has a weak spot and breaks easily
under load. it needs to be at least 3 times stronger", and "the tabs on both sides that holds the
two pieces around the pole together needs significantly strengthening as well". After a first
pass that strengthened only the clamp: "you made every part of the part stronger except the weak
point that breaks". The exact fracture location was not reported. Then: "its still not strong
enough between the part that goes around the pole and the part the attaches to the basestation
box".

- **The weak section (calculated):** 463 cross-sections of the front jaw's STL, every 0.25 mm from
  the arm tips to the block, under the arms' load from `mount_interface.scad` (5 kg box, mast,
  100 N down on the box), the leaf and its legs left out (they hang from the rear wall). At the
  front edge of the leaf's floor hole (v = 17.9 to 18.3) only two 7.3 x 16 mm strips of floor
  beside the hole carry the arms: Z = 623 mm³, 53 MPa (29 with the box and mast alone), with sharp
  corners at the hole's ends. Everywhere else: 11.3 MPa or less (the arm roots).
  `mount_interface.scad` asserts the arms, latch and tongues, not this section.
- **Fix** (`round_post_mount.scad` only; `saddle()` and the box are unchanged): a wall each side of
  the front jaw's saddle, |x| 50.45 to 58 (beside the hanger, 2 mm inside the box's rear antenna
  post gussets), v 0.45 to 31.5, from the floor's underside to the rear wall's top. Swept the same
  way on the new STL: Z = 4076 mm³ there, 8.1 MPa (4.5 with the box and mast alone); the highest
  along the saddle is now the unchanged arm roots, 11.3 MPa.
- **Saddle to collar:** the 2026-12-12 jaw tapered from the saddle's 38 mm rear wall into the
  collar through a block 38 to 50 mm high; the first pass of this entry kept the 38 mm where the
  block met the saddle. Now one solid block the jaws' full height from the saddle's rear wall
  (v = 24.7, behind the hanger keep-out line at v = 21.5, now asserted) to the split, 116 mm wide
  at the saddle, as wide as the keys allow at the collar. 532 sections, every 0.05 mm from
  v = 24.725 to 51.275, just short of the pole bore at v = 51.28 (8 in, against a rebuild of the
  2026-12-12 jaw that matches its STL's size and volume), plus point checks up to the bore and at
  the old collar's front edge; ratios rounded down: vertical bending Z at least 4.45 times the old
  at every sampled section (lowest at the bore, where the old collar wall is widest); sideways at
  least 3.07 times (lowest just behind v = 31.5, where the side walls end).
  The new jaw's narrowest sideways section, 149,977 mm³, is just in front of the keys, where the
  jaws' height sets it. The old jaw's narrowest vertical section is at the front edge of its
  collar (v = 41.28), where the collar wall starts: about 12,600 mm³, about 3.2 MPa in case (a).
  The box's weight alone does not explain a break there, so the cause may be a load or failure
  mode this model leaves out (sideways or twisting loads, the layer bond at the step).
- **Clamp (the tabs):** each key's 5 mm side walls bent off its back across the print layers, and
  on the front jaw a 10 mm curved wall carried the rails, notched where the saddle's block met it.
  The keys reached only 50 mm up the 64 mm rails. Now: jaws and rails 110 mm tall (64); the rails
  grow out of the solid block; rear jaw wall 15 mm (10); rails 5 mm further out, half-span 21 mm at
  the bottom (17); keys 124 mm long (64) with 10 mm side walls (5). The pawl, rack and wedge taper
  are unchanged.
- **Estimate** (echoed as `ROUND saddle floor` and `ROUND clamp`; asserted: the floor strips and
  the keys at 3 times the design load, the rails and jaw walls at 2; assumed PETG strengths and,
  for the clamp, an assumed load split; not a test). Times the design load with 100 N on the box,
  8 in pole: floor strips 0.8 -> 4.9, keys 0.2 -> 5.0, front jaw at the rails 1.0 -> 11.1, rails
  2.3 -> 11.1, rear jaw wall 1.9 -> 17.1, arms 3.5 (unchanged). The front jaw: 0.8 -> 3.5 times,
  now limited by its arms.
- **Prints:** both front jaws, both rear jaws and the key, all larger (solid volume): 8 in front
  jaw 299 -> 605 cm³, rear 85 -> 225, key 21 -> 65. The square-post mount and the saddle test
  pieces share the saddle and its narrow floor strips; they are not changed.

Checked: `probe_round_post_mount.py` passes on both sizes (pole fit; key insertion, seating,
locking, release and side pull, including the rails' top 15 mm on its own; the keys drawing the
jaws together; shelf roots; service clearance; box descent; mesh and island checks). No physical
print or load test was performed.

## 2026-12-21: one-piece round-pole base

Owner: "It broke at the weakest point where there are only two thin parts that connect the part
that goes around the pole, and on the other side of the part the connects to the basestation box.
redesign the basestation box so those are no two pieces that fit together, but one side of the
pole connection and the basestation box all prints as a single peice. The connection must be very
very strong"; "When your done delete the old print files that are no longer valid"; "the flat
floor basestation box design is desired, because the pi computers will be installed on the insert
that fits into the basestation box (the insert has the risers)".

- **Where it broke:** as calculated on 2026-12-20, the two 7.3 × 16 mm strips of saddle floor
  beside the latch leaf's slot, between the collar and the saddle the box hung on (53 MPa, 0.8
  times the design load below).
- **Model** (`base_station_enclosure.scad`, `round_post_mount.scad`): `base(true, pole_in)` is the
  flat-floor base with `round_post_mount.scad`'s `front_jaw()` on its back wall in place of the
  hanger plate (the backing inside stays). The jaw stands from the slab's underside (z = -11.5,
  the bed) to the collar's 110 mm (z = 98.5); under the lid's back skirt, out to 1.5 mm behind
  it, it stops 1.5 mm under the skirt and ramps up at 45° behind that. At the wall it spans
  x = -60.5 to 65.5, 0.5 mm into both rear antenna posts' bridges, over their 26.9 mm depth, then
  tapers to the keys. A foot under each bridge (z = -11.5 to 0, 0.3 mm inside the bridge's faces,
  as coplanar faces left zero-area facets) stands it on the bed; the shafts stay open through the
  feet. The slab keeps no saddle seats. Parts: `print_round` (`round_pole_in`), `round_jaw` (the
  dead-load split), `round_mounted`; the `layout` and `power_box_view` previews show this base.
  `front_jaw()` lost the saddle, its side walls and their strip estimate, and the separate front
  jaw print is gone; the whole-floor `fit_plate()` is removed.
- **Strength** (calculated: PETG assumptions, solid plastic; the 5 kg box at 130 mm, the mast's
  16.5 N at 660 mm and 100 N down at the box centre, 30.3 N m at the back wall): the jaw where it
  leaves the wall 0.13 MPa; the slab and floor in line with the jaw and the post feet alone
  (184.4 × 15 mm), 4.4 MPa: 9.1 times, asserted at 3. The clamp is unchanged: keys 5.0, rails and
  front jaw 11.1, rear jaw wall 17.1 times on the 7.60 in pole (10.925 in: 4.7, 10.5 and 16.3).
- **Dead load:** the round-pole box without its jaw, 4.46 kg at 119 mm ahead of the back wall
  (rated 5 kg at 130 mm); the jaw 1.07 kg, 32 mm behind the wall (10.925 in: 1.24 kg at 37 mm).
  Box and jaw tip the pole with 9.4 N m (10.1) of the rated box's 10.4 (11.1).
- **Prints:** new `base_station_round_8in_print.stl` (326 × 314.8 × 125.7 mm, 2348 cm³ solid) and
  `base_station_round_11_5in_print.stl` (326 × 328.3 × 125.7 mm, 2482 cm³). The lid, pin, coupon,
  insert, power box, keeper, bore gauge, mast, saddle prints and the flat-floor base with the
  hanger keep the previous run's size and volume (the mast also its canonical digest); the rear
  jaws, the key and the square-post mount are byte-identical.
- **Deleted, no longer valid:** `round_post_mount_8in_print.stl` and
  `round_post_mount_11_5in_print.stl` (the separate front jaws); `base_station_print.stl` (the
  base with the board posts in its floor) and `base_station_fit_plate.stl` (its fit-check
  plate); the eight `base_station_lid_support_free_*.stl` (they fit only the 197 × 117 mm box);
  `base_station_print_no_risers.3mf` (a slicer project holding the 249.8 × 159.8 mm base from
  before 2026-12-15) and `round_post_mount_key_print.3mf` (the 64 mm key from before
  2026-12-20); and the preview of the old clamps, `prev_round_post_mounts.png`. The square-post
  mount, the saddle and the flat-floor base with the hanger stay.

Checked: `probe_base_station.py` passes (337 checks, none failed), including the round-pole
base's at both pole sizes: mesh and island gates, the lid closed and opening clear of the jaw
(the jaw without its skirt cut hits it: negative control), the rear jaw, keys' paths and pole
clear of the box, lid and rear antennas, the inside unchanged solid for solid, and both dead-load
gates. `probe_round_post_mount.py` passes on both sizes with the new front jaw (pole fit, key
insertion, seating, locking, release and side pull, the keys drawing the jaws together, meshes).
No physical print or load test was performed.

## 2026-12-21 (later): antenna posts on the bed, three rear posts, no lid port

Owner: "double check all the work you just did"; "the antenna mounts on each side does not go all
the way to the floor and leaves floating points. make those go all the way to the print bed. Also
on the side that has the pole mount move those antenna mounts further towards the edges and put
one in the middle as well so that antenna mount on the cover is no longer necessary".

- **Double check of the one-piece base:** the published hashes matched their files, no doc linked
  a missing file and none mentioned a deleted one. An overhang audit (downward faces over 20 mm²,
  steeper than 45°, above the bed) found what the island check had missed, because the posts grow
  out of the walls: on both flat-floor bases each end-wall post and its bridge started at the box
  floor, 11.5 mm above the bed, on a flat 26 × 32 mm underside (649 mm² each), and on the base
  with the hanger so did both rear posts (666 and 558 mm²). The other downward faces print as
  designed: the rim flange's 45° underside, the 19 mm roofs over the power box slots, the mast
  channel's roof, the 14 mm shaft panels, the RTK tool well and the hinge knuckles. On the base
  with the hanger the saddle recess has a flat 107 × 103 mm roof 11.5 mm up; its print notes
  already say to support it.
- **Model** (`base_station_enclosure.scad`): `post_z0(flat_floor)` (`posts_to_bed`) starts every
  post and its bridge block at the print bed, the slab's underside on the flat-floor bases; each
  shaft opens at the bed. Rear posts: `rear_posts_round` x = -120.6, 0, +120.6 (the ends of the
  back wall's straight run, and the middle, in the jaw); `rear_posts_hanger` x = -120.6, +70,
  +120.6 (the saddle keeps the middle; the third stands just right of it, its bridge 7 mm from the
  saddle). The jaw spans the wall between the end posts' bridges (`rj_span`, 210.2 mm) and merges
  into them, 261.2 mm along the wall; the feet are gone, as the bridges now reach the bed; the
  middle post's shaft and cable slot are cut through the jaw. The lid antenna port is removed (the
  `lid_port_*` modules, their probes, rain gates and the hood stop); `ghost_ports()` and `ghosts()`
  take the rear posts instead of a lid angle; the open lid stops on the leaves at 188°
  (`LID_SWING_DEG`, the mast sweeps run to it); the lid's print-height echo measures to the clip
  straps' raised returns (84.4 mm). The pigtail routes cover every rear post of both layouts.
- **New checks** (`probe_base_station.py`, on the standard base, the coupon, the flat-floor base
  with the hanger and the round-pole base at both sizes): `probe_posts_on_bed`,
  `probe_post_shafts_open` and `probe_lid_swing_back_clear`, and on the round-pole base
  `probe_round_jacks_clear`. Negative controls: the posts 11.5 mm up (`posts_to_bed=false`), the
  jack column 0.5 mm into the panels (`post_shaft_gap=-0.5`), and the jaw without its skirt cut
  (`rj_notch=false`). That last control first passed vacuously: the back skirt is above the hinge
  axis, so opening lifts it and moves it forward, and by 1° it already cleared the uncut jaw; the
  sweep now starts at 0.25° and 0.5°, where it is hit. The lid-port probes and controls are gone.
  `rj_inside` is inset 0.01 mm from the walls: with the slots at different x on the two bases, a
  region ending on the walls' inner faces left 54 zero-volume vertices that the harness read as a
  solid difference.
- **Strength** (calculated, same assumptions): the jaw where it leaves the wall 0.08 MPa (was
  0.13); the slab and floor in line with the jaw and the end posts' bridges alone (261.2 × 15 mm)
  3.1 MPa, 12.9 times (was 9.1), asserted at 3. The clamp is unchanged.
- **Dead load:** the round-pole box without its jaw 4.42 kg at 118 mm ahead of the back wall
  (rated 5 kg at 130 mm); the jaw 1.51 kg, 29 mm behind the wall (10.925 in: 1.76 kg at 33 mm).
  Box and jaw tip the pole with 9.5 N m (10.4) of the rated box's 10.4 (11.1). The box with the
  hanger: 4.50 kg at 115 mm.
- **Deleted:** the flat-print lid kit, which fitted only the box from before 2026-12-15 and called
  the removed lid port (`LID_SUPPORT_FREE.md`, `base_station_lid_support_free.scad`,
  `probe_lid_snap.scad` and `prev_base_station_lid_support_free.png`, never committed; copies in
  `/tmp/ap/retired`), and the lid port's preview, `prev_base_station_lid_port.png`.
- **Prints:** `base_station_round_8in_print.stl` 2675 cm³ solid (was 2348) and
  `base_station_round_11_5in_print.stl` 2872 cm³ (was 2482), same bounds;
  `base_station_print_no_risers.stl` 1549 cm³ (was 1485); `base_station_lid_print.stl` 289.2 ×
  238.8 × 84.4 mm, 381.5 cm³ (was 99.4 mm tall, 395.7 cm³), and the coupon lid likewise 84.4 mm
  tall. Every other print has the same canonical mesh digest as before this change (the saddle
  test piece and the square-post mechanisms are byte-identical); the mast's still matches its
  recorded digest.

Checked: `probe_base_station.py` passes (336 checks, none failed): the new post gates on all five
bases and their three negative controls, the round-pole base's checks at both pole sizes, the
hinge sweep (the enclosure's open stop now found at 190° in 2° steps, as the coupon's always was:
the leaves' stop), and the dock and mast clear of the lid every 4° to 188°.
`probe_round_post_mount.py` and `probe_post_mount.py` pass. No physical print or load test was
performed.

## 2026-12-21 (last): 4 in power box and its fit; the shorter box reverted

Owner: "make the basestation box 2-1/2 inches shorter, and make the power block enclosure 4 inches
wide (instead of about 6 which it is now) (moving the second slot it fits into on the bottom of the
basestation box away from the edge of the wall)", "2-1/2 inches shorter vertically". After looking
at the shorter box: "we need to revert it so the inside depth of the basestation box is returned to
4 inches deep", "yes, full revert". Then: "i just looked at the basestation box, and its perfect.
make sure the power brick enclosure will mate with it correctly".

- **Box height: reverted.** A box 2.5 in shorter (42.75 mm from the floor to the rim) was built
  and checked the same day, then fully reverted: every source and doc edit made for it is undone
  (the box depth, the lid's moved cross rib, the round-pole jaw's trim above the box, a channel
  through the hanger backing, the cable slots' lead-in and the mast lid-stop checks). The base is
  again 106.25 mm from the floor to the rim inside and 113.75 mm tall with the lid. Exported from
  the restored sources before the power box was re-applied, all fifteen prints had the same
  canonical mesh digests as before the change.
- **Power box: kept** (`pb_x`, `pb_keep_od`, `power_contents()`). 101.6 × 110 × 138 mm (inside
  95.6 × 104 × 130 mm; was 150 mm wide). Its left wall and slot are unchanged; the right ones moved
  48.4 mm toward the middle, to 61 mm in from the box's right end wall (was 12.6 mm). The cord
  keeper's flange is 92 mm across (was 96), so it goes in past the walls. The modeled contents are
  the owner's three-outlet socket end (assumed 38 × 57 × 70 mm) with the Orange Pi's brick on its
  end outlet and the Zero's supply on a side outlet, 1.8 mm off the right wall. A single-socket end
  with a cube tap and a brick each side needs 110 mm across and does not fit. Two new asserts: the
  keeper fits inside both of the box's inside widths, and the socket end's section passes the
  floor hole.
- **Fit: more lift room, power box only** (`pb_box_trim`, `pb_spare`). The rails hang on wedge
  flanks with no designed clearance, and lifted over the gate (1.2 mm) the box had 0.3 mm left
  before its front and back walls met the slab. A print that comes out tight (rails fat, slots
  narrow, the first layer squeezed into the slot mouths, which print on the bed) hangs the box
  higher by 1.19 times the interference on each side, so 0.25 mm a side would have jammed it at the
  gate. The box's rails now stop 1 mm short of the 6 mm rail the slots were cut for, and its front
  and back walls' tops are 1 mm under the rails' roots: 1.3 mm to spare (asserted at least 1).
  The base and its slots are unchanged; the seat's flanks bear over 3.5 mm of height (was 4.5).
- **Fit, measured on the exported files** (cross-sections of each base with the power box in its
  seated pose, the slide sectioned every 0.25 mm): on both round-pole bases and the base with the
  hanger, both slots share the rails' centres and widths to 0.001 mm; seated, both rails bear on
  both flanks (0.05 mm lower they overlap, 0.05 mm higher they are clear); the gate needs a
  1.20 mm lift; the walls meet the slab at 2.50 mm and the rails' tops the slots' roofs at
  2.70 mm; lifted 1.25 mm the box slides all the way out, unlifted the gate stops it; 0.5 mm of
  play in front and behind; the power pass-through is at least 10 mm inside the box's walls.
- **Checks:** the power box gates ran only on the base with the hanger; they now also run on both
  round-pole bases (`pb_pole`, `pb_probe_base()`), and a new pair checks the spare from the
  model's echo: lifted 2.45 mm the box is clear of the slab, at 2.55 mm it meets it.
- **Print note:** the mast slot and both power box slots open onto the bed at the front edge. A
  brim follows the outline into them and fills them; keep it out (README, flat-floor base).
- **Prints:** changed from the 2026-12-21 (later) files: both round-pole bases and the base with
  the hanger (the right slot moved), the power box and the cord keeper. Every other print has the
  same canonical mesh digest and keeps its published bytes.
- **Dead loads:** the round-pole box is 4.34 kg at 117 mm ahead of the back wall (4.42 kg at
  114 mm with the hanger); with its jaw it tips the pole with 9.3 N m of the 10.4 the rated box
  gives (10.2 of 11.1 on the 10.925 in pole).

Checked: the full `probe_base_station.py` passed with the 4 in box before the fit change
(336 checks, none failed). After it: every print but the power box compiles to the same CSG as
before; the 26 power box and cord keeper probes pass on all three bases; the power box export
passes the mesh gate and the island check; the probes that hold it (mast, saddle, ports, lid at
90°, 128°, 164° and 188°, contents) pass, as do both dead-load gates. No physical print or fit
test was performed.

## 2026-12-21 (mast): lower tube 3 in longer

Owner: "within the base_station_mast_print.stl file, there are three mast sections, the one that
connects to the basestation box needs to be 3 inches longer"; "All i want is the section of the mast
that connects to the basestation box using the groove on the bottom of the box to be 3 inches
longer".

- **Lower tube** (`base_station_mast.scad`, `mast_lower_len_mm`): 457.2 mm (was 381), grown at
  its front end. Its rail, latch, lid stop and lumen pad are placed in box coordinates, so they
  stay where they were under the box; the extension, elbow, riser and hat move 76.2 mm further
  out (the elbow from about 630 to about 706 mm beyond the hinge edge). The extension and the
  riser keep `mast_segment_len_mm`, 381 mm. The print layout gate expects upright tubes of 381,
  381 and 457.2 mm; the printer-Z assert takes the taller.
- **Mount rating** (`mount_interface.scad`): the printed mast is 16.4 N at 695 mm (was 15.6 N at
  650), past the 660 mm the mount was sized for, so the dead-load gate failed. `mi_mast_v` is now
  700 mm (16.5 N unchanged), and every calculation that uses it reran with its assert: arms
  11.5 MPa of 40 (was 11.3); latch (a) 162 / (b) 166 N of 576 (155 / 160); dead load alone
  119 N (112); the outward pull at the 113.75 mm lid top, echoed and not asserted, 228 N, a
  margin of 2.53 (2.6). Round pole: keys 4.9 and 4.7 times the design load on the 7.60 and
  10.925 in poles (just under 5 and 4.7), rails and collar 10.9 and 10.4, the jaw's slab 12.6
  (12.9). The dock at the 35 m/s gust: yaw 48.2 N m (41.4), margin 2.63 (3.06; asserted at least
  2), reaching 1 at about 57 m/s (61); side and roll 6.32, fore-aft 6.38, pull-off 4.84.
- **Prints:** only `base_station_mast_print.stl` changed: 233.0 × 187.8 × 457.2 mm (was 381.1),
  1318 cm³ (1249). Compiled to CSG, the other 19 prints (both round-pole bases, the base with the
  hanger, the coupon, both lids and pins, the plate, power box, keeper, gauge, both saddles, the
  square clamp's two prints, both rear jaws and the key) are identical to the previous commit.

Checked: the mast's gates from `probe_base_station.py`, run on their own: the mesh gate (6
solids, 457.2 mm tall, inside the 490 mm build height); the layout gate (upright tubes 381.0,
381.1 and 457.2 mm on 900, 282 and 856 mm² of bed); no mid-air starts on the three parts printed
without supports; the dead load (16.4 N at 695 mm of 16.5 N at 700 mm); and 156 CSG probes: the
dock, the three joints, the hat, the saddle, port and power box clearances, the dock and the mast
clear of the lid at every 4° from 0° to 188°, and the negative controls. The full
`probe_base_station.py` run was not repeated, because no other print's geometry changed. No
physical print or load test was performed.

## 2026-12-21 (mast, later): room in the mast rating for the antenna, cable and bolts

The rating set above, 16.5 N at 700 mm, sat 0.1 N above the printed parts (16.4 N at 695 mm),
while the docs tell the owner to check the complete mast, with its antenna, cable and bolts,
against it; the 16.5 N at 660 mm before it left 0.9 N above the printed 15.6 N.
`mount_interface.scad` now rates the mast at 17.5 N at 715 mm: the printed parts plus 1.1 N
counted at the riser, 964 mm out (712 mm, rounded up). Every assert still holds: arms 11.8 MPa of
40 (11.5 at 700 mm); latch (a) 170 / (b) 175 N of 576 (162 / 166); dead load alone 127 N (119);
the outward pull at the 113.75 mm lid top, echoed and not asserted, 236 N, a margin of 2.44
(2.53). Round pole: keys 4.8 and 4.6 times on the 7.60 and 10.925 in poles (4.9 and 4.7), rails
and collar 10.7 and 10.2, rear jaw wall 16.4 and 15.7, the jaw's slab 12.2 (12.6), the block where
the jaw leaves the wall 498. Dock at 35 m/s: yaw margin 2.63 (wind alone, unchanged), side and
roll 6.04, fore-aft 6.09 (8.7 N m of dead pitch).

Checked: all 20 prints compile, with no failed assert, to the same CSG as the previous commit, so
no print changed; the mast dead-load gate passes (16.4 N at 695 mm of 17.5 N at 715 mm). No
physical print or load test was performed.
