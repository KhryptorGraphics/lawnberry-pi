# Base-station enclosure revision 2026-11-24: progress

2026-11-24 changes: hinge cone-face clearance 0.4 -> 0.6 mm; knuckle axial gap 0.5 -> 0.6 mm;
skirt gap 1.0 -> 1.35 mm, preserving the outer front/side faces and fixed antenna-post locations.
Clip rails 5 -> 6 mm; peg 7 -> 9 mm; peg keel 1.2 -> 2.0 mm; finger tab 4 -> 5 mm. Calculated
retention 238 -> 288 N, closing strain 0.57 %; no change to board, port or mounting interfaces.
Nothing in this revision has been printed.

2026-11-24 verification: `python3 probe_base_station.py` completed with ALL CHECKS PASS. Both
enclosure and coupon: two solids, measured PIP gap 0.60 mm, zero droop, zero mid-air starts;
full sweeps at the actual 1.046 mm hinge play pass, including flexed clips and the 190 deg stop.

Facts: this folder is untracked (no git history); the as-printed model is in
`../base_station_as_printed_2026-11-13/` and is never edited. Nothing here has been printed.

| Step | State | Proof (probe) | Open issues |
|---|---|---|---|
| 0. Reproduce the catch | done | `probe_swing.py --scad ../base_station_as_printed_2026-11-13/... --coupon`: FAIL 0.73 mm nominal, 0.87 forward with the original probe; 1.05 / 1.61 with the corrected metric | - |
| 1. Lid relief + c_s + probe metrics | done | `probe_swing.py`: box gap 0.98 nominal / 0.45 back / 0.30 forward / 0.87 down, no penetration; coupon 0.97 / 0.45 / 0.29 / 0.80. Wide run 18..184 deg: clean. Negative self-test `--coupon -D relief=false`: FAIL 0.68 nominal, 1.22 forward. As-printed model: FAIL 0.64 (box), 1.05 (coupon) | - |
| 2. Window-strap clips | done | SCAD asserts (strain 0.54 %, retention 238 N, peel 0.29 mm = 13 %), `probe_latch` solid, `probe_swing -D clip_flex=2.5 --include-clips` clean, islands 0 | peg keel = 1.2 x 2.7 mm strip anchored at one end; finger room 5.3 mm: both to check on the coupon |
| 3. Hanger + saddle + MOUNT_INTERFACE.md | done | stub + saddles: check_mesh OK, islands 0; insertion 0.00 mm; seated clear; +-x, +-y, +z 0.6 mm held; +z free without the leaf | release is from below, pocket 6 mm, shelf arms: see MOUNT_INTERFACE.md "Decided differently" |
| 4. Coupon, saddle test piece, probes, STLs, PNGs, README | done | `python3 probe_base_station.py`: ALL CHECKS PASS (68 OK lines, exit 0), STLs and PNGs regenerated; negative self-tests: swing FAILs with `-D relief=false`, insertion FAILs (0.60 mm) with lug and leaf both present | nothing printed; see README "What to check on the coupon" |

## Design decisions so far (reasons in README / MOUNT_INTERFACE when written)

- Step 1: skirt cavity = hull chain of the base outline (+c_s) rotated about the hinge axis; back
  skirt outer face moves out so the wall stays >= 2.5 mm; c_s 0.6 -> 1.0; tw_gap 1.4 -> 1.0 so the
  antenna posts (and every tower number) stay where they were printed.
- Step 2: window strap hung from a lid-plate eave outside the skirt; peg on a pad on the base wall.
  Finger grip must NOT lean outward: the open lid sweeps the strap past the antennas (1.3 mm).
- Step 3: bow leaf pushed from BELOW through a floor notch, not by a tall tab: a tall tab twists a
  thin leaf (computed) instead of translating it. Shelf arms under the box floor carry the moment.
