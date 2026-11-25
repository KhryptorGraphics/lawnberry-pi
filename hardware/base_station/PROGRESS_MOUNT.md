# PROGRESS_MOUNT.md - post clamp (post_mount.scad)

Owner of these files only: post_mount.scad, probe_post_mount.py, POST_MOUNT.md, PROGRESS_MOUNT.md,
post_mount_*.stl, prev_post_mount_*.png. **Nothing printed. Geometric checks only.**

Last full run: `python3 probe_post_mount.py` -> ALL CHECKS PASS, exit 0
(2026-11-24, coarse-print release revision).

## 2026-11-24: 1.0 mm nozzle / 0.5 mm layer revision

- Clamp: 4 solids, 300.112 x 339.426 x 30 mm; coupon: 5 solids, 208.6 x 92 x 30 mm.
- Zero mid-air starts and zero droop on both exports; 86/89/140/178/181 mm post fits pass.
- Full push-bar travel passes: closest 0.43 mm at 181.5 mm post.
- Gate swings 0..96 deg: 1.19 mm hinge clearance. Catch engages and releases with 1.2 mm ease;
  pulled tight it cannot leave the hook.
- Lever swing clear 0.59 mm. Coarse 4 mm rack passes all engagement and collision controls.
- Frame remains exactly the box saddle (0.002 mm3 common/differing volume).
- Not physically printed or load tested. Print the mechanism coupon first.

## Status (one line per brief item)

| # | Item | State | Proof (probe_post_mount.py unless stated) | Open issues |
|---|---|---|---|---|
| 1 | Frame (closed hoop) | done | check_mesh post_mount_print.stl: 4 solids, 288 x 340 x 30, pip_gap 0.399, droop 0; islands 0; ghost posts 86/89/140/178/181 | seat bars 3.8 MPa at 100 N on a 3.5 in post: gives first (5 MPa at 130 N) |
| 2 | Gate (hinge + hook) | done | vertical-axis hinge passes pip_gate (no fallback needed); gate swing 0..96 deg, hinge 0.39 mm clear; hook barb caught unless eased 0.8 mm; pulled tight it cannot leave | detent is light (about 1.5 N) and its spring is the 190 mm right arm: the coupon's is stiffer |
| 3 | Push bar (captive, PIP) | done | travel 85.5..181.5 in 1 mm steps, closest 0.40 mm; both end stops caught (NEG) | tail 170 mm (6.7 in) behind the hoop corner at 7 in; owner was told 5 in |
| 4 | Lock (lever + teeth) | done | 5 clear + 5 colliding CSG lock probes; lever swing 0.39 mm clear; closed lever clear | fins and the one-tongue jaw are new geometry: coupon first. Corner-pass margin to the rigid far wall is 0.1 mm (same as the library) |
| 5 | Saddle | done (integrated) | frame == saddle() in front of the front bar (0.002 mm3); keep-outs 1/4/5: 0 points; box (real base + lid export) 12.1 mm from the clamp | mount_interface.scad md5 959c77be3823, mtime 17:01 on 2026-11-23, unchanged at the final run |
| 6 | Grip ridges | done | in the print gate; ridge tips on the post planes for every ghost post | printable ridges bite less than a true barb (POST_MOUNT.md) |
| E | Engineering asserts | done | asserts + PM echoes in post_mount.scad; jam measured from the STL's centre of mass | zero-preload jam needs mu 0.23 on a 3.5 in post with a solid print |
| P | probe_post_mount.py | done | 11 negative controls (NEG lines), all caught | about 3 min per run |
| D | POST_MOUNT.md | done | - | - |

## Decisions (so a restart does not redo the thinking)

Frames: seat corner = origin, post in [0,s]^2, x right, y back, z up (bed = saddle bottom).
u = (x+y)/sqrt2 along the diagonal, v = (y-x)/sqrt2. Housing frame H: origin at the lock centre
(u_L = 294, v = -1.6), +Xh = lever side (-v), +Yh = +u (tail), global = rotate(-45) H.

- Frame: opening 190 x 190, 30 tall. Seat bars 20 thick; tie bars 12 thick.
- Push bar: 19.75 wide x 18 tall, 50 deg chamfers 3 mm top and bottom (V-way on lips and roof
  corbels). Foot 30 tall, RIGID 90 deg V, wings 28 x 6; the tall foot ends 3 mm behind the vertex.
  No sprung pads: the box's weight (33..91 N on the foot) would bottom them.
- Lock: pip_rod_joints lever + cheeks + D-pins + window unmodified, native print pose (pivot
  horizontal, parallel to the bar). Lever width 18.6, 9 V-fins on the lobe, V-rack pitch 2.0,
  flank 30 deg, depth 1.0. Lobe flat is 5.3 mm long (heights 9.1..14.3 on the bar's side).
- Jaw: library pip_jaw_cuts NOT used (its V roof starts in mid-air: islands() finds 1 start at
  z 32.74 in ../mounts/pushrod_rack_coupon.stl). One z-extruded tongue 22 x 2.8 x 30, crowned pad.
- Roof: 50 deg corbels + 10 mm bridge over the tunnel portal and the end portal; near-side half
  roof over the lock, cut back for the lobe's swing. Block height 30.
- Gate: boss r 13 in a C-socket (ring 8) at (-12, 200), 50 deg V-ridge, swing 96 deg, neck 6.
  Hook finger on the stub at x 130..138, y 202..210.5; barb 0.8.
- Saddle: include <mount_interface.scad>; centre x = 66.75; bed = saddle floor bottom.

## Log (in order)

1. Orientation, advisor consulted, plan fixed.
2. post_mount.scad written; coupon then print job pass check_mesh + pip_gate + islands.
   Fixes: lever width 18 -> 18.6 (outer fins stood 0.09 proud: gap 0.31); roof added before the
   window cut; lobe swing room cut into the half roof.
3. probe_post_mount.py written. First run found a real fault: the tall foot's outer corner ran
   under the tunnel roof above 178.6 mm posts -> tall foot clipped 3 mm behind the vertex.
   saddle probe judged by volume (coincident faces leave zero-thickness skins).
4. Jam formula corrected for the clamp's own weight (it sits behind a small post): 0.10 -> 0.23.
5. Hinge ring 6 -> 8 and axis moved to (-12, 200) (lip stress 4.8 -> 2.9 MPa); barb 1.0 -> 0.8.
6. Final run: ALL CHECKS PASS.
