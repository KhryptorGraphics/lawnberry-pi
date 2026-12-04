# PROGRESS_MOUNT.md - post clamp (post_mount.scad)

> Historical record: the lever, gate and push-bar design below was replaced by the
> fixed-fit split collar. See [POST_MOUNT.md](POST_MOUNT.md) for the current print and fit contract.

Owner of these files only: post_mount.scad, probe_post_mount.py, POST_MOUNT.md, PROGRESS_MOUNT.md,
post_mount_*.stl, prev_post_mount_*.png. **Nothing printed. Geometric checks only.**

Last full run: `python3 probe_post_mount.py` -> ALL CHECKS PASS, exit 0
(2026-11-25, PIP lock lever with 1.3 mm radial pin and 0.7 mm cam clearances).

## Current print contract and proof

- `post_mount_frame_print.stl`: 266.457 x 304.222 x 30 mm, 2 bodies (frame + captive PIP lever),
  minimum mesh gap 0.761 mm, zero mid-air starts.
- `post_mount_mechanisms_print.stl`: 244.936 x 129.447 x 30 mm, 2 loose bodies (gate + bar),
  minimum gap 1.5 mm, zero mid-air starts.
- Post bracket 86–145 mm, target 95.25 mm. All three ghost posts pass; bar travel 85.5..145.5 mm
  in 1 mm steps, closest gap 0.71 mm at 85.5 mm; both end stops are captive.
- Gate swing 0..96 degrees, hinge gap 1.19 mm, hook releases with 0.6 mm ease. Captive lever
  swings clear 0..75 degrees; all lock and negative-control probes pass.
- Frame/saddle difference 0.002 mm3; keep-outs 1/4/5 clear; box-to-frame gap 12.1 mm.
- Zero-preload friction requirement: mu 0.20 at 86 mm, 0.19 at target, 0.15 at 145 mm for the
  solid clamp. **No physical print or load test.**


## Status (one line per feature)

| # | Item | State | Proof (probe_post_mount.py) | Open issues |
|---|---|---|---|---|
| 1 | Frame + captive PIP lock lever | done | 2 bodies; 266.457 x 304.222 x 30 mm; gap 0.683 mm; islands 0 | physical release untested |
| 2 | Gate (hinge + hook) | done | swing 0..96 deg; hinge gap 1.19 mm; hook ease 0.6 mm, caught under tension | hand feel untested |
| 3 | Push bar | done | 61 travel poses; closest gap 0.71 mm at 85.5 mm; both end stops caught | physical travel untested |
| 4 | Lock lever + teeth | done | PIP pin gap 1.3 mm, cam gap 0.7 mm; 5 clear + 5 negative CSG probes; swing gap 0.59 mm | physical print untested |
| 5 | Saddle | done | frame == saddle() (0.002 mm3); keep-outs 1/4/5 clear; box gap 12.1 mm | physical mount untested |
| 6 | Grip ridges | done | ridge tips on post planes for 86/95.25/145 mm poses | traction depends on post surface |
| E | Engineering asserts | done | jam requirement mu 0.20 at the 86 mm low end | smooth surfaces need testing |
| P | probe_post_mount.py | done | full geometry, 11 negative controls, and render checks pass | physical validation remains |
| D | POST_MOUNT.md | done | split-print and PIP lock-lever instructions updated | no physical print |


## Decisions (so a restart does not redo the thinking)

Frames: seat corner = origin, post in [0,s]^2, x right, y back, z up (bed = saddle bottom).
u = (x+y)/sqrt2 along the diagonal, v = (y-x)/sqrt2. Housing frame H: lock-centre origin,
+Xh = lever side (-v), +Yh = tail (+u), global = translate(pm_lock_xy) rotate(-45) H.

- Frame: 155.8 mm inner opening (18% reduction), 30 mm high; seat bars 20 mm, ties 12 mm; target
  95.25 mm post inside an adjustable 86–145 mm bracket.
- Push bar: 19.6 mm wide, 20 mm high, 50-degree chamfers; rigid 90-degree V foot, 7.5 x 6 mm
  wings; 4 mm rack pitch.
- Lock/friction switch: 18.6 mm lever with four V-fins, printed in place with the frame in its open
  pose. Radial pin clearance 1.3 mm, cam allowance 0.7 mm, 0.25 mm flank relief, 0.2 mm preload.
  The mechanisms tray contains only the loose gate and push bar.
- Jaw: one z-extruded 22 x 2.8 x 30 mm tongue with a crowned pad; it is part of the frame.
- Roof: 50-degree corbels + 10 mm bridge over the tunnel portal and end portal; near-side half
  roof clears the lever swing. Block height 30 mm.
- Gate: boss r = 16 mm in a C-socket (ring 8 mm) at (-20, 165.8), V-ridge 2 mm, swing 96 degrees;
  hook has 1.2 mm barb and 1.2 mm clearance.
- Saddle: include `mount_interface.scad`; center x = 47.625 mm on the target post.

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
7. 2026-11-25 coarse-fit completion: 7.5 mm V wings, centered tail stop, widened rack flank
   relief, and pin-play take-up; regenerated both STLs and passed the full geometric probe. No
   physical print or load test.
