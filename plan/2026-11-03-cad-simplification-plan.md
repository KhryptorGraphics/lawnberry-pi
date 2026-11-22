# 77603 printed-hardware simplification plan (2026-11-03)

Worktree: `/home/kp/thordrive/lawnberry-pi-hardware-20261030` (branch `feat/2026-10-30-throttle-dual-controller-hardware`, `bbb2ed3`).
Sources: `hardware/mounts/` (OpenSCAD 2021.01). Current state: 52 catalogued 77603 pieces (28 are horn-variant pieces), plus the legacy steering pushrods.

## Owner goal (verbatim, 2026-11-03)
"complete the simplification of the parts from last iteration, keeping improved print in place friction locks on mate points, and rods for steering and throtle. review geometry of all hardware thats going to be installed in the computer box. redesign and be simple yet effective and easy to understand and install the electronics and computers based on inventory research. redesign with improved quality, ease of assymbly, improved strength at possible fail points"

Earlier owner direction:
- "too complicated. make it simpler, yet still conforming to direction and standards laid out in documentation".
- "keep the print in place friction locks ... redesign them though to be better".
- "the parts will be printed in petg".
- Scope (11-01): the steering and throttle pushrods, everything inside the Pi/Alta box, and possibly the right servo arm. Antennas go on the LID edge. Prefer one-piece or PIP joints over pin + keeper pairs. No purchased fasteners in the linkage.

## Doc rules that must survive
Sources: `docs/2026-10-30-throttle-servo-printable-variants-addendum.md`, `-3d-revision.md`, `-right-steering-offset.md`, `-user-confirmed-owned-hardware.md`, `-integrated-hardware-and-control-decisions.md`.
- **Throttle rod length:** continuous; no holes, notches, detents or fixed-index increments; fine, repeatable micro-adjustment; printed lock only.
- **Rod retention:** a positive secondary anti-separation catch.
- **Structural joints:** no glue-only joints, and no single-point brittle snap. Retention must be redundant (two or more independent fingers) or a PIP captive joint.
- **Horn variants:** keep all five (A–E). Select no winner; the owner chooses.
- **Throttle U fitting:** opening 12.70 × 31.75 mm; lean, yaw and pitch stay parameters; clearance capture; manual override and return-to-idle preserved.
- **Envelope:** 400 × 400 × 490 mm usable.
- **Claims:** never claim physical validation. Unknowns stay `TO MEASURE`.
- **Steering rods** keep a positive tooth/rack lock (about 540 N stall). Continuous length is a throttle-only rule.

## Leave alone
- The 101.6 mm steering-station raise.
- `enclosure_body`, the box keep-outs, the four reused M4 box bolts, and the lid antenna positions.
- **Do not delete files.** Stale exports, `.cad-build-*` and the main checkout's Oct-12 set are open items for the owner.

## "Better" PIP friction lock: measurable criteria
Today's grip comes from 0.3 mm of rigid interference plus a 0.3 mm bump, which ±0.2 mm print tolerance and PETG creep can erase.
- Store the preload in **elastic deflection of a compliant member** (a flexure pad or jaw, or a compliant lobe), **≥1.0 mm** at closure.
- **PETG working strain** in that member ≤ about 2% (E ≈ 2.0 GPa, σy ≈ 50 MPa; state the assumptions in parameters).
- A wide flat bearing pad on the clamped member.
- A definite over-centre valley.
- Same `pip_gate` rules (0.4 mm gaps, every body on the bed, overhang distance), and no more bodies than today.
- **Strength at fail points:** fillet every lever root, pin root, tooth root and spigot shoulder. Size the pins and teeth for the stated holding target. Orient each print so its critical load is in-plane, not across layers.
- Regenerate the bench coupons for the new lock.

## Workstreams
- **W1 + W2 + W3** (one agent, in order):
  - W1: the lock primitive `pip_rod_joints.scad`.
  - W2: the steering rod `pushrod.scad`, keeping the tooth/rack.
  - W3: the throttle rod `throttle_77603/throttle_pushrod.scad` + `rod_checks.scad`. Fewer prints and bodies. Replace the detented thumbwheel with a continuous, non-detented fine stage, or argue in writing that the cam-locked slide plus a vernier meets "micro-fine". Keep the overtravel catch.
- **W4 + W5** (one agent): the horn variants `throttle_horn_variants.scad` + `printed_joints.scad`, and the U fitting `throttle_u_fitting.scad`. One shared redundant-retention primitive replaces every pin + keeper + cap set. **≤2 prints per variant**, and drop the U's separate cap.
- **W6** (one agent): the computer box `control_77603/*.scad`. Review the geometry of every installed item against the inventory (`docs/2026-10-30-user-confirmed-owned-hardware.md`, the control README board list, published board outlines). Redesign it to be simple, obvious to install and strong, with fewer designs and prints:
  - merge `chassis_base` + `chassis`, and `tower_rack` + `tower_clamp`, where sensible;
  - drop ratchet pawls and flexure tabs unless an unknown truly needs adjustment;
  - give each board a labelled, keyed slot.
  - Keep the Pi–Alta Ethernet patch, the antenna and SMA paths, and the keep-outs.

## Rules for every agent
- Edit only your own files.
- **Never run `build_printables.py` or `preflight_77603.py`** (they publish to the shared dir). Render to your own scratch dir with `openscad -o` and run probe `.scad` files with `-D check=...`.
- Do NOT edit `hardware_77603_catalog.py`. Report the catalog edits you need.
- Remove a probe only with the piece it tests. Never loosen a probe; add probes for new mechanisms.
- Use the 3dp-mcp-server (`analyze_printability`, `analyze_overhangs`) and claude-cad mesh checks on your exported STLs.
- If a tool errors, research and fix it, then continue.
- **No git commands.**
- Final report ≤400 words: files changed, piece and body counts before and after, probe results, open TO MEASURE items, and catalog edits needed.

## Integration (main session)
Apply the catalog edits, run the full build and preflight, run the mesh checks, and update the READMEs. Changes stay uncommitted until the owner asks.

## Follow-up: box removal (main session, 2026-11-03)

Merging the base (W6) put the carriers and boards over the box-bolt heads, so the box no longer
came off without unhooking five carriers. Neither owner option (un-merge the base, or re-lay the
-Y panel) was taken. The four reused M4 bolts were flipped instead: head + washer under the arm
layer, the nut in a crush-rib hex collar on the chassis plate (the lid nuts' pocket). The bolts,
nuts and grip are unchanged and there are no new prints. Probes: `box_nuts_seat`,
`box_nuts_gripped`, `box_nuts_ribs_only`, `chassis_clear_bolts` and `box_bolts_clear_contents`
(nothing unhooked) replace `bolt_heads_seat`, `chassis_clear_bolt_heads` and `bolt_access_clear`.
To revert, restore the bolt-head version of `control_77603/` (chassis, parameters, assemblies and
control_checks) and the catalog's probe list.
