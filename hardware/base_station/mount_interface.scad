// Tool-less post-mount interface: the numbers BOTH halves are built from.
// Included by base_station_enclosure.scad (box half: hanger + lug) and by mount_saddle.scad (mount
// half: saddle). Change a number here and both halves move together. See MOUNT_INTERFACE.md.
//
// Coordinates: x across the back wall (0 = box centre); v = distance behind the box back wall's
// outer face (v = box y - Do); z up from the box floor's underside (box z). mm.
// `coupon` must be defined by the including file (true = the short test hanger).

// ---- box half: hanger on the back wall (pure z-extrusions from the bed) -----------------------
// 2026-11-27, owner: the box-to-clamp connection "must be significantly strengthened on both
// sides". Both halves grew together: plate 3 -> 5, webs 3 -> 4, pockets 6 -> 8 deep (tongues
// 5.1 -> 7.1 thick), hanger 80 -> 100 wide (coupon 44 -> 50: room for 8 mm tongues beside its webs).
hg_w = coupon ? 50 : 100;    // hanger plate width
hg_off = 12;                 // pocket depth: back wall outer face -> plate front face
hg_t = 6;                    // plate thickness
hg_h = 26.5;                 // roof ramps over the deeper pockets, below the lid clearance limit
hg_web = 5;                  // three webs (both ends and centre) -> two pockets open at bottom
lug_w = 12;                  // latch lug on the plate's rear face, bottom centre
lug_p = 2.5;                 // lug protrusion
lug_h = 6;                   // lug flat top (z)
lug_lead = 50;               // lead-in under the lug, degrees from horizontal (self-supporting)

// ---- mount half: saddle -----------------------------------------------------------------------
sd_c = 0.45;                 // tongue clearance per face (x and v)
sd_tf = 16;                  // saddle floor and shelf-arm thickness (floor top stays at z = 0)
sd_front = -4;               // floor front edge (v): under the box back wall
sd_arms = coupon ? [] : [[-36, -6], [26, 50]];   // shelf arms under the box floor, x ranges:
                             // clear of the gland (x 10 +-13.5) and the RTK jack (x -45 +-7)
sd_arm_len = 85;             // arms reach this far in front of the back wall (past the box centre)
tg_h = 20;                   // keep the lead-ins below the longer pocket roof ramps
notch_w = 18;                // finger notch through the floor, under the lug: push the leaf here
lf_L = 90;                   // leaf span between its legs (x)
lf_t = 1.6;                  // leaf and leg thickness (4 lines): bends in the layer plane
lf_c = 0.5;                  // plate rear face -> leaf front face
lf_top = 22;                 // leaf top (z), level with the rear wall: tall bridge over the window
leg_len = 4.6;               // only the clearance needed to bow the leaf and its legs
win_w = lug_w + 1.5;         // window in the leaf for the lug
win_z0 = -0.6;               // window bottom
lz_c = 0.5;                  // lug top -> window top edge (the bridge) with the box seated
ck_c = 0.3;                  // plate rear face -> rigid cheeks (rear stops beside the leaf)
sd_rw = 6;                   // rear wall thickness: the post clamp grows from here
rw_top = 22;                 // rear wall and cheek top (z): under the lid skirt
sd_w = max(hg_w + 6, lf_L + 12);   // saddle width
sd_bridge_rise = 12;         // extra bridge height at the post end of each front jaw

// ---- derived ----------------------------------------------------------------------------------
lf_v0 = hg_off + hg_t + lf_c;                 // leaf front face (v)
v_rw0 = lf_v0 + lf_t + leg_len;               // rear wall front face (v)
v_back = v_rw0 + sd_rw;                       // saddle rear face (v)
lf_engage = hg_off + hg_t + lug_p - lf_v0;    // lug depth inside the window
lf_defl = lf_engage + 0.3;                    // leaf centre travel to pass / release the lug
tg_t = hg_off - 2 * sd_c;                     // tongue thickness (v)
tg_x0 = notch_w / 2 + 1;                      // tongue inner end (|x|)
tg_x1 = hg_w / 2 - hg_web - sd_c;             // tongue outer end (|x|)
// Keep-out contract (MOUNT_INTERFACE.md rules 1 and 4), read by the post clamp's probe.
ko_drop_v = hg_off + hg_t + lug_p + 1;       // above rw_top nothing of the mount forward of this v
ko_drain_x = lf_L / 2 + 1;                   // floor hole and notch stay open below, |x| < this,
ko_drain_v = v_rw0;                          // for v = 0 .. this

// ---- strength / strain (PETG; nothing here is a measurement) ----------------------------------
mi_E = 1900;                 // MPa
mi_G = 700;                  // MPa
mi_s_in = 40;                // MPa, tension / bending along the layers
mi_s_il = 12;                // MPa, tension across layers (assumed, <= 15)
mi_t_il = 8;                 // MPa, shear across layers (assumed)
// Leaf: fixed-ended beam pushed lf_defl at mid-span. Strain 12 t d / L^2, times the height lost to
// the window at mid-span, plus the stretch a rigidly anchored leaf would see (the legs relieve it).
lf_h = lf_top + sd_tf;
lf_h_mid = lf_h - (lug_h + lz_c - win_z0);
lf_strain = 12 * lf_t * lf_defl / pow(lf_L, 2) * lf_h / lf_h_mid
    + pow(PI * lf_defl / (2 * lf_L), 2);
lf_I = lf_h_mid * pow(lf_t, 3) / 12;
lf_push_max = 192 * mi_E * lf_I * lf_defl / pow(lf_L, 3);   // fixed ends; pinned ends: a quarter
// Uplift: lug top under the window's top edge. Weakest of: the lintel as a beam over the window,
// the leaf ends in shear across layers, the lug's root in shear across layers.
lintel_h = lf_top - (lug_h + lz_c);
up_lintel = mi_s_in * lf_t * pow(lintel_h, 2) / 6 * 4 / win_w;
up_leaf_ends = 2 * lf_t * lf_h * mi_t_il;
up_lug = lug_w * lug_h * mi_t_il;
uplift_cap = min(up_lintel, up_leaf_ends, up_lug);
// Dead loads. The GNSS mast (base_station_mast.scad) hangs off the box front: 1.59 kg by its CAD
// volume at 1.27 g/cm3, centroid 543 mm ahead of the back wall, both rounded up here.
// probe_base_station.py checks the installed mast and the loaded box against these numbers.
// 2026-12-15: the box is 2.5 x deeper and 4 in longer front to back, with the power box under it.
// Its printed parts as solid PETG plus the assumed hardware (BOX_HARDWARE in the probe: boards,
// radios, five antennas with their pigtails, the bricks and the hanging cord) come to 4.43 kg,
// centred 119 mm ahead of the back wall; 5 kg at 130 mm leaves room for heavier hardware. The
// mast keeps its place on the box front, now 652 mm out. 2026-12-21: the mast's lower tube is
// 3 in longer (owner), so its printed parts are 16.4 N at 695 mm. The rating keeps about 1 N of
// room above them, as the earlier 16.5 N did, for the antenna, cable and bolts, counted at the
// riser 964 mm out: 17.5 N at 712 mm, rounded up to 715.
mi_W = 5 * 9.81;             // 5 kg box ...
mi_box_v = 130;              // ... centred this far ahead of the back wall, at most
mi_mast_N = 17.5;            // the mast's printed parts, antenna, cable and bolts
mi_mast_v = 715;
// The dead load tips the box forward about the arm tips; the lug under the leaf holds its back
// down. Two accidental 100 N loads on top of it:
//  (a) straight DOWN at the box centre: the arms carry everything;
//  (b) straight OUT (away from the post) at z = 50, the 2026-11 lid top: the latch takes the
//      moment, the tongues take the 100 N at their tips. The deeper box's lid top is higher;
//      base_station_enclosure.scad echoes the latch load for a push there.
// Worst case for the arm roots: every vertical load and the latch pull bear on the arm tips.
arm_w = len(sd_arms) == 0 ? 0 : sd_arms[0][1] - sd_arms[0][0] + sd_arms[1][1] - sd_arms[1][0];
arm_Z = arm_w * pow(sd_tf, 2) / 6;
latch_lever = sd_arm_len + hg_off + hg_t + lug_p / 2;      // arm tips -> lug
tip_dead = mi_mast_N * (mi_mast_v - sd_arm_len) - mi_W * (sd_arm_len - mi_box_v);   // N mm
latch_a = max(0, tip_dead - 100 * (sd_arm_len - mi_box_v)) / latch_lever;
latch_b = max(0, tip_dead + 100 * 50) / latch_lever;
arm_stress = arm_w == 0 ? 0 : max(mi_W + mi_mast_N + 100 + latch_a, mi_W + mi_mast_N + latch_b)
    * (sd_arm_len + sd_front) / arm_Z;
tg_Z = 2 * (tg_x1 - tg_x0) * pow(tg_t, 2) / 6;
tg_stress = 100 * (tg_h - 1) / tg_Z;          // across layers
// Without arms (the coupon test piece) the tongues alone carry the moment, across layers:
tg_moment_cap = mi_s_il * tg_Z;               // N mm

assert(lf_strain <= 0.015, "saddle leaf strain over 1.5 % (bends in the layer plane)");
assert(lf_push_max <= 15, "saddle leaf release exceeds the 15 N fingertip budget");
assert(uplift_cap >= 100, "saddle uplift capacity under 100 N");
assert(lf_engage >= 1.5 && lf_engage <= lf_t + 1.0, "lug must poke right through the leaf");
assert(leg_len >= lf_defl + 2, "no room behind the leaf to bow");
assert(tg_x1 - tg_x0 >= 8 && tg_t >= 3.5, "tongue too small");
assert(arm_w == 0 || (arm_stress <= mi_s_in / 2 && max(latch_a, latch_b) <= uplift_cap / 3
       && tg_stress <= mi_s_il / 3),
       "saddle margins with box + mast dead load: arms 2, latch 3, tongues 3");
assert(rw_top <= hg_h, "rear wall must stay below the hanger top (lid skirt keep-out above)");
echo(str("MOUNT hanger ", hg_w, " x ", hg_t, " x ", hg_h, " standing ", hg_off, " off the wall; lug ",
         lug_w, " x ", lug_p, " x ", lug_h, "; saddle ", sd_w, " wide, v ", sd_front, "..", v_back,
         ", floor ", sd_tf, "; leaf ", lf_L, " x ", lf_t, " travel ", lf_defl, " strain ",
         round(lf_strain * 10000) / 100, " %, push <= ", round(lf_push_max * 10) / 10,
         " N; uplift capacity ", round(uplift_cap), " N (lintel ", round(up_lintel), ", leaf ends ",
         round(up_leaf_ends), ", lug ", round(up_lug), ")"));
echo(str("MOUNT loads, ", mi_W / 9.81, " kg box at ", mi_box_v, " mm + mast ", mi_mast_N, " N at ",
         mi_mast_v, " mm: arms ", arm_w, " x ",
         sd_tf, " mm, ", round(arm_stress * 10) / 10, " MPa of ", mi_s_in,
         "; latch (a) ", round(latch_a), " / (b) ", round(latch_b), " N of ", round(uplift_cap),
         "; tongues ", round(tg_stress * 10) / 10, " MPa of ", mi_s_il,
         " across layers; tongues alone carry ", round(tg_moment_cap), " N mm"));
echo(str("MOUNTMAST N=", mi_mast_N, " v=", mi_mast_v));
echo(str("MOUNTBOX N=", mi_W, " v=", mi_box_v));

// ---- the saddle (mount half), in box coordinates ------------------------------------------------
module sd_box(x0, x1, v0, v1, z0, z1) translate([x0, v0, z0]) cube([x1 - x0, v1 - v0, z1 - z0]);
// back_y: the box back wall's outer face (y). leaf = false leaves the spring leaf out (insertion
// probe: everything else must clear the lug).
module saddle(back_y = 0, leaf = true) translate([0, back_y, 0]) {
    W = sd_w / 2;
    hx = lf_L / 2 + 0.7;     // floor hole half-width: the leaf and its legs stand in it, free
    difference() {
        union() {
            sd_box(-W, W, sd_front, v_back, -sd_tf, 0);                       // floor
            for (a = sd_arms) sd_box(a[0], a[1], -sd_arm_len, sd_front + 0.01, -sd_tf, 0);
            sd_box(-W, W, v_rw0, v_back, -sd_tf, rw_top);                     // rear wall
            for (s = [-1, 1]) {
                // cheeks: rigid rear stops beside the leaf, and the floor-to-rear-wall ties
                sd_box(min(s * hx, s * W), max(s * hx, s * W), hg_off + hg_t + ck_c, v_rw0 + 0.01,
                       -sd_tf, rw_top);
                // tongues, 1 mm lead-in chamfer round the top
                hull() {
                    sd_box(min(s * tg_x0, s * tg_x1), max(s * tg_x0, s * tg_x1), sd_c,
                           hg_off - sd_c, -0.01, tg_h - 1);
                    sd_box(min(s * (tg_x0 + 1), s * (tg_x1 - 1)), max(s * (tg_x0 + 1), s * (tg_x1 - 1)),
                           sd_c + 1, hg_off - sd_c - 1, tg_h - 1, tg_h);
                }
            }
        }
        // floor hole behind the hanger plate: leaf room, drain
        sd_box(-hx, hx, lf_v0 - 0.6, v_rw0, -sd_tf - 1, 0.01);
        // finger notch under the lug, open to the hole: push the leaf's bottom strip back here;
        // it also drains the inner ends of both pockets
        sd_box(-notch_w / 2, notch_w / 2, sd_c + 0.15, lf_v0, -sd_tf - 1, 0.01);
        // drain at the outer end of each pocket: from the gap behind the tongue into the floor hole
        for (s = [-1, 1])
            sd_box(min(s * (tg_x1 - 4), s * (tg_x1 + 0.2)), max(s * (tg_x1 - 4), s * (tg_x1 + 0.2)),
                   hg_off - sd_c + 0.05, lf_v0 - 0.59, -sd_tf - 1, 0.01);
    }
    if (leaf) difference() {
        union() {
            sd_box(-lf_L / 2, lf_L / 2, lf_v0, lf_v0 + lf_t, -sd_tf, lf_top);
            for (s = [-1, 1])                                                  // legs
                sd_box(min(s * (lf_L / 2 - lf_t), s * lf_L / 2), max(s * (lf_L / 2 - lf_t), s * lf_L / 2),
                       lf_v0, v_rw0 + 0.5, -sd_tf, lf_top);
        }
        // window: its top edge is a bridge, just above the lug's flat top with the box seated
        sd_box(-win_w / 2, win_w / 2, lf_v0 - 1, lf_v0 + lf_t + 1, win_z0, lug_h + lz_c);
        // lead-in on the leaf's top front edge for the lug
        translate([0, lf_v0, lf_top]) rotate([45, 0, 0]) cube([win_w + 6, 1.2, 1.2], center = true);
    }
}
