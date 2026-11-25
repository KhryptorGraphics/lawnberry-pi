// Tool-less post-mount interface: the numbers BOTH halves are built from.
// Included by base_station_enclosure.scad (box half: hanger + lug) and by mount_saddle.scad (mount
// half: saddle). Change a number here and both halves move together. See MOUNT_INTERFACE.md.
//
// Coordinates: x across the back wall (0 = box centre); v = distance behind the box back wall's
// outer face (v = box y - Do); z up from the box floor's underside (box z). mm.
// `coupon` must be defined by the including file (true = the short test hanger).

// ---- box half: hanger on the back wall (pure z-extrusions from the bed) -----------------------
hg_w = coupon ? 44 : 80;     // hanger plate width
hg_off = 6;                  // pocket depth: back wall outer face -> plate front face (5 put the
                             // tongues over their across-layer limit under a 100 N outward pull)
hg_t = 3;                    // plate thickness
hg_h = 24;                   // plate height, z = 0..hg_h
hg_web = 3;                  // three webs (both ends and centre) -> two pockets open top and bottom
lug_w = 12;                  // latch lug on the plate's rear face, bottom centre
lug_p = 2.5;                 // lug protrusion
lug_h = 6;                   // lug flat top (z)
lug_lead = 50;               // lead-in under the lug, degrees from horizontal (self-supporting)

// ---- mount half: saddle -----------------------------------------------------------------------
sd_c = 0.45;                 // tongue clearance per face (x and v)
sd_tf = 6;                   // saddle floor and shelf-arm thickness (floor top at z = 0)
sd_front = -4;               // floor front edge (v): under the box back wall
sd_arms = coupon ? [] : [[-34, -6], [26, 41]];   // shelf arms under the box floor, x ranges:
                             // clear of the gland (x 10 +-13.5) and the RTK jack (x -45 +-7)
sd_arm_len = 62;             // arms reach this far in front of the back wall (past the box centre)
tg_h = hg_h - 4;             // tongue height
notch_w = 18;                // finger notch through the floor, under the lug: push the leaf here
lf_L = 70;                   // leaf span between its legs (x)
lf_t = 1.2;                  // leaf and leg thickness (3 lines): bends in the layer plane
lf_c = 0.5;                  // plate rear face -> leaf front face
lf_top = 16;                 // leaf top (z); its bottom is the bed, z = -sd_tf
leg_len = 7;                 // legs: leaf ends -> rear wall; they give in x so the leaf does not
                             // have to stretch when it bows
win_w = lug_w + 1.5;         // window in the leaf for the lug
win_z0 = -0.6;               // window bottom
lz_c = 0.5;                  // lug top -> window top edge (the bridge) with the box seated
ck_c = 0.3;                  // plate rear face -> rigid cheeks (rear stops beside the leaf)
sd_rw = 4;                   // rear wall thickness: the post clamp bolts on / grows from here
rw_top = 22;                 // rear wall and cheek top (z): under the lid skirt
sd_w = max(hg_w + 6, lf_L + 2 * 6);   // saddle width

// ---- derived ----------------------------------------------------------------------------------
lf_v0 = hg_off + hg_t + lf_c;                 // leaf front face (v)
v_rw0 = lf_v0 + lf_t + leg_len;               // rear wall front face (v)
v_back = v_rw0 + sd_rw;                       // saddle rear face (v)
lf_engage = hg_off + hg_t + lug_p - lf_v0;    // lug depth inside the window
lf_defl = lf_engage + 0.3;                    // leaf centre travel to pass / release the lug
tg_t = hg_off - 2 * sd_c;                     // tongue thickness (v)
tg_x0 = notch_w / 2 + 1;                      // tongue inner end (|x|)
tg_x1 = hg_w / 2 - hg_web - sd_c;             // tongue outer end (|x|)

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
// Moment: 1 kg box, centre 60 mm in front of the back wall, plus a 100 N accidental pull.
//  (a) 100 N straight DOWN at the box centre: the arms reach past the centre, so it is carried in
//      bearing; the arms bend along their layers.
//  (b) 100 N straight OUT (away from the post) at the lid top, z = 50: the box tips about the arm
//      tips; the lug under the leaf holds the back down, the tongues take the 100 N at their tips.
mi_W = 9.81;
arm_w = len(sd_arms) == 0 ? 0 : sd_arms[0][1] - sd_arms[0][0] + sd_arms[1][1] - sd_arms[1][0];
arm_stress = arm_w == 0 ? 0 : (mi_W + 100) * 60 / (arm_w * pow(sd_tf, 2) / 6);
out_uplift = arm_w == 0 ? 0 : 100 * 50 / (sd_arm_len + hg_off + hg_t + lug_p / 2);
tg_Z = 2 * (tg_x1 - tg_x0) * pow(tg_t, 2) / 6;
tg_stress = 100 * (tg_h - 1) / tg_Z;          // across layers
// Without arms (the coupon test piece) the tongues alone carry the moment, across layers:
tg_moment_cap = mi_s_il * tg_Z;               // N mm

assert(lf_strain <= 0.015, "saddle leaf strain over 1.5 % (bends in the layer plane)");
assert(uplift_cap >= 100, "saddle uplift capacity under 100 N");
assert(lf_engage >= 1.5 && lf_engage <= lf_t + 1.0, "lug must poke right through the leaf");
assert(leg_len >= lf_defl + 2, "no room behind the leaf to bow");
assert(tg_x1 - tg_x0 >= 8 && tg_t >= 3.5, "tongue too small");
assert(arm_w == 0 || (arm_stress <= mi_s_in / 1.5 && out_uplift <= uplift_cap / 2
       && tg_stress <= mi_s_il / 1.2), "saddle moment margins: arms 1.5, latch 2, tongues 1.2");
assert(rw_top <= hg_h, "rear wall must stay below the hanger top (lid skirt keep-out above)");
echo(str("MOUNT hanger ", hg_w, " x ", hg_t, " x ", hg_h, " standing ", hg_off, " off the wall; lug ",
         lug_w, " x ", lug_p, " x ", lug_h, "; saddle ", sd_w, " wide, v ", sd_front, "..", v_back,
         ", floor ", sd_tf, "; leaf ", lf_L, " x ", lf_t, " travel ", lf_defl, " strain ",
         round(lf_strain * 10000) / 100, " %, push <= ", round(lf_push_max * 10) / 10,
         " N; uplift capacity ", round(uplift_cap), " N (lintel ", round(up_lintel), ", leaf ends ",
         round(up_leaf_ends), ", lug ", round(up_lug), ")"));
echo(str("MOUNT loads: arms ", arm_w, " mm wide, ", round(arm_stress * 10) / 10, " MPa of ", mi_s_in,
         " for 110 N down at 60 mm; 100 N out at z=50: latch ", round(out_uplift), " N of ",
         round(uplift_cap), ", tongues ", round(tg_stress * 10) / 10, " MPa of ", mi_s_il,
         " across layers; tongues alone carry ", round(tg_moment_cap), " N mm"));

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
