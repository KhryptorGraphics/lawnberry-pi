// The ONE shared retention primitive of the 77603 throttle linkage: the in-plane twin snap leg.
//
// Every rod-eye retention and every horn retention in throttle_horn_variants.scad and
// throttle_u_fitting.scad is built from snap_leg() below. It replaced every printed pin +
// keeper ring + press cap set (and their single 0.9 mm lip snaps, which were brittle
// single-point snaps). The rules it follows:
//
//   * REDUNDANT: every joint has TWO OR MORE independent legs, and each leg retains ALONE.
//     That is a geometric claim proved by CSG (fit_checks.scad: *_one_leg_* probes build the
//     joint with one leg removed and push it 1 mm in each of six directions: contact).
//   * IN-PLANE: every leg is a straight cantilever that flexes in its own print plane, so the
//     snap strain runs along the extrusion lines, never across layers. Every part that
//     carries a leg prints with the leg's flex plane on the bed.
//   * FLAT CATCH: the face that retains is flat and square to the pull-off load, so a load
//     cannot cam the leg open. Only the insertion face is a 45-degree lead-in.
//   * STRAIN-SIZED: 1.5 * t * spread / L^2 <= snap_strain_max() at the insertion spread
//     (straight cantilever, tip load; asserted wherever a leg is built).
//
// Material assumptions (PETG, stated, not measured): E ~ 2.0 GPa, yield ~ 50 MPa, so the
// working strain limit is ~2 % (yield strain ~2.5 %). Snap force, fatigue, creep and how a
// given printer reproduces a 1.2-1.4 mm leg are coupon items, not established here.
//
// Two arrangements use it:
//   1. snap_clip(): a flat U clip, printed flat, that slides sideways onto the neck of a
//      snap_post_top() above a rod eye. A rigid bight wraps the back half of the neck and two
//      long legs carry hooks that close the front. Bight + EITHER hook wraps more than 180
//      degrees, so either leg alone holds the clip on. ONE clip STL serves every rod eye on
//      a post (variants A, B, C, D and the U fitting).
//   2. Horn cradle legs and variant E's pin plate (throttle_horn_variants.scad) place
//      snap_leg() directly.
//
// Callers `use` this file, so every published number is a FUNCTION.
include <parameters.scad>

// ---- Material and sizing rule -----------------------------------------------------------
function snap_E_mpa() = 2000;          // PETG modulus, assumption
function snap_yield_mpa() = 50;        // PETG yield, assumption
function snap_strain_max() = 0.02;     // working strain, <= ~2 %
// Peak bending strain of a straight cantilever of length L and thickness t (in the flex
// direction) whose tip is deflected `spread`.
function snap_leg_strain(len, t, spread) = 1.5 * t * spread / (len * len);

// ---- The snap leg -------------------------------------------------------------------------
// LEG FRAME: the root face is x = 0 and the leg runs along +x to `len`. It occupies
// y = 0 .. t (+y is its outer face, the side it flexes toward when spread) and z = 0 .. h.
// A barb on its inner face (-y) protrudes to y = -barb over the last `barb_len` of its
// length. The barb's CATCH face is flat:
//   lead = "z": insertion is along z. The barb spans z = 0 .. catch_z and its catch face is
//               the flat top z = catch_z; a 45-degree lead-in grows it from the bed upward.
//   lead = "x": insertion is along -x (the mating part enters at the tip and travels toward
//               the root). The catch face is the flat plane x = len - barb_len facing the
//               root; a 45-degree lead-in runs from the tip.
// `spread` deflects the leg outward (+y) by that much at the barb's CATCH end (the barb's
// least-deflected point), for insertion-clearance probes: a rigid rotation about the root.
// Strain is sized at the same point: snap_leg_strain(len to the catch, t, spread).
module snap_leg(len, t, h, barb, barb_len, lead = "z", catch_z = 0, spread = 0) {
    assert(len > 0 && t > 0 && h > 0 && barb > 0 && barb_len > 0, "snap_leg: bad size");
    pivot = 0;
    translate([pivot, t / 2, 0]) rotate([0, 0, atan(spread / (len - barb_len))])
        translate([-pivot, -t / 2, 0]) {
            cube([len, t, h]);
            if (lead == "z") {
                assert(catch_z > barb, "snap_leg: the z lead-in needs catch_z > barb");
                translate([len - barb_len, 0, 0]) rotate([90, 0, 90])
                    linear_extrude(height = barb_len)
                        polygon([[0.3, 0], [0.3, catch_z], [-barb, catch_z],
                                 [-barb, barb], [0, 0]]);
            } else {
                // Lead "x": flat catch at x = len - barb_len, 45-degree lead to the tip.
                lead_len = min(barb, barb_len);
                linear_extrude(height = h)
                    polygon([[len - barb_len, 0.3], [len - barb_len, -barb],
                             [len - lead_len, -barb], [len, 0], [len, 0.3]]);
            }
        }
}

// ---- Snap post top: the catch every rod eye clip engages ----------------------------------
// From z = 0: the eye's running spigot (the eye's 6.6 mm cut bore on 6.2, 0.2 mm axial play
// each side of the 4 mm plate), the clip's neck, then a head whose flat underside is the
// catch and whose 45-degree top is the eye's lead-in. Everything passes the eye's 6.6 bore.
function snap_spigot_d() = 6.2;
function snap_spigot_len() = 4.4;      // 4 mm eye + 0.2 mm axial play each side
function snap_neck_d() = 4.4;
function snap_clip_t() = 2.0;          // the clip's thickness (axial)
function snap_neck_len() = snap_clip_t() + 0.2;  // 0.2 mm axial play for the clip
function snap_head_d() = 6.2;          // must pass the eye's 6.6 mm bore
function snap_head_land() = 0.8;       // cylindrical land above the flat catch
function snap_head_cone() = 1.0;       // 45-degree lead-in to the head's top
function snap_top_h() = snap_spigot_len() + snap_neck_len() + snap_head_land()
                        + snap_head_cone();
// Eye bore centre and clip seat, above the post top's z = 0.
function snap_eye_z() = snap_spigot_len() / 2;
function snap_clip_z() = snap_spigot_len() + 0.1;   // centred in the neck: 0.1 play each side

module snap_post_top() {
    cylinder(d = snap_spigot_d(), h = snap_spigot_len() + 0.01, $fn = 64);
    translate([0, 0, snap_spigot_len()])
        cylinder(d = snap_neck_d(), h = snap_neck_len() + 0.01, $fn = 64);
    translate([0, 0, snap_spigot_len() + snap_neck_len()]) {
        cylinder(d = snap_head_d(), h = snap_head_land() + 0.01, $fn = 64);
        translate([0, 0, snap_head_land()])
            cylinder(d1 = snap_head_d(), d2 = snap_head_d() - 2 * snap_head_cone(),
                     h = snap_head_cone(), $fn = 64);
    }
}

// Flange + 45-degree root flare + snap_post_top, standing on a carrier face at z = 0.
// The flare is the post's root fillet: it spreads the eye's bending load into the carrier
// and prints without an overhang. Eye bore centre at snap_post_eye_z().
function snap_flange_d() = 9;
function snap_flange_t() = 1.0;
function snap_root_flare() = 1.5;      // 45-degree flare from (flange_d + 3) to flange_d
function snap_post_base_h() = snap_root_flare() + snap_flange_t();
function snap_post_eye_z() = snap_post_base_h() + snap_eye_z();
function snap_post_clip_z() = snap_post_base_h() + snap_clip_z();

module snap_post() {
    cylinder(d1 = snap_flange_d() + 2 * snap_root_flare(), d2 = snap_flange_d(),
             h = snap_root_flare() + 0.01, $fn = 64);
    translate([0, 0, snap_root_flare()]) cylinder(d = snap_flange_d(),
                                                 h = snap_flange_t() + 0.01, $fn = 64);
    translate([0, 0, snap_post_base_h()]) snap_post_top();
}

// ---- The clip -----------------------------------------------------------------------------
// CLIP FRAME (seated): the neck's axis is the z axis, the clip lies z = 0 .. snap_clip_t()
// with its mouth toward +x. It is pushed on along +x (the neck enters the mouth, spreads
// the two hooks, and seats in the bight). Unseating needs both hooks spread again.
function clip_seat_r() = snap_neck_d() / 2 + 0.2;   // bight's inner radius: 0.2 radial play
function clip_bight_wall() = 1.2;
function clip_side_x() = 1.0;          // the bight's straight sides run forward to here
function clip_leg_gap() = 0.6;         // bight to leg: prints apart, lets the leg spread
function clip_leg_t() = 1.2;
function clip_leg_y0() = clip_seat_r() + clip_bight_wall() + clip_leg_gap();  // 4.2
function clip_hook_tip_y() = 1.2;      // hook reach toward the neck's axis
// The hook's flat catch: 0.2 mm in front of where the neck's surface crosses the hook tip.
function clip_hook_x() = sqrt(pow(snap_neck_d() / 2, 2) - pow(clip_hook_tip_y(), 2)) + 0.2;
function clip_hook_land() = 0.6;
function clip_hook_barb() = clip_leg_y0() - clip_hook_tip_y();               // 3.0
// Insertion spread at each hook tip: from the tip's reach to clear of the neck by 0.1 mm.
function clip_spread() = snap_neck_d() / 2 - clip_hook_tip_y() + 0.1;        // 1.1
function clip_leg_len() = 10;          // root to the hook's catch face
function clip_root_x() = clip_hook_x() - clip_leg_len();
function clip_back_t() = 1.6;
function clip_tip_x() = clip_hook_x() + clip_hook_land() + clip_hook_barb();
function clip_half_w() = clip_leg_y0() + clip_leg_t();
// Plan radius the seated clip can sweep about the neck (it may turn with the eye).
function clip_sweep_r() = norm([clip_root_x() - clip_back_t(), clip_half_w()]);

assert(snap_leg_strain(clip_leg_len(), clip_leg_t(), clip_spread()) <= snap_strain_max(),
       "clip leg strain exceeds the PETG working limit");
assert(snap_head_d() < 6.6 - 0.3, "the post head must pass the rod eye's 6.6 mm bore");
assert(clip_hook_tip_y() < snap_neck_d() / 2 - 0.5,
       "each hook must reach well past the neck's widest point");

// The clip's rigid body: back plate, spine and bight (a U whose sides stop at clip_side_x).
module clip_body_2d() {
    r = clip_seat_r();
    difference() {
        union() {
            translate([clip_root_x() - clip_back_t(), -clip_half_w()])
                square([clip_back_t() + 0.01, 2 * clip_half_w()]);
            translate([clip_root_x() - 0.01, -(r + clip_bight_wall())])
                square([-clip_root_x() + clip_side_x() + 0.01, 2 * (r + clip_bight_wall())]);
        }
        circle(r = r, $fn = 64);
        translate([0, -r]) square([clip_side_x() + 1, 2 * r]);
    }
}

// `legs`: which legs to build ([1, -1] both; [1] or [-1] one alone, for the probes).
// `spread`: insertion spread at each hook tip.
module snap_clip(legs = [1, -1], spread = 0) {
    linear_extrude(height = snap_clip_t()) clip_body_2d();
    for (s = legs)
        // Leg frame -> clip frame: root at clip_root_x(), inner face at |y| = leg_y0, barb
        // pointing toward the neck. mirror() keeps the barb on the inner side for s = -1.
        mirror([0, s < 0 ? 1 : 0, 0])
            translate([clip_root_x() - 0.5, clip_leg_y0(), 0])
                snap_leg(len = clip_tip_x() - clip_root_x() + 0.5, t = clip_leg_t(),
                         h = snap_clip_t(), barb = clip_hook_barb(),
                         barb_len = clip_hook_land() + clip_hook_barb(), lead = "x",
                         spread = spread);
}
