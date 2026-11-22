// Five throttle linkage variants (A-E) for the RETAINED MG995 X-horn. No winner is selected.
//
// =============================================================================
// FRAME CONTRACT (this file is the authority for the horn-side interface)
// =============================================================================
// Origin : the MG995 output-shaft axis. +Z up, along the shaft. z = 0 is the horn UNDERSIDE;
//          the retained horn occupies z = 0 .. x_horn_thickness_mm. The scene places this
//          frame at the mount's published horn datum (throttle_horn_base_mm()).
// Plan   : the horn's arms lie at 45 + 90*k degrees. Every part is modelled in the ARM-LOCAL
//          frame (+X along arm 0, +Y toward arm 1); the assembly rotates it 45 degrees.
// The rod eye (RodGeometry): a horizontal plate 4 mm thick with a vertical 6.6 mm cut bore.
//
// =============================================================================
// WHAT CHANGED (2026-11-03 simplification, W4)
// =============================================================================
// Every pin + keeper ring + press cap set is gone (27 horn pieces -> 11, U cap dropped). Two
// prints per variant, three for E (its replaceable bushing). ONE retention primitive does all
// of it -- the in-plane twin snap leg of printed_joints.scad:
//   * HORN retention: every variant shares ONE cradle (horn_cradle). It sits OVER the horn
//     with all four arms in closed channels (torque in bearing along each arm, not shear in
//     2.4 mm index pins) and two snap legs (arms 2 and 3) hook under the arms. The cradle
//     prints with its bed 1.2 mm BELOW the horn's underside, so the legs, their barbs, and
//     every print-in-place body (C's shoe and cam, D's ball) stand on the same bed.
//   * ROD-EYE retention: a snap post (flange, spigot, neck, flat-bottomed head) and the ONE
//     shared clip STL (A, B, C, D and the U fitting); variant E's pin plate carries two legs
//     of its own that snap into its towers.
// Each leg retains ALONE (fit_checks: *_one_leg_* probes, six directions each).
//
// =============================================================================
// PRINTABLE SELECTORS (consumed by the catalog)
// =============================================================================
//   any variant, part "clip": the shared eye clip (qty 1 per post; 5 posts across A-D + U)
//   A: carrier
//   B: carrier
//   C: pip   (carrier + continuous-radius shoe + cam lock: 3 captive bodies)
//   D: pip   (carrier + captive truncated ball and its post: 2 captive bodies)
//   E: carrier, pin_plate, bushing
//
// =============================================================================
// WHAT IS STILL UNVERIFIED (stated, not hidden)
// =============================================================================
//   * Horn arm width (10), tip radius (22), hub clearance (12), thickness (2) and hole
//     radius (18) are DESIGN CAPACITIES, TO MEASURE. The cradle's channels assume four
//     straight 10 mm arms; a tapered or rounded real arm needs the channel re-cut.
//   * The cradle reaches 1.2 mm below the horn's underside (cr_under, the old keeper rings
//     needed 3.1 mm at r = 18). The horn-to-servo-case clearance is TO MEASURE.
//   * The horn must come off the servo to fit or remove a cradle (press the horn up into it,
//     refit the factory screw through the hub hole).
//   * LATERAL THROW: the owner's 63.5-114.3 mm band needs ~48.5 mm of radius at a 60 degree
//     sweep. Joint radii here: A 18, B 21.6, C 12-30, D 18, E 30. No variant covers it.
//   * No retention, holding force, wear life or fatigue claim is made from geometry. Snap
//     force, C's clamp force and slip load, and the post roots' interlayer strength are
//     coupon items. Material: PETG (E ~2 GPa, yield ~50 MPa, working strain <= 2 %).
//
// =============================================================================
// PUBLIC PLACEMENT CONTRACT (consumed by assemblies.scad and the rod probes)
// =============================================================================
//   variant_rod_eye_center(variant, radius_mm) -> [x, y, z] of the rod eye's bore centre
//   variant_rod_eye_xy(variant, radius_mm), variant_rod_eye_z(variant)
//   variant_rod_eye_axis()                     -> [0, 0, 1]  (vertical bore)
//   variant_joint_radius(variant, radius_mm)    -> effective joint radius
// The scene places the rod with rotate([0, -90, 0]) at that centre.

include <parameters.scad>
use <printed_joints.scad>

// ---- Provisional horn-derived capacities (ALL TO MEASURE) --------------------------
horn_r = x_horn_arm_radius_mm;               // 18: the arm hole's radius (A's station)
horn_t = x_horn_thickness_mm;                 // 2
shaft_clear = x_horn_hub_clear_d_mm;          // 12: hub hole, clears the factory retainer
horn_arm_w = 10;                              // DESIGN CAPACITY: arm width
horn_arm_tip_r = horn_r + 4;                  // DESIGN CAPACITY: arm tip radius
horn_arm_angle_deg = 45;                      // first arm; matches the horn reference

// The published fork gap for the rod eye (4 mm plate + 0.4 mm clearance).
function eye_fork_gap() = is_undef(rod_eye_fork_gap) ? 4.8 : rod_eye_fork_gap;
assert(abs(eye_fork_gap() - 4.8) < 1e-6,
       "Rod eye fork gap must stay 4.8 mm (4 mm plate + 0.4 mm clearance)");

// =============================================================================
// The shared horn cradle
// =============================================================================
cr_under = 1.2;                        // bed below the horn underside (TO MEASURE clearance)
cr_bed = -cr_under;
cr_gap = 0.2;                          // arm to channel, sides and top
cr_top = 5.0;                          // cradle top: a 2.8 mm roof over each arm
cr_roof_z = horn_t + cr_gap;           // 2.2: the channel's roof
cr_ch_hw = horn_arm_w / 2 + cr_gap;    // 5.2: channel half width
cr_sleeve_hw = cr_ch_hw + 2.4;         // 7.6: 2.4 mm channel walls
cr_sleeve_len = horn_arm_tip_r + 2.2;  // 24.2; the channels run out open-ended
cr_hub_r = 12;                         // inter-arm hub plate
// Snap legs: arms 2 and 3 (clear of every variant's mechanism). Each leg is a channel wall
// freed over cr_leg_r0..cr_leg_r1, rooted inboard, with a barb at its outboard end that
// hooks 0.6 mm under the arm's edge (0.8 reach - 0.2 side clearance).
cr_leg_arms = [2, 3];
cr_leg_r0 = 6.5;                       // root
cr_leg_r1 = 17;                        // free end
cr_leg_t = 1.4;
cr_leg_slot = 1.0;                     // relief behind and beyond the leg
cr_leg_sleeve_hw = cr_ch_hw + cr_leg_t + cr_leg_slot + 2.0;   // 9.6: 2 mm outer wall
cr_barb = 0.8;
cr_barb_len = 1.5;
cr_catch_z = -0.1;                     // the barb's flat top, 0.1 mm under the horn
cr_spread = cr_barb - cr_gap + 0.1;    // insertion spread at the barb: 0.7
assert(snap_leg_strain(cr_leg_r1 - cr_barb_len - cr_leg_r0, cr_leg_t, cr_spread) <= snap_strain_max(),
       "cradle leg strain exceeds the PETG working limit");

// Plan footprint of the cradle (hub plate + four sleeves); variants add their own.
module cradle_footprint() {
    translate([0, 0, cr_bed]) linear_extrude(height = cr_top - cr_bed) {
        circle(r = cr_hub_r, $fn = 96);
        for (k = [0:3]) rotate(90 * k) {
            hw = len(search(k, cr_leg_arms)) > 0 ? cr_leg_sleeve_hw : cr_sleeve_hw;
            translate([0, -hw]) square([cr_sleeve_len, 2 * hw]);
        }
    }
}

// Hub hole, the four arm channels and the two leg zones.
module cradle_cuts() {
    translate([0, 0, cr_bed - 1]) cylinder(d = shaft_clear, h = cr_top - cr_bed + 2, $fn = 96);
    for (k = [0:3]) rotate(90 * k)
        translate([0, -cr_ch_hw, cr_bed - 1])
            cube([cr_sleeve_len + 1, 2 * cr_ch_hw, cr_roof_z - cr_bed + 1]);
    for (k = cr_leg_arms) rotate(90 * k)
        translate([cr_leg_r0, -(cr_ch_hw + cr_leg_t + cr_leg_slot), cr_bed - 1])
            cube([cr_leg_r1 + cr_leg_slot - cr_leg_r0,
                  2 * (cr_ch_hw + cr_leg_t + cr_leg_slot), cr_top - cr_bed + 2]);
}

// The legs (both sides of each leg arm). `only`: [arm, side] keeps one leg, for the probes.
module cradle_legs(spread = 0, only = undef) {
    for (k = cr_leg_arms, s = [1, -1])
        if (is_undef(only) || (only[0] == k && only[1] == s))
            rotate(90 * k) mirror([0, s < 0 ? 1 : 0, 0])
                // 0.05 off the channel wall's plane, so the leg's root does not split that face.
                translate([cr_leg_r0 - 0.5, cr_ch_hw + 0.05, cr_bed])
                    snap_leg(len = cr_leg_r1 - cr_leg_r0 + 0.5, t = cr_leg_t,
                             h = cr_top - cr_bed - 0.3, barb = cr_barb, barb_len = cr_barb_len,
                             lead = "z", catch_z = cr_catch_z - cr_bed, spread = spread);
}

// A complete carrier: cradle + children(0) (adds) - cuts - children(1) (variant cuts) + legs.
// `legs` false builds the legless body for the one-leg probes.
module cradle_carrier(legs = true, spread = 0, only = undef) {
    difference() {
        union() {
            cradle_footprint();
            if ($children > 0) children(0);
        }
        cradle_cuts();
        if ($children > 1) children(1);
    }
    if (legs) cradle_legs(spread, only);
}

// The retained horn as the cradle's mating reference (four straight arms and a hub disc),
// horn frame. A DESIGN-CAPACITY body for the probes, not a measured horn.
module horn_ref() {
    linear_extrude(height = horn_t) {
        circle(d = shaft_clear - 1, $fn = 60);   // hub, 0.5 mm radially inside the hub hole
        for (k = [0:3]) rotate(90 * k)
            translate([0, -horn_arm_w / 2]) square([horn_arm_tip_r, horn_arm_w]);
    }
}

// =============================================================================
// A - direct: the eye on a snap post right over arm 0's own hole station (r = 18)
// =============================================================================
// The post stands on arm 0's roof, so the eye's load goes straight down the arm. Its root
// flares 45 degrees into the roof (the post's fillet). Prints: carrier + the shared clip.
a_station = [horn_r, 0];

module a_carrier(legs = true, spread = 0, only = undef) {
    cradle_carrier(legs, spread, only) {
        translate([a_station[0], a_station[1], cr_top - 0.01]) snap_post();
        union() {}
    }
}

// =============================================================================
// B - offset lug: the eye on a snap post on a web pad between arms 0 and 3
// =============================================================================
// The pad is solid from the bed up and fuses into both sleeves, so the lug's load spreads
// into two arms' channel walls. The eye sits off the arm line (joint radius 21.6 mm).
b_lug_offset = 12;
b_station = [horn_r, -b_lug_offset];
b_pad_r = 7;

module b_carrier(legs = true, spread = 0, only = undef) {
    cradle_carrier(legs, spread, only) {
        union() {
            translate([b_station[0], b_station[1], cr_bed])
                cylinder(r = b_pad_r, h = cr_top - cr_bed, $fn = 64);
            translate([b_station[0], b_station[1], cr_top - 0.01]) snap_post();
        }
        union() {}
    }
}

// =============================================================================
// D - truncated ball printed captive in a cradle-integral socket (kept from rev 10-30)
// =============================================================================
// The socket sits on the bisector between arms 0 and 1 at r = 18, where no arm lies below
// it, so the ball reaches the cradle's bed and prints captive in its spherical cavity. The
// bottom mouth (9.46) and top mouth (9.2) are both narrower than the 10 mm ball: retention
// is geometric. The ball's post carries a snap post top; the eye takes the shared clip.
d_ball_d = ball_d_mm;                                   // 10
d_socket_clearance = sliding_clearance_mm + 0.2;       // 0.6 mm spherical running gap
d_socket_inner_d = d_ball_d + 2 * d_socket_clearance;  // 11.2
d_ball_center_z = cr_bed + 3;                          // 1.8 (bed + 3, as before)
d_station = horn_r * [cos(45), sin(45)];
d_pad_r = 8.5;
d_stem_d = snap_spigot_d();
d_flare_z = cr_top + 1.5;          // 45-degree flare from the stem to the flange starts here
d_flare_h = (snap_flange_d() - d_stem_d) / 2;
d_flange_z = d_flare_z + d_flare_h;
d_post_z = d_flange_z + snap_flange_t();               // snap_post_top() base
d_ball_articulation_deg = 10;      // declared CAD sweep, not a measured requirement
function d_top_mouth_d() = 2 * sqrt(pow(d_socket_inner_d / 2, 2) - pow(cr_top - d_ball_center_z, 2));
function d_bottom_mouth_d() = 2 * sqrt(pow(d_socket_inner_d / 2, 2) - pow(d_ball_center_z - cr_bed, 2));
assert(d_top_mouth_d() < d_ball_d && d_bottom_mouth_d() < d_ball_d,
       "both socket mouths must be narrower than the ball");

module d_carrier(legs = true, spread = 0, only = undef) {
    cradle_carrier(legs, spread, only) {
        translate([d_station[0], d_station[1], cr_bed])
            cylinder(r = d_pad_r, h = cr_top - cr_bed, $fn = 96);
        translate([d_station[0], d_station[1], d_ball_center_z]) d_socket_cavity();
    }
}

// The spherical cavity as a revolved profile: the arc between the two mouths, then straight
// out through the bed and the top, so both mouths are clean circles (a faceted sphere cut
// by those planes leaves sliver triangles).
module d_socket_cavity() {
    r = d_socket_inner_d / 2;
    zt = cr_top - d_ball_center_z;
    zb = cr_bed - d_ball_center_z;
    at = asin(zt / r);
    ab = asin(zb / r);
    arc = [for (i = [0:40]) let(a = ab + (at - ab) * i / 40) [r * cos(a), r * sin(a)]];
    rotate_extrude($fn = 96)
        polygon(concat([[0, zb - 1], [r * cos(ab), zb - 1]], arc,
                       [[r * cos(at), zt + 1], [0, zt + 1]]));
}

// Ball, stem, 45-degree flare, flange and snap post top, at the station (horn frame).
module d_ball_stem() {
    translate([d_station[0], d_station[1], 0]) {
        intersection() {
            translate([0, 0, d_ball_center_z]) sphere(d = d_ball_d, $fn = 96);
            translate([-d_ball_d, -d_ball_d, cr_bed]) cube([2 * d_ball_d, 2 * d_ball_d, d_ball_d]);
        }
        translate([0, 0, d_ball_center_z])
            cylinder(d = d_stem_d, h = d_flare_z - d_ball_center_z + 0.01, $fn = 64);
        translate([0, 0, d_flare_z])
            cylinder(d1 = d_stem_d, d2 = snap_flange_d(), h = d_flare_h + 0.01, $fn = 64);
        translate([0, 0, d_flange_z]) cylinder(d = snap_flange_d(), h = snap_flange_t() + 0.01, $fn = 64);
        translate([0, 0, d_post_z]) snap_post_top();
    }
}

// The ball pitched about its centre (about the radial axis), for the range probes.
module d_ball_stem_pitched(angle, axis = [1, 0, 0]) {
    translate([d_station[0], d_station[1], d_ball_center_z]) rotate(a = angle, v = axis)
        translate([-d_station[0], -d_station[1], -d_ball_center_z]) d_ball_stem();
}

// =============================================================================
// E - double-shear clevis with a replaceable printed bushing
// =============================================================================
// Beyond arm 0's tip at r = 30. The LOWER ear is the cradle's extension pad, with a blind
// pin bore. Two towers stand behind the eye (the -Y side: the rod leaves along +Y). The
// PIN PLATE is the UPPER ear: it drops into a pocket in each tower and its pin goes down
// through the eye's bushing into the lower ear. The pocket's end walls locate the plate in
// Y and its floor carries it, so the pin's top is held: the eye is in double shear. Two snap
// legs on the plate (the shared primitive) catch under a lip in each tower's outer wall.
// The pin does not turn: the eye and its bushing turn on it, so the wear parts (pin plate
// and bushing) are both replaceable. Prints: carrier, pin plate, bushing.
e_radius = 30;
e_pin_d = 4.6;
e_bore_d = e_pin_d + 0.4;          // locating fit in the lower ear
e_bushing_od = 6.4;                // 0.1 mm per side slip fit in the eye's 6.6 mm cut bore
e_bushing_id = e_pin_d + 0.4;      // 0.2 mm running clearance per side on the pin
e_lower_top = cr_top;              // the lower ear's face
e_bore_z = e_lower_top + eye_fork_gap() / 2;            // 7.4: the eye's bore centre
e_plate_z0 = e_lower_top + eye_fork_gap();               // 9.8: the plate's underside
e_plate_t = 2.4;
e_plate_z1 = e_plate_z0 + e_plate_t;
e_pin_tip_z = 0.2;                 // the pin's tip, 0.4 above the bore's blind floor
e_bore_floor_z = e_pin_tip_z - 0.4;
// Towers (relative to the pin): |x| in [e_tw_in, e_tw_out], y in [e_tw_y0, e_tw_y1].
e_tw_in = 9.5;                     // clears the eye's back corners (8.49 mm swept radius)
e_pocket_out = 12.0;               // pocket's outer face (the outer wall's inner face)
e_tw_out = 14.4;                   // outer wall 2.4: 1.4 mm stays behind the groove
e_tw_y0 = -17;
e_tw_y1 = -1;
e_tw_top = e_plate_z1 + 2.0;       // the lip stands 2 mm over the plate
e_pocket_y0 = e_tw_y0 + 1.2;       // pocket end walls 1.2 mm: they locate the plate in Y
e_pocket_y1 = e_tw_y1 - 1.2;
e_plate_clear = 0.2;
e_body_hw = e_tw_in - e_plate_clear;                     // 9.3: plate body between the towers
// Plate legs: along +Y at each X end, rooted in a block across the plate's back; a barb on
// each leg's free end snaps outward into the groove under the tower's lip.
e_leg_t = 1.2;
e_barb = 0.8;
e_barb_len = 2.4;
e_leg_x1 = e_pocket_out - e_plate_clear;                 // 11.8: leg's outer (barb) face
e_leg_x0 = e_leg_x1 - e_leg_t;                           // 10.6
e_root_y0 = e_pocket_y0 + e_plate_clear;                 // -12.6
e_root_y1 = e_root_y0 + 1.6;                             // the root block
e_leg_tip_y = e_pocket_y1 - e_plate_clear;               // -2.4
e_plate_front_y = 3;
e_groove_z1 = e_plate_z0 + 2.1;                          // groove roof = the lip's underside
e_groove_out = e_pocket_out + e_barb + 0.2;
e_catch_h = 2.0;                                         // barb's flat catch above the plate's underside
e_spread = e_barb - e_plate_clear + 0.1;                 // to pass the lip: 0.7
e_leg_len = e_leg_tip_y - e_root_y1;                     // 8.6
e_pad = [e_radius - e_tw_out - 1, e_radius + e_tw_out + 1];   // extension pad, x
e_pad_y = [e_tw_y0 - 1, 7];
function e_ear_t_mm() = e_plate_t;
assert(e_groove_z1 > e_plate_z0 + e_catch_h, "the plate's barb must fit under the lip");
assert(e_leg_x0 - e_body_hw >= e_spread + 0.2, "E plate legs need room to flex inward");
assert(snap_leg_strain(e_leg_len - e_barb_len, e_leg_t, e_spread) <= snap_strain_max(),
       "E plate leg strain exceeds the PETG working limit");

// Both towers' solid, and their pocket + groove cuts, relative to the pin.
module e_tower_pair() {
    for (m = [0, 1]) mirror([m, 0, 0])
        translate([e_tw_in, e_tw_y0, cr_top - 0.01])
            cube([e_tw_out - e_tw_in, e_tw_y1 - e_tw_y0, e_tw_top - cr_top + 0.01]);
}
module e_tower_cuts() {
    for (m = [0, 1]) mirror([m, 0, 0]) {
        translate([e_tw_in - 1, e_pocket_y0, e_plate_z0])
            cube([e_pocket_out - e_tw_in + 1, e_pocket_y1 - e_pocket_y0, 20]);
        translate([e_pocket_out - 0.01, e_pocket_y0, e_plate_z0])
            cube([e_groove_out - e_pocket_out + 0.01, e_pocket_y1 - e_pocket_y0,
                  e_groove_z1 - e_plate_z0]);
    }
}

module e_carrier(legs = true, spread = 0, only = undef) {
    cradle_carrier(legs, spread, only) {
        union() {
            translate([e_pad[0], e_pad_y[0], cr_bed])
                cube([e_pad[1] - e_pad[0], e_pad_y[1] - e_pad_y[0], cr_top - cr_bed]);
            translate([e_radius, 0, 0]) e_tower_pair();
        }
        union() {
            translate([e_radius, 0, e_bore_floor_z]) cylinder(d = e_bore_d, h = 20, $fn = 48);
            translate([e_radius, 0, 0]) e_tower_cuts();
        }
    }
}

// The pin plate in the INSTALLED pose (horn frame). `legs` [1, -1] (+x, -x); `spread`: probes.
module e_pin_plate(legs = [1, -1], spread = 0) {
    translate([e_radius, 0, 0]) {
        translate([-e_body_hw, e_root_y0, e_plate_z0])
            cube([2 * e_body_hw, e_plate_front_y - e_root_y0, e_plate_t]);
        translate([-e_leg_x1, e_root_y0, e_plate_z0])
            cube([2 * e_leg_x1, e_root_y1 - e_root_y0, e_plate_t]);
        translate([0, 0, e_pin_tip_z])
            cylinder(d = e_pin_d, h = e_plate_z0 - e_pin_tip_z + 0.01, $fn = 48);
        for (s = legs) mirror([s < 0 ? 1 : 0, 0, 0])
            // Leg frame x -> +Y, leg frame +y (its flex side) -> -X: inward.
            translate([e_leg_x1, e_root_y1 - 0.5, e_plate_z0]) rotate([0, 0, 90])
                snap_leg(len = e_leg_len + 0.5, t = e_leg_t, h = e_plate_t, barb = e_barb,
                         barb_len = e_barb_len, lead = "z", catch_z = e_catch_h,
                         spread = spread);
    }
}
module e_bushing() {
    difference() {
        cylinder(d = e_bushing_od, h = 4, $fn = 64);
        translate([0, 0, -1]) cylinder(d = e_bushing_id, h = 6, $fn = 48);
    }
}

// =============================================================================
// C - continuously variable radius, locked by a print-in-place cam friction lock
// =============================================================================
// C FRAME: u along the bisector between arms 0 and 1 (u = the eye's radius), v toward arm 1.
// Slide: the rev 10-30 45-degree dovetail, now a rail standing on the cradle's top. The
// shoe's tongue (u = r - 0.6 .. r + 13.4) runs in its track; the closed track ends stop the
// eye at r = 12 and r = 30. A 1.2 mm FIN under the tongue runs down a bed-through throat that
// lies between the arm channels (no arm under it) to the cradle's bed, so the shoe prints in
// place, and runs on 25 mm behind the post: it is the lock's clamped member.
// Lock, at the FIXED station u = 33 (the fin covers it at every radius):
//   * a cam disc (the third print-in-place body) turns on a vertical spindle in a bed-level
//     pocket beside the throat. Its lobe pushes the fin 0.6 mm across the throat onto the
//     rigid far wall (the shoe's own side play in the rail is also 0.6 mm, so the shoe and the
//     fin stop together);
//   * the lobe is a COMPLIANT FINGER: an arc cantilever along the disc's rim, freed from the
//     disc by an internal slot and rooted 76 degrees behind its contact. Closed, the finger is
//     deflected 1.0 mm against the fin: the stored preload, at <= 1.8 % strain, so +/-0.2 mm
//     of print scatter changes the preload by ~20 %, not 100 %. Its outer face is the pad;
//     the fin's 13 x 5 mm flat face on the rigid far wall is the wide flat bearing;
//   * the lobe peaks 0.3 mm above its closed radius 15 degrees before closed (a definite
//     over-centre valley: the fin's reaction then turns the cam further closed) and the
//     pointer meets a stop 5 degrees after closed.
// The spindle rises beside the rail to a 45-degree collar (it hangs the disc from the boom's
// top) and a pointer you turn by hand: back along the rail is OPEN, square to it is LOCKED.
// Holding is FRICTION at the lobe and on the far wall. No holding force is claimed: the
// finger's preload and the slip load are coupon items.
c_u_min = horn_radius_min_mm;          // 12
c_u_max = horn_radius_max_mm;          // 30
c_gap = sliding_clearance_mm + 0.2;    // 0.6: the shoe's print-in-place gap
c_rail_z0 = cr_top;                    // the rail stands on the cradle's top
c_throat_w = 2.4;
c_fin_w = c_throat_w - 2 * c_gap;      // 1.2
c_base_w = 8.4;                        // dovetail at its widest (45-degree flare from the throat)
c_neck_w = 5.6;
c_flare_h = (c_base_w - c_throat_w) / 2;                // 3
c_dovetail_depth = (c_base_w - c_neck_w) / 2;          // 1.4
c_rail_h = 7.0;
c_rail_w = 12;
c_tongue_a = 0.6;                      // tongue inboard of the post
c_tongue_b = 13.4;                     // tongue outboard of the post
c_fin_len = 25;                        // fin behind the post: covers the lock at every radius
c_track = [c_u_min - c_tongue_a - c_gap, c_u_max + c_tongue_b + c_gap];   // 10.8 .. 44
c_throat = [c_track[0], c_u_max + c_fin_len + c_gap];                      // 10.8 .. 55.6
c_rail = [c_track[0] - 1, c_track[1] + 1];
c_neck_top = c_rail_z0 + c_rail_h + 1.2;   // 1.2 over the rail: no flat face within 1 mm
c_neck_t = c_neck_w - 2 * c_gap;           // 4.4
// 45-degree hull from the neck to the flange: it must reach the flange's far edge inboard.
c_hull_h = max((snap_flange_d() - c_neck_t) / 2, snap_flange_d() / 2 - c_tongue_a) + 0.1;
c_flange_z = c_neck_top + c_hull_h;
c_post_z = c_flange_z + snap_flange_t();
c_tail_top = c_rail_z0 - 1.2;          // the fin's tail top, 1.2 under the rail's end wall
// The lock.
c_lock_u = c_u_max + 3;                // 33: the lobe meets the fin at u ~30..36
c_spindle_d = 4;
c_spindle_hole = c_spindle_d + 0.8;
c_collar_d = 6.0;
c_disc_v = -(c_rail_w / 2 + c_collar_d / 2 + 0.6);     // -9.6: collar 0.6 off the rail
c_disc_h = 3.0;
// Pocket roof 1.5 over the disc: it is a ~23 mm circular bridge, so the margin is for sag.
c_disc_roof = cr_bed + c_disc_h + 1.5;
c_lobe_contact = abs(c_disc_v) - c_throat_w / 2 + c_fin_w;   // fin on the far wall: 9.6
c_lock_preload = 1.0;                                        // finger deflection, closed
c_lobe_closed = c_lobe_contact + c_lock_preload;             // 10.6, undeflected
c_lobe_crest = c_lobe_closed + 0.3;
c_crest_before = 15;                   // degrees before closed
c_stop_after = 5;
c_base_r = abs(c_disc_v) - c_fin_w / 2 - 0.4;                // 8.6: 0.4 off the resting fin
c_close_deg = 90;                      // open (as printed) -> closed, counter-clockwise
// Compliant finger: the lobe's rim band from c_finger_root (degrees, the lobe frame) to
// c_finger_tip, c_finger_t thick, freed by a c_finger_slot internal slot.
c_finger_t = 1.6;
c_finger_slot = 1.8;                   // > the crest's 1.3 mm deflection
c_finger_root = -70;
c_finger_tip = c_crest_before + 50;    // where the lobe returns to the base radius
// Arc length from the root to the contact at the crest (the worst case), at the base radius.
c_finger_len = (c_crest_before - c_finger_root) * PI / 180 * c_base_r;
c_collar_z = cr_top + 0.4;
c_pointer_len = 7.5;
c_stop_r = 5.8;
assert(snap_leg_strain(c_finger_len, c_finger_t, c_lobe_crest - c_lobe_contact)
       <= snap_strain_max(), "C cam finger strain exceeds the PETG working limit");
assert(c_lock_preload >= 1.0, "the plan's lock criterion: >= 1.0 mm stored deflection");
assert(c_finger_slot > c_lobe_crest - c_lobe_contact + 0.4, "the finger needs room to deflect");

// The dovetail track cut, (v, z) profile, from the throat's top upward.
module c_track_profile() {
    polygon([[-c_throat_w / 2, c_rail_z0 - 0.01], [c_throat_w / 2, c_rail_z0 - 0.01],
             [c_base_w / 2, c_rail_z0 + c_flare_h],
             [c_neck_w / 2, c_rail_z0 + c_flare_h + c_dovetail_depth],
             [c_neck_w / 2, c_rail_z0 + c_rail_h + 1],
             [-c_neck_w / 2, c_rail_z0 + c_rail_h + 1],
             [-c_neck_w / 2, c_rail_z0 + c_flare_h + c_dovetail_depth],
             [-c_base_w / 2, c_rail_z0 + c_flare_h]]);
}

// The tongue, (v, z): the track + throat offset inward by the gap, from the bed to the neck top.
module c_tongue_profile() {
    intersection() {
        offset(delta = -c_gap) union() {
            c_track_profile();
            translate([-c_throat_w / 2, cr_bed - 2]) square([c_throat_w, c_rail_z0 - cr_bed + 2]);
            translate([-c_neck_w / 2, c_rail_z0 + c_flare_h]) square([c_neck_w, 20]);
        }
        translate([-10, cr_bed]) square([20, c_neck_top - cr_bed]);
    }
}

// Extrude a (v, z) profile along u from u0 to u1, in the C frame.
module c_along(u0, u1) {
    translate([u0, 0, 0]) rotate([90, 0, 90]) linear_extrude(height = u1 - u0) children();
}

module c_frame() { rotate([0, 0, 45]) children(); }

// The shoe at eye radius r, C frame.
module c_shoe_c(r) {
    c_along(r - c_tongue_a, r + c_tongue_b) c_tongue_profile();
    // The fin's tail, behind the tongue, in the throat only.
    translate([r + c_tongue_b - 0.01, -c_fin_w / 2, cr_bed])
        cube([c_fin_len - c_tongue_b + 0.01, c_fin_w, c_tail_top - cr_bed]);
    hull() {
        translate([r - c_tongue_a, -c_neck_t / 2, c_neck_top - 0.01])
            cube([c_tongue_a + c_tongue_b, c_neck_t, 0.01]);
        translate([r, 0, c_flange_z - 0.01]) cylinder(d = snap_flange_d(), h = 0.01, $fn = 64);
    }
    translate([r, 0, c_flange_z]) cylinder(d = snap_flange_d(), h = snap_flange_t() + 0.01, $fn = 64);
    translate([r, 0, c_post_z]) snap_post_top();
}

// ---- The cam ------------------------------------------------------------------------------
// Lobe radius against phi, the angle from the lobe's closed direction (+ = the side that
// reaches the window first while closing): base, a ramp to the crest at +c_crest_before, down
// to the closed radius at 0, then back to the base behind it.
function c_lobe_r(phi) =
    phi > c_crest_before + 50 ? c_base_r :
    phi > c_crest_before ? c_base_r + (c_lobe_crest - c_base_r) * (c_crest_before + 50 - phi) / 50 :
    phi > 0 ? c_lobe_closed + (c_lobe_crest - c_lobe_closed) * phi / c_crest_before :
    phi > -12 ? c_lobe_closed + (c_base_r - c_lobe_closed) * (-phi) / 12 :
    c_base_r;

// `deflect` pushes the finger's outer face in by that much (the contact probes' model).
function c_in_finger(a) = a >= c_finger_root && a <= c_finger_tip;
module c_cam_2d(deflect = 0) {
    difference() {
        polygon([for (a = [-180:1:179]) (c_lobe_r(a) - (c_in_finger(a) ? deflect : 0))
                                         * [cos(a), sin(a)]]);
        // The slot behind the finger, and its exit past the finger's free tip.
        polygon(concat(
            [for (a = [c_finger_root:1:c_finger_tip + 3])
                (c_lobe_r(min(a, c_finger_tip)) - c_finger_t) * [cos(a), sin(a)]],
            [for (a = [c_finger_tip + 3:-1:c_finger_root])
                (c_lobe_r(min(a, c_finger_tip)) - c_finger_t - c_finger_slot) * [cos(a), sin(a)]]));
        polygon([for (a = [c_finger_tip + 1, c_finger_tip + 3]) (c_base_r - c_finger_t - c_finger_slot) * [cos(a), sin(a)],
                 for (a = [c_finger_tip + 3, c_finger_tip + 1]) (c_lobe_crest + 1) * [cos(a), sin(a)]]);
    }
}

// The cam body in DISC coordinates: lobe along +x, pointer along -x.
module c_cam_body(deflect = 0) {
    cone_h = (c_collar_d - c_spindle_d) / 2;
    translate([0, 0, cr_bed]) linear_extrude(height = c_disc_h) c_cam_2d(deflect);
    translate([0, 0, cr_bed + c_disc_h - 0.01])
        cylinder(d = c_spindle_d, h = c_collar_z - cr_bed - c_disc_h + 0.02, $fn = 48);
    translate([0, 0, c_collar_z]) cylinder(d1 = c_spindle_d, d2 = c_collar_d, h = cone_h, $fn = 48);
    translate([0, 0, c_collar_z + cone_h - 0.01]) cylinder(d = c_collar_d, h = 1.0, $fn = 48);
    // Pointer: a vertical blade along -x with a 45-degree underside.
    translate([0, 0.8, c_collar_z + cone_h + 0.99]) rotate([90, 0, 0])
        linear_extrude(height = 1.6) mirror([1, 0])
            polygon([[0, 0], [c_collar_d / 2, 0],
                     [c_pointer_len, c_pointer_len - c_collar_d / 2],
                     [c_pointer_len, c_pointer_len - c_collar_d / 2 + 2], [0, 4]]);
}

// The cam turned `theta` from its print pose (0 = open: lobe along +u). theta = c_close_deg
// faces the lobe at the throat (+v); the pointer then points -v, square to the rail.
module c_cam_c(theta = 0, deflect = 0) {
    translate([c_lock_u, c_disc_v, 0]) rotate([0, 0, theta]) c_cam_body(deflect);
}

// Stop post on the boom: the pointer meets it c_stop_after degrees past closed.
module c_stop_c() {
    a = 270 + c_stop_after + asin((0.8 + 1.2) / c_stop_r) - 1;
    translate([c_lock_u + c_stop_r * cos(a), c_disc_v + c_stop_r * sin(a), cr_top - 0.01])
        cylinder(d = 2.4, h = c_collar_z + (c_collar_d - c_spindle_d) / 2 + 8 - cr_top, $fn = 24);
}

// Boom under the rail and around the lock, the rail and the stop (adds), C frame.
module c_adds_c() {
    translate([c_rail[0], -(c_rail_w / 2 + 1), cr_bed])
        cube([c_throat[1] + 1.5 - c_rail[0], c_rail_w + 2, cr_top - cr_bed]);
    translate([c_lock_u, c_disc_v, cr_bed])
        cylinder(r = c_lobe_crest + 2.2, h = cr_top - cr_bed, $fn = 96);
    translate([c_rail[0], -c_rail_w / 2, c_rail_z0 - 0.01])
        cube([c_rail[1] - c_rail[0], c_rail_w, c_rail_h + 0.01]);
    c_stop_c();
}

module c_cuts_c() {
    c_along(c_track[0], c_track[1]) c_track_profile();
    translate([c_throat[0], -c_throat_w / 2, cr_bed - 1])
        cube([c_throat[1] - c_throat[0], c_throat_w, c_rail_z0 - cr_bed + 1.01]);
    // Cam pocket at the bed, stopping at the throat's near wall plane; the spindle hole.
    intersection() {
        translate([c_lock_u, c_disc_v, cr_bed - 1])
            cylinder(r = c_lobe_crest + 0.6, h = c_disc_roof - cr_bed + 1, $fn = 96);
        translate([c_lock_u - 20, -40, cr_bed - 2]) cube([40, 40 - c_throat_w / 2 + 0.01, 20]);
    }
    translate([c_lock_u, c_disc_v, cr_bed]) cylinder(d = c_spindle_hole, h = 20, $fn = 48);
}

module c_carrier(legs = true, spread = 0, only = undef) {
    cradle_carrier(legs, spread, only) {
        c_frame() c_adds_c();
        c_frame() c_cuts_c();
    }
}

module c_shoe(r = horn_radius_default_mm) { c_frame() c_shoe_c(r); }
module c_cam(theta = 0, deflect = 0) { c_frame() c_cam_c(theta, deflect); }

// =============================================================================
// Shared eye clip placement (horn frame)
// =============================================================================
// Every post-type variant's clip, seated on its post with its body pointing radially out.
function variant_post_xy(variant, radius_mm = horn_radius_default_mm) =
    variant == "A" ? a_station :
    variant == "B" ? b_station :
    variant == "C" ? radius_mm * [cos(45), sin(45)] :
    variant == "D" ? d_station : undef;
function variant_post_top_z(variant) =
    variant == "A" || variant == "B" ? cr_top + snap_post_base_h() :
    variant == "C" ? c_post_z :
    variant == "D" ? d_post_z : undef;

module variant_clip_placed(variant, radius_mm = horn_radius_default_mm, legs = [1, -1],
                           spread = 0, shift = [0, 0, 0]) {
    p = variant_post_xy(variant, radius_mm);
    translate([p[0], p[1], variant_post_top_z(variant) + snap_clip_z()] + shift)
        rotate([0, 0, atan2(p[1], p[0]) + 180]) snap_clip(legs, spread);
}

// =============================================================================
// Per-variant dispatch
// =============================================================================
// Part frames: every carrier and PIP print is the horn frame lifted by cr_under, so the bed
// is z = 0. E's pin plate prints plate-down (pin up).
module bed() { translate([0, 0, cr_under]) children(); }

module variant_a(part = "assembly") {
    if (part == "assembly") { a_carrier(); variant_clip_placed("A"); }
    else if (part == "carrier") bed() a_carrier();
    else assert(false, str("A: unknown part ", part));
}

module variant_b(part = "assembly") {
    if (part == "assembly") { b_carrier(); variant_clip_placed("B"); }
    else if (part == "carrier") bed() b_carrier();
    else assert(false, str("B: unknown part ", part));
}

module variant_c(part = "assembly", radius_mm = horn_radius_default_mm) {
    assert(is_num(radius_mm) && radius_mm >= c_u_min && radius_mm <= c_u_max,
           str("C: radius must lie inside [", c_u_min, ", ", c_u_max, "] mm"));
    if (part == "assembly") {
        c_carrier(); c_shoe(radius_mm); c_cam(c_close_deg);
        variant_clip_placed("C", radius_mm);
    } else if (part == "pip") bed() { c_carrier(); c_shoe(radius_mm); c_cam(0); }
    else assert(false, str("C: unknown part ", part));
}

module variant_d(part = "assembly") {
    if (part == "assembly") { d_carrier(); d_ball_stem(); variant_clip_placed("D"); }
    else if (part == "pip") bed() { d_carrier(); d_ball_stem(); }
    else assert(false, str("D: unknown part ", part));
}

module variant_e(part = "assembly") {
    if (part == "assembly") {
        e_carrier(); e_pin_plate();
        translate([e_radius, 0, e_bore_z - 2]) e_bushing();
    } else if (part == "carrier") bed() e_carrier();
    else if (part == "pin_plate")
        translate([0, 0, e_plate_z1]) mirror([0, 0, 1]) translate([-e_radius, 0, 0]) e_pin_plate();
    else if (part == "bushing") e_bushing();
    else assert(false, str("E: unknown part ", part));
}

// =============================================================================
// Public placement contract
// =============================================================================
function variant_rod_eye_local(variant = horn_variant, radius_mm = horn_radius_default_mm) =
    variant == "E" ? [e_radius, 0] : variant_post_xy(variant, radius_mm);

function variant_rod_eye_z(variant = horn_variant) =
    variant == "E" ? e_bore_z : variant_post_top_z(variant) + snap_eye_z();

function variant_rod_eye_xy(variant = horn_variant, radius_mm = horn_radius_default_mm) =
    let(p = variant_rod_eye_local(variant, radius_mm))
    [p[0] * cos(horn_arm_angle_deg) - p[1] * sin(horn_arm_angle_deg),
     p[0] * sin(horn_arm_angle_deg) + p[1] * cos(horn_arm_angle_deg)];

function variant_rod_eye_center(variant = horn_variant, radius_mm = horn_radius_default_mm) =
    [variant_rod_eye_xy(variant, radius_mm)[0], variant_rod_eye_xy(variant, radius_mm)[1],
     variant_rod_eye_z(variant)];

function variant_rod_eye_axis(variant = horn_variant) = [0, 0, 1];

function variant_joint_radius(variant = horn_variant, radius_mm = horn_radius_default_mm) =
    norm(variant_rod_eye_local(variant, radius_mm));


// ---- Values the probes read (fit_checks `use`s this file, which imports no variables) ----
function hv_cr_spread() = cr_spread;
function hv_cr_leg_r1() = cr_leg_r1;
function hv_cr_barb_len() = cr_barb_len;
function hv_cr_ch_hw() = cr_ch_hw;
function hv_e_groove_z1() = e_groove_z1;
function hv_e_plate_z0() = e_plate_z0;
function hv_e_catch_h() = e_catch_h;
function hv_e_tw_top() = e_tw_top;
function hv_e_spread() = e_spread;
function hv_e_radius() = e_radius;
function hv_e_pin_d() = e_pin_d;
function hv_e_lower_top() = e_lower_top;
function hv_e_bore_z() = e_bore_z;
function hv_c_close_deg() = c_close_deg;
function hv_c_stop_after() = c_stop_after;
function hv_c_post_z() = c_post_z;
function hv_c_gap() = c_gap;

// =============================================================================
// Dispatcher
// =============================================================================
// The selector names are DISTINCT from the module parameter names, so `-D horn_variant="B"`
// cannot be shadowed by a module signature default. Part "clip" is the shared eye clip,
// whatever the variant.
horn_variant = "A";
horn_part = "assembly";

module throttle_horn_variant(variant = horn_variant, part = horn_part,
                             radius_mm = horn_radius_default_mm) {
    if (part == "clip") snap_clip();
    else if (part == "assembly")
        rotate([0, 0, horn_arm_angle_deg]) throttle_horn_variant_local(variant, part, radius_mm);
    else throttle_horn_variant_local(variant, part, radius_mm);
}

module throttle_horn_variant_local(variant, part, radius_mm) {
    if (variant == "A") variant_a(part);
    else if (variant == "B") variant_b(part);
    else if (variant == "C") variant_c(part, radius_mm = radius_mm);
    else if (variant == "D") variant_d(part);
    else if (variant == "E") variant_e(part);
    else assert(false, str("unknown variant: ", variant));
}

throttle_horn_variant(horn_variant, horn_part);
