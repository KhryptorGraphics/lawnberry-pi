// Segmented, fully printed 77603 throttle pushrod with NO purchased fasteners: three prints,
// seven bodies. Every lock is the shared print-in-place lock of ../pip_rod_joints.scad (a
// rigid over-centre lever + a compliant far-wall jaw; mechanics and numbers in its header).
//
// PROVISIONAL DESIGN. The 940-1200 mm setting range is the requested illustrative adjustment
// range. It is NOT a measured mower span, NOT a measured throttle stroke and NOT a verified
// lever path. Nothing in this file proves fit, clamp force, friction, holding force, creep,
// wear life or vibration resistance. Those remain coupon, bench and mower tests.
//
// Printed parts (three prints, seven bodies, zero loose pieces; was four prints, nine bodies):
//   rod_segment_lower    servo eye, 30 mm tube, socket boss A, joint lock A        (2 bodies)
//   rod_segment_middle   spigot A, 30 mm tube, bar socket B, joint lock B          (2 bodies)
//   rod_capture_assembly sliding SLEEVE (cam boss, throttle eye), BAR, cam lever   (3 bodies)
// The fork and its detented thumbwheel are gone: the throttle eye is integral to the sleeve.
//
// Arrangement (rod-local z, servo pin 0 -> throttle pin):
//   servo eye | tube | A socket (330) <- middle spigot | tube | B socket (564) <- BAR -> | ...
//   ... the BAR runs inside the SLEEVE, whose mouth (cam lock) faces the servo and whose far end
//   carries the throttle eye. The bar is fixed to the chain at B; the sleeve slides on it.
//   The capture prints mouth-down: sleeve mouth, bar end and cam lever on the bed, eye on top.
//   (The other way round the throttle eye would sit below the bed: it lies outside the bar's
//   section, so it can only belong to the member whose end is at the top of that print.)
//
// Locks
// -----
// * JOINT A (spigot 34 in socket 35.2) and JOINT B (bar 21.2 in bore 22): lever + jaw + a TOOTH
//   that drops through an arc window into a pocket: POSITIVE, 185 N target carried by the
//   tooth; the jaw only takes up the play. Square sections key rotation.
// * LENGTH (cam lock at the sleeve's mouth): lever + jaw on the bar, CONTINUOUS, friction only:
//   jaw k ~ 367 N/mm, closed deflection 1.2 +/- 0.2 mm -> N ~ 370-510 N; grip 2 mu N >= 220 N at
//   mu 0.3 (TO MEASURE) against the 185 N target. The overtravel lug in the bar's closed groove
//   is the positive anti-separation catch; it is not a length stop.
//
// Fine adjustment: why no thumbwheel. The doc asks for continuous, micro-fine, repeatable
// length with no holes, notches, detents or fixed increments. The previous fine stage was an
// 80-click detented wheel: fixed 0.25 mm increments, which that rule forbids. It is replaced by
// SET-BY-FIT on the continuous slide: with the cam open the sleeve slides freely (0.4 mm side
// play, the jaw pads flush with the old bore line); command the servo to its idle pose, hold the
// throttle lever on its idle stop, drop both eyes on their pins and close the cam. The length is
// then exact to the eyes' 0.4 mm pin clearance with no increment at all, and closing the cam
// cannot drag it (both eyes are on their pins). The scale (V ticks every 5 mm, longer at 10/50,
// on the bar's +X flat, read at the index notch in the sleeve's mouth) records and repeats a
// setting to about 0.5 mm by eye; the servo's software endpoints trim anything finer.
//
// Holding target (UNQUALIFIED, bench coupon test required): rod_holding_target_n (185 N)
// axially for every lock: twice the ~92 N an MG995 stalling at ~1.1 N*m (assignment estimate,
// datasheet value TO VERIFY) pushes through the 12 mm minimum horn radius. Coupons:
// rod_cam_coupon, rod_joint_coupon + rod_joint_coupon_spigot, rod_bar_joint_coupon +
// rod_bar_joint_coupon_bar.
//
// Axes and mating interfaces (eye plates and bores unchanged)
// ---------------------------------------------------------------
// * Rod-local +Z runs from the servo pin toward the throttle pin; the servo pin centre is
//   rod-local (0,0,0). Both eyes are horizontal plates 4 mm thick in X, 12 mm wide in Y, with a
//   6.6 mm cut bore along X, in the x = 0 plane. The tube axis is cranked rod_eye_crank_mm
//   above that plane (+X). Every member is modelled in the TUBE-AXIS frame (tube axis on z,
//   servo bore at x = -crank) at its installed station; throttle_pushrod() adds the crank.
//   The sleeve's tube now stops rod_eye_reach_t_mm (8) short of the throttle eye's bore axis
//   (the fork's body stopped 7 mm short): nothing reaches within 6 mm of the bore toward the cap.
// * The levers are on +Y (world: beside the rod), the ticks on +X (world: on top), the
//   overtravel lug and groove on -X, the jaws on -Y. The scene places the rod with
//   rotate([0, -90, 0]) and a yaw: rod-local X -> world +Z.
include <parameters.scad>
use <../pip_rod_joints.scad>
use <printed_joints.scad>    // snap_spigot_len(): the eye's slot on its pin

// ---- Section --------------------------------------------------------------------------
rod_w = rods_w_mm;                           // 30 mm outer square tube
rod_bore = rods_bore_mm;                     // 22 mm square bore
rod_bar = rods_slider_mm;                    // 21.2 mm square bar (the slide)
rod_gap = joint_clearance_mm;                // 0.4 print-in-place gap
rod_travel = rods_span_max_mm - rods_span_min_mm;   // 260: all continuous, no fine stage
rod_jaw_d = 1.2;                             // closed jaw deflection (pip_rod_joints.scad)

// ---- Eyes (the horn and U-post interface; plates and bores unchanged) -------------------------
rod_eye_plate_t = 4;
rod_eye_plate_w = 12;
rod_eye_bore_d = 5.8;                        // cut bore 5.8 + 2 x 0.4 = 6.6
rod_eye_crank_mm = rod_w / 2 + rod_eye_plate_t / 2 - 1;   // 16
rod_eye_reach_mm = 18;                       // servo bore to the tube's start
rod_eye_reach_t_mm = 8;                      // throttle bore to the sleeve tube's end
rod_eye_fuse_len = 30;
// The rod FALLS from the servo eye to the throttle eye (rod_pitch_deg, parameters.scad), but
// both pins stand upright. So each eye's pad and bore are turned back by that pitch about the
// bore's centre (tube-axis frame, bore at z) and lie flat on their pins as installed; the pad
// is bridged to the straight plate on the tube. Printed upright, the pad leans by the pitch.
module rod_eye_at_pitch(z) {
    translate([-rod_eye_crank_mm, 0, z]) rotate([0, rod_pitch_deg, 0])
        translate([rod_eye_crank_mm, 0, -z]) children();
}

// ---- Chain layout (rod z, tube-axis frame; print-plan lengths, not mower measurements) ----
rod_mouth_a = 330;                           // socket A mouth (lower segment)
rod_mouth_b = 564.5;                         // bar socket B mouth (middle segment)
rod_bar_insert = 31;                         // bar end inside socket B
rod_mouth_clear = 1.5;                       // sleeve mouth to socket B at 940 mm
rod_cap = 1.4;                               // solid end of the sleeve beyond its bore roof
rod_capture_h = print_part_max_len_mm;       // the capture print uses the whole height
rod_sleeve_len = rod_capture_h - rod_eye_reach_t_mm - 6;   // mouth to tube end: 366
rod_bar_len = rod_sleeve_len - rod_cap - rod_bore / 2 - 0.6;   // 353.0, flush at the mouth
rod_bar_lead = 1.5;                          // 45-degree lead chamfer on both bar ends
// Overtravel catch: lug in the sleeve's -X wall, rod_lug_u from its mouth; the bar's -X groove.
rod_lug_u = 30;
rod_lug_len = 7;
rod_groove_w = 6;                            // + the cam's seat travel on its +Y side
rod_groove_depth = 4.6;
rod_catch_travel = 8;                        // further extension at 1200 mm before the catch

// ---- Joint A (spigot in socket, as before; boss 46 for the jaw) ----------------------------
rod_spigot_w = 34;                           // square spigot: keyed against rotation
rod_socket_w = 35.2;                         // 0.6 mm per side to the jaw pads
rod_boss_w = 46;
rod_boss_len_a = 48;
rod_socket_straight = 33.4;                  // then a 45-degree pyramid down to the bore
rod_spigot_insert = 33.8;                    // spigot end below the mouth when seated
rod_spigot_flare = 2;                        // 34 -> 30 just outside the mouth
// ---- Bar locks (joint B and the cam): one housing, a rectangular boss at the mouth ---------
rod_lock_wx = 43;                            // boss across the jaw tongues (X)
rod_lock_far = rod_bore / 2 + rod_jaw_d + 0.4 + 3.6;   // boss -Y half: bore + relief + tongue
rod_boss_len_b = 56;
rod_boss_len_c = 66;

// ---- Lock specs (pip_rod_joints.scad) ------------------------------------------------------
function rod_joint_a_spec() =
    pip_lever_spec(rod_boss_w / 2, rod_socket_w / 2, rod_spigot_w / 2, pivot_out = 2.4,
                   arm = 30, width = 12, pin_r = 4, gap = rod_gap, jaw_d = rod_jaw_d,
                   tooth_lt = 17, tooth_w = 4.5, pocket_d = 2.8, jaw_a = 19, jaw_c = 24,
                   jaw_t = 3.4, jaw_depth = rod_spigot_insert + 1);
// Joint B: smaller pins and pivot so its tooth (14.9) keeps a 2 mm wall to the clamp window
// and its pocket stays inside the 31 mm insert; the cam (friction only) gets 4.5 mm pins.
function rod_bar_lock_spec(tooth, c, depth) =
    pip_lever_spec(rod_w / 2, rod_bore / 2, rod_bar / 2, pivot_out = tooth ? 2.6 : 3.1,
                   arm = tooth ? 26 : 32, width = 12, pin_r = tooth ? 4 : 4.5, gap = rod_gap,
                   jaw_d = rod_jaw_d, tooth_lt = tooth ? 14.9 : 0, tooth_w = 4.5,
                   pocket_d = 2.8, far_half = rod_lock_far, side_half = rod_lock_wx / 2,
                   jaw_a = 19, jaw_c = c, jaw_t = 3.6, jaw_depth = depth);
function rod_joint_b_spec() = rod_bar_lock_spec(true, 30, rod_bar_insert + 1);
function rod_cam_spec() = rod_bar_lock_spec(false, 40, rod_sleeve_len - rod_cap - rod_bore / 2);
function rod_joint_spec(j) = j == 0 ? rod_joint_a_spec() : rod_joint_b_spec();
rod_lever_side = 90;                         // levers on +Y
rod_n = [0, 1, 0];                           // the lever side's outward normal

// ---- Adjustment mapping -----------------------------------------------------------------
// The sleeve's mouth at a setting, and how far the bar stands out of it (bar-local station of
// the mouth). Deterministic for the scenes, not installer advice.
function rod_sleeve_z(length_mm) = length_mm - rod_eye_reach_t_mm - rod_sleeve_len;
function rod_bar_z0() = rod_mouth_b - rod_bar_insert;          // bar's servo end, installed
function rod_bar_station(length_mm) = rod_sleeve_z(length_mm) - rod_bar_z0();
function rod_throttle_pin_z(length_mm) = rod_sleeve_z(length_mm) + rod_sleeve_len + rod_eye_reach_t_mm;
// Groove ends on the bar (bar-local): the lug sits in it as printed and at every setting.
rod_groove_b0 = rod_lug_u - 3;
rod_groove_b1 = rod_lug_u + rod_lug_len + rod_bar_station(rods_span_max_mm) + rod_catch_travel;

// Accessors for files that `use` this one (they cannot see its variables).
function rod_mouth_z(j) = j == 0 ? rod_mouth_a : rod_mouth_b;
function rod_side_deg() = rod_lever_side;
function rod_crank() = rod_eye_crank_mm;
// How far an eye can rock on its pin before it jams: the 4 mm plate in the post's 4.4 mm slot
// between flange and clip, both taken to reach the plate's 6 mm half-width (conservative; the
// flange is 4.5 in radius). The 0.4 mm bore play alone would allow 5.7 degrees.
function rod_eye_free_tilt_deg() = asin((snap_spigot_len() - rod_eye_plate_t) / rod_eye_plate_w);
function rod_lever_n() = rod_n;
function rod_jaw_deflection() = rod_jaw_d;
function rod_lug_u_mm() = rod_lug_u;
function rod_lug_len_mm() = rod_lug_len;
function rod_groove_ends() = [rod_groove_b0, rod_groove_b1];
function rod_mouth_clearance() = rod_mouth_clear;
function rod_height_lower() = rod_mouth_a + 6;
function rod_height_middle() = rod_mouth_b - (rod_mouth_a - rod_spigot_insert);
function rod_height_capture() = rod_sleeve_len + rod_eye_reach_t_mm + 6;

// Pocket depth below its mouth: the deepest point of a closed tooth's pocket.
function rod_pocket_deepest(s) =
    pip_get(s, "rb") + pip_get(s, "tooth_lt") + pip_get(s, "tooth_w") / 2 + rod_gap;

assert(rod_eye_crank_mm == 16, "The eye crank is a published interface");
assert(abs(rod_throttle_pin_z(rods_span_min_mm) - rods_span_min_mm) < 1e-6
       && abs(rod_throttle_pin_z(rods_span_max_mm) - rods_span_max_mm) < 1e-6
       && abs(rod_throttle_pin_z(rods_nominal_span_mm) - rods_nominal_span_mm) < 1e-6,
       "Every setting must place the throttle pin exactly at its span (940, 1066.8, 1200 mm)");
assert(rod_eye_reach_t_mm >= 6 + 1, "The sleeve must stop >= 6 mm short of the throttle bore");
assert(max(rod_height_lower(), rod_height_middle(), rod_height_capture())
       <= print_part_max_len_mm, "Every rod print must fit the declared print height");
assert(rod_sleeve_z(rods_span_min_mm) - rod_mouth_b >= rod_mouth_clear,
       "At 940 mm the sleeve's mouth must clear socket B");
assert(rod_bar_z0() + rod_bar_len - rod_sleeve_z(rods_span_max_mm) >= rods_min_overlap_mm,
       "The bar must overlap the sleeve by the minimum at the longest setting");
assert(rod_bar_insert - rod_bar_lead - rod_pocket_deepest(rod_joint_b_spec()) >= 2.4,
       "Joint B's pocket must leave >= 2.4 mm of bar beyond it");
assert(rod_spigot_insert - rod_pocket_deepest(rod_joint_a_spec()) >= 3,
       "Joint A's pocket must leave >= 3 mm of spigot beyond it");
assert(rod_groove_b1 + rod_bar_lead + 10 <= rod_bar_len, "The groove must end on the bar");
assert(rod_lug_u + rod_lug_len + rod_catch_travel
       <= rod_bar_z0() + rod_bar_len - rod_sleeve_z(rods_span_max_mm),
       "The lug and its catch travel must stay over the bar at the longest setting");
assert(rod_bar_station(rods_span_min_mm) >= rod_bar_insert,
       "The bar's socket end (pocket) must never enter the sleeve");

// ---- Placement helpers -------------------------------------------------------------------
module rod_at_joint(j) {
    pip_at_lever(rod_joint_spec(j), rod_mouth_z(j), rod_lever_side) children();
}
// The cam's mouth faces -Z (the servo); a flipped frame turns +Y into -Y, hence side -90.
module rod_at_cam(z_mouth) {
    pip_at_lever(rod_cam_spec(), z_mouth, -rod_lever_side, mouth_dir = -1) children();
}
module rod_seat(s) { translate(-pip_get(s, "seat") * rod_n) children(); }
// The lock frames, for files that `use` this one: joint j (rod frame) and the cam (sleeve frame).
module rod_joint_frame(j) { rod_at_joint(j) children(); }
module rod_cam_frame() { rod_at_cam(0) children(); }

// ---- Lower segment ------------------------------------------------------------------------
module rod_servo_body() {
    m = rod_mouth_a;
    eye_x0 = -rod_eye_crank_mm - rod_eye_plate_t / 2;
    difference() {
        union() {
            // The eye's pad at the rod's pitch, the straight plate on the tube, and a bridge
            // hulled between their facing ends only (a hull of the whole pad would bulge
            // under it, onto the pin's flange).
            rod_eye_at_pitch(0) translate([eye_x0, -rod_eye_plate_w / 2, -6])
                cube([rod_eye_plate_t, rod_eye_plate_w, 12]);
            hull() {
                rod_eye_at_pitch(0) translate([eye_x0, -rod_eye_plate_w / 2, 5.99])
                    cube([rod_eye_plate_t, rod_eye_plate_w, 0.01]);
                translate([eye_x0, -rod_eye_plate_w / 2, rod_eye_reach_mm])
                    cube([rod_eye_plate_t, rod_eye_plate_w, 0.01]);
            }
            translate([eye_x0, -rod_eye_plate_w / 2, rod_eye_reach_mm])
                cube([rod_eye_plate_t, rod_eye_plate_w, rod_eye_fuse_len]);
            pip_square(rod_eye_reach_mm, m - rod_boss_len_a, rod_w);
            pip_socket_boss(m, rod_boss_w, rod_boss_len_a, rod_w);
        }
        rod_eye_at_pitch(0) translate([eye_x0 - 1, 0, 0]) rotate([0, 90, 0])
            cylinder(d = rod_eye_bore_d + 2 * rod_gap, h = rod_eye_plate_t + 2, $fn = 48);
        pip_square(rod_eye_reach_mm - 1, m, rod_bore);
        rod_socket_a_cavity(m);
        rod_at_joint(0) { pip_lever_housing_cuts(rod_joint_a_spec()); pip_jaw_cuts(rod_joint_a_spec()); }
    }
    rod_at_joint(0) pip_lever_housing_adds(rod_joint_a_spec());
}

// Socket A: square straight, then 45-degree steps that narrow X first (the spigot's end seats
// on those two ledges) and Y 6.6 mm deeper, so the spigot can move across Y onto the jaw
// without riding up a seat face.
module rod_socket_a_cavity(m) {
    sw = rod_socket_w; bw = rod_bore; st = rod_socket_straight; d = (sw - bw) / 2;
    pip_square(m - st, m + 1, sw);
    hull() { pip_rect(m - st, m - st + 0.01, sw, sw); pip_rect(m - st - d, m - st - d + 0.01, bw, sw); }
    hull() { pip_rect(m - st - d, m - st - d + 0.01, bw, sw); pip_rect(m - st - 2 * d, m - st - 2 * d + 0.01, bw, bw); }
}

// ---- Bar-lock housing (joint B, the cam): rectangular boss at a mouth facing +Z at z = m ---
module rod_bar_boss(m, len) {
    // X across the jaw (rod_lock_wx), Y from the far face (-rod_lock_far) to the lever face,
    // which is the tube's own +Y face; a 45-degree step back to the tube above it. The tube
    // runs on through the boss to the mouth, so the shared +Y face is one exact plane.
    step = (rod_lock_wx - rod_w) / 2;
    translate([-rod_lock_wx / 2, -rod_lock_far, m - len]) cube([rod_lock_wx, rod_lock_far + rod_w / 2, len]);
    hull() {
        translate([-rod_lock_wx / 2, -rod_lock_far, m - len]) cube([rod_lock_wx, rod_lock_far + rod_w / 2, 0.01]);
        pip_square(m - len - step, m - len - step + 0.01, rod_w);
    }
    pip_square(m - len - step, m, rod_w);
}

// ---- Middle segment -----------------------------------------------------------------------
module rod_middle_body() {
    m0 = rod_mouth_a;
    m1 = rod_mouth_b;
    stop = m1 - rod_bar_insert;              // the bar's end (lead chamfer) seats here
    z1 = stop + 1.9 - 0.05;                  // the X ledges' top, 0.05 short of contact
    difference() {
        union() {
            pip_spigot(m0, rod_spigot_w, rod_spigot_insert, rod_spigot_flare, rod_w);
            pip_square(m0 + rod_spigot_flare - 0.01, m1 - rod_boss_len_b, rod_w);
            rod_bar_boss(m1, rod_boss_len_b);
        }
        // Bar stop: two 45-degree ledges on the X walls only, so the bar can move across Y
        // onto the jaw; Y closes 6 mm deeper. Then a 16 mm bore to the spigot.
        pip_square(m0 - rod_spigot_insert - 1, z1 - 9, 16);
        hull() { pip_rect(z1 - 3, z1 + 0.01, 16, rod_bore); pip_rect(z1 - 0.01, z1, rod_bore, rod_bore); }
        hull() { pip_rect(z1 - 9, z1 - 9.01 + 0.02, 16, 16); pip_rect(z1 - 3.01, z1 - 3, 16, rod_bore); }
        pip_square(z1 - 0.01, m1 + 1, rod_bore);
        rod_spigot_pocket();
        rod_at_joint(1) { pip_lever_housing_cuts(rod_joint_b_spec()); pip_jaw_cuts(rod_joint_b_spec()); }
    }
    rod_at_joint(1) pip_lever_housing_adds(rod_joint_b_spec());
}
// Joint A's pocket in the middle's spigot, cut where the spigot lies once seated.
module rod_spigot_pocket() {
    s = rod_joint_a_spec();
    translate(pip_get(s, "seat") * rod_n) rod_at_joint(0) pip_lever_pocket(s);
}

// ---- Bar (bar-local: servo end b = 0 at z = 0, far end at rod_bar_len) ------------------------
module rod_tick(b, len) {
    // A V across the +X flat, 0.4 mm deep.
    translate([rod_bar / 2, -len / 2, b]) rotate([-90, 0, 0])
        linear_extrude(height = len) polygon([[0.1, -0.5], [-0.4, 0], [0.1, 0.5]]);
}
module rod_bar() {
    s = rod_bar;
    L = rod_bar_len;
    difference() {
        intersection() {
            pip_square(0, L, s);
            // 45-degree lead chamfers at both ends.
            pip_square_frustum(-0.01, s - 2 * rod_bar_lead + 0.02, L + 1, s - 2 * rod_bar_lead + 2 * (L + 1));
            pip_square_frustum(-1, s - 2 * rod_bar_lead + 2 * (L + 1), L + 0.01, s - 2 * rod_bar_lead + 0.02);
        }
        // Overtravel groove (-X), closed at both ends, widened on +Y by the cam's seat travel
        // (the closed cam moves the sleeve, and its lug, that far across the bar).
        translate([-s / 2 - 0.5, -rod_groove_w / 2, rod_groove_b0])
            cube([rod_groove_depth + 0.5, rod_groove_w + pip_get(rod_cam_spec(), "seat"),
                  rod_groove_b1 - rod_groove_b0]);
        // Joint B's tooth pocket, cut with the bar seated in socket B.
        translate([0, 0, -rod_bar_z0()]) rod_seat_inv(rod_joint_b_spec()) rod_at_joint(1)
            pip_lever_pocket(rod_joint_b_spec());
        // Scale: a tick every 5 mm of setting at the station read at the sleeve's mouth; each
        // 0.02 mm longer than the one before (no three tick ends share a line).
        for (setting = [rods_span_min_mm:5:rods_span_max_mm])
            rod_tick(rod_bar_station(setting),
                     (setting % 50 == 0 ? 14 : (setting % 10 == 0 ? 9 : 5))
                     + 0.02 * (setting - rods_span_min_mm) / 5);
    }
}
module rod_seat_inv(s) { translate(pip_get(s, "seat") * rod_n) children(); }
// The bar installed (centred in the scene; `seat` presses it into joint B's jaw).
module rod_bar_installed(seat = false) {
    translate(seat ? -pip_get(rod_joint_b_spec(), "seat") * rod_n : [0, 0, 0])
        translate([0, 0, rod_bar_z0()]) rod_bar();
}

// ---- Sleeve (sleeve-local: mouth at z = 0 facing -Z, the throttle eye at the far end) --------
module rod_capture_lug() {
    // Rooted 0.4 mm into the -X wall; 45-degree face toward the mouth (down as printed), flat
    // catch face toward the eye; in the bar's -X groove with the gap all round.
    width = rod_groove_w - 2 * rod_gap;
    depth = rod_groove_depth + rod_gap;
    translate([-rod_bore / 2 - rod_gap, width / 2, rod_lug_u])
        rotate([90, 0, 0]) linear_extrude(height = width)
            polygon([[0, 0], [0, rod_lug_len], [depth, rod_lug_len], [depth, depth]]);
}
module rod_sleeve(lug = true) {
    S = rod_sleeve_len;
    eye_x0 = -rod_eye_crank_mm - rod_eye_plate_t / 2;
    ze = S + rod_eye_reach_t_mm;             // throttle eye bore
    difference() {
        union() {
            // Cam boss at the mouth (mirrored: mouth facing -Z), tube to the eye.
            mirror([0, 0, 1]) rod_bar_boss(0, rod_boss_len_c);
            pip_square(rod_boss_len_c, S, rod_w);
            // Eye plate below the tube (-X), its lower end at 45 degrees as printed; the pad
            // round the bore at the rod's pitch, and a bridge hulled between their facing ends.
            rod_eye_at_pitch(ze) translate([eye_x0, -rod_eye_plate_w / 2, ze - 6])
                cube([rod_eye_plate_t, rod_eye_plate_w, 12]);
            hull() {
                rod_eye_at_pitch(ze) translate([eye_x0, -rod_eye_plate_w / 2, ze - 6])
                    cube([rod_eye_plate_t, rod_eye_plate_w, 0.01]);
                translate([eye_x0, -rod_eye_plate_w / 2, ze - rod_eye_reach_t_mm - 0.01])
                    cube([rod_eye_plate_t, rod_eye_plate_w, 0.01]);
            }
            translate([0, rod_eye_plate_w / 2, 0]) rotate([90, 0, 0])
                linear_extrude(height = rod_eye_plate_w)
                    polygon([[eye_x0, ze - rod_eye_reach_t_mm],
                             [eye_x0 + rod_eye_plate_t, ze - rod_eye_reach_t_mm],
                             [eye_x0 + rod_eye_plate_t, ze - rod_eye_reach_t_mm - rod_eye_fuse_len],
                             [eye_x0, ze - rod_eye_reach_t_mm - rod_eye_fuse_len + rod_eye_plate_t]]);
        }
        rod_eye_at_pitch(ze) translate([eye_x0 - 1, 0, ze]) rotate([0, 90, 0])
            cylinder(d = rod_eye_bore_d + 2 * rod_gap, h = rod_eye_plate_t + 2, $fn = 48);
        // Bore, closed by a 45-degree pyramid and the cap.
        pip_square(-1, S - rod_cap - rod_bore / 2 + 0.01, rod_bore);
        pip_square_frustum(S - rod_cap - rod_bore / 2, rod_bore, S - rod_cap, 0.02);
        rod_at_cam(0) { pip_lever_housing_cuts(rod_cam_spec()); pip_jaw_cuts(rod_cam_spec()); }
        // Index notch for the scale: a V in the +X wall's mouth face.
        translate([rod_bore / 2 - 0.5, 0, 0]) rotate([0, 90, 0]) cylinder(r = 1.2, h = 5, $fn = 4);
    }
    rod_at_cam(0) pip_lever_housing_adds(rod_cam_spec());
    if (lug) rod_capture_lug();
}
// The sleeve at a setting (rod frame). `seat` moves it as the closed cam does: across its side
// play and the jaw's deflection, TOWARD its lever side (the bar is fixed at B).
module rod_sleeve_at(length_mm, seat = false) {
    translate((seat ? pip_get(rod_cam_spec(), "seat") : 0) * rod_n)
        translate([0, 0, rod_sleeve_z(length_mm)]) children();
}
module rod_cam_lever(phi = 0) {
    rod_at_cam(0) rotate([0, phi, 0]) pip_lever(rod_cam_spec());
}

// ---- Joint levers and their teeth (phi: 0 as printed, 90 closed) -------------------------------
module rod_joint_lever(j, phi = 0) {
    rod_at_joint(j) rotate([0, phi, 0]) pip_lever(rod_joint_spec(j));
}
module rod_joint_tooth(j, phi = 90) {
    rod_at_joint(j) rotate([0, phi, 0]) pip_lever_tooth(rod_joint_spec(j));
}
// The part carrying joint j's socket, and the member it locks (centred, installed).
module rod_joint_socket_part(j) {
    if (j == 0) rod_servo_body(); else rod_middle_body();
}
module rod_joint_spigot_part(j) {
    if (j == 0) rod_middle_body(); else rod_bar_installed();
}
module rod_joint_spigot_seated(j) {
    rod_seat(rod_joint_spec(j)) rod_joint_spigot_part(j);
}
// The member's square envelope inside its socket (no pocket), for the tooth probes.
module rod_spigot_envelope(j) {
    m = rod_mouth_z(j);
    if (j == 0) pip_square(m - rod_spigot_insert, m, rod_spigot_w);
    else pip_square(m - rod_bar_insert + rod_bar_lead, m, rod_bar);
}
// Joint j's jaw (free or bent) and its pads, and the cam's, at their housings.
module rod_joint_jaw(j, closed = false) { rod_at_joint(j) pip_jaw_tongues(rod_joint_spec(j), closed); }
module rod_joint_jaw_pads(j) { rod_at_joint(j) pip_jaw_pads(rod_joint_spec(j)); }
module rod_cam_jaw(closed = false) { rod_at_cam(0) pip_jaw_tongues(rod_cam_spec(), closed); }
module rod_cam_jaw_pads() { rod_at_cam(0) pip_jaw_pads(rod_cam_spec()); }

// ---- The moving end and the fixed chain ---------------------------------------------------------
// Drawn CENTRED: the side play and jaw deflection a closed lever takes up (1.6 mm at the bar,
// 1.8 mm at joint A) are left out of the scene, so both eyes stay on their pins; a closed lever
// therefore overlaps its centred member in the drawing. The probes use the seated poses.
module rod_moving_end(length_mm) {
    rod_sleeve_at(length_mm) { rod_sleeve(); rod_cam_lever(90); }
}
module rod_fixed_chain() {
    rod_servo_body();
    rod_joint_lever(0, 90);
    rod_middle_body();
    rod_joint_lever(1, 90);
    rod_bar_installed();
}

// ---- Print poses -----------------------------------------------------------------------------
// Rod frame to a mouth-down print: z_print = mouth - z_rod (a rotation, not a mirror).
module rod_print_down(mouth) {
    translate([0, 0, mouth]) rotate([180, 0, 0]) children();
}
module rod_slab(z0, z1) {
    translate([-100, -100, z0]) cube([200, 200, z1 - z0]);
}

// ---- Public assembly and printable selectors -------------------------------------------------
rod_part = "assembly";
rod_len = 1066.8;   // illustrative default within the requested 940-1200 mm range

echo(str("throttle rod locks [k N/mm, N@1.0, N@1.2, eps@1.2, eps@1.7 peak, lobe mm^2, pads mm^2]: A=",
         pip_lock_summary(rod_joint_a_spec()), " B=", pip_lock_summary(rod_joint_b_spec()),
         " cam=", pip_lock_summary(rod_cam_spec()), " heights=", [rod_height_lower(),
         rod_height_middle(), rod_height_capture()], " overlap@1200=",
         rod_bar_z0() + rod_bar_len - rod_sleeve_z(rods_span_max_mm)));

module throttle_pushrod(part = rod_part, length_mm = rod_len) {
    assert(length_mm >= rods_span_min_mm && length_mm <= rods_span_max_mm,
           "Illustrative rod setting must lie within the requested 940-1200 mm range");
    if (part == "assembly") {
        translate([rod_eye_crank_mm, 0, 0]) {
            rod_fixed_chain();
            rod_moving_end(length_mm);
        }
    } else if (part == "throttle_end") {
        // The moving end (sleeve, closed cam lever) in rod-local coordinates; linkage probes.
        translate([rod_eye_crank_mm, 0, 0]) rod_moving_end(length_mm);
    } else if (part == "servo_eye") {
        // The servo section with its closed joint lever, rod-local.
        translate([rod_eye_crank_mm, 0, 0]) {
            rod_servo_body();
            rod_joint_lever(0, 90);
        }
    } else if (part == "segment_lower") {
        rod_print_down(rod_mouth_a) {
            rod_servo_body();
            rod_joint_lever(0, 0);
        }
    } else if (part == "segment_middle") {
        rod_print_down(rod_mouth_b) {
            rod_middle_body();
            rod_joint_lever(1, 0);
        }
    } else if (part == "capture_assembly") {
        // Sleeve-local is already mouth-down: sleeve, bar (servo end flush at the mouth) and
        // the open cam lever on the bed, the throttle eye on top.
        rod_sleeve();
        rod_bar();
        rod_cam_lever(0);
    } else if (part == "cam_coupon") {
        // Bench coupon: the real cam boss, jaw and lever on a 72 mm sleeve slice, with a plain
        // square bar stub inside (closed cam, pull >= 185 N).
        intersection() {
            rod_sleeve(lug = false);
            rod_slab(-1, 72);
        }
        pip_square(0, 72, rod_bar);
        rod_cam_lever(0);
    } else if (part == "joint_coupon") {
        // Bench coupon: the real servo-section socket boss, jaw and lever (60 mm slice).
        rod_print_down(rod_mouth_a) {
            intersection() {
                rod_servo_body();
                rod_slab(rod_mouth_a - 60, rod_mouth_a + 1);
            }
            rod_joint_lever(0, 0);
        }
    } else if (part == "joint_coupon_spigot") {
        // Mating spigot slice of the middle section (spigot, flare and 14 mm of tube).
        m = rod_mouth_a;
        rod_print_down(m + 16)
            intersection() {
                rod_middle_body();
                rod_slab(m - rod_spigot_insert - 1, m + 16);
            }
    } else if (part == "bar_joint_coupon") {
        // Bench coupon: the middle's bar socket B, its jaw, the bar stop and lever (70 mm slice).
        rod_print_down(rod_mouth_b) {
            intersection() {
                rod_middle_body();
                rod_slab(rod_mouth_b - 70, rod_mouth_b + 1);
            }
            rod_joint_lever(1, 0);
        }
    } else if (part == "bar_joint_coupon_bar") {
        // The bar's socket end with joint B's pocket (60 mm), upright, socket end up.
        translate([0, 0, 60]) rotate([180, 0, 0])
            intersection() {
                rod_bar();
                rod_slab(-1, 60);
            }
    } else if (part == "gauge") {
        // Sliding-fit coupon: a plate with a closed square passage.
        linear_extrude(height = 14)
            difference() {
                translate([-20, -12]) square([40, 24]);
                square([rod_bar, rod_bar], center = true);
            }
    } else {
        assert(false, str("unknown pushrod part: ", part));
    }
}

throttle_pushrod(rod_part);
