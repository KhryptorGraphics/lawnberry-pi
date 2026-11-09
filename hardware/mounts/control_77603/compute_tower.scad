// Compute tower: the Libre Alta stack under the Pi 5 stack, held by TWO prints and no
// purchased fastener, standing on the chassis (chassis.scad) on its pedestals.
//
//   RACK: a shelf with four solid bosses at the Pi hole pattern (the Alta's is the same,
//   published), a back wall behind the microSD end and two posts beside the boards' front
//   corners. The stack is ANCHORED at its base: the owner's kit M2.5 M-F standoffs screw to
//   each other through every board as before, and the bottom set goes male-end down through
//   the Alta's holes into a pilot in each boss. Nothing presses on the stack from above, so
//   its (ESTIMATE) height needs no adjustment: no flexure tabs, no ratchet. Each boss has a
//   45-degree root fillet; each post and the back wall have root gussets.
//   CAP (one print): the old clamp's ladder frame, now FIXED: its finger bands rest on the
//   post tops and its back crossbar on the back wall; four fingers (two on the posts, two on
//   the back wall) snap under ONE catch tooth each. It carries the INA3221 cradle and the SMA
//   service clip exactly where the clamp carried them at nominal travel, so every RF route,
//   joint and lid cable keeps its body position. Release: spread the two post fingers, pull
//   the two back fingers forward, lift.
//
// Frame (kept from the cleat frame it was designed in): back wall front face at
// y = cr_plate_front, board v along +x (ctw_v0_x at v = 0), board u along -y (ctw_u0_y at
// u = 0), shelf top at z = 0. ctw_to_body() turns it about Z into the body: board u -> body
// +X, board v -> body +Y.
//
// Printability: RACK prints upright on its shelf (labels on the back wall's outer face); CAP
// prints upside down (frame top on the bed, fingers up). Catch faces are short horizontal
// overhangs (1.2/1.6); every other overhang is 45 degrees.
include <cleat_carrier.scad>

function ctw_z_st() = -ctw_root_above_shelf;           // shelf top, local z
function ctw_z_sb() = ctw_z_st() - ctw_shelf_t;
function ctw_x0() = ctw_v0_x - ctw_post_gap - ctw_post_t;   // rack -v extreme (post face)
function ctw_x1() = ctw_v0_x + hatp_pcb[1] + ctw_post_gap + ctw_post_t;
ctw_stack_gap = 0.1;          // nominal: boards 0.1 above the bosses (probes push them down)
// Accessors for files that `use` this one (variables are not shared by `use`).
function ctw_stack_gap_mm() = ctw_stack_gap;
// Body-coordinate locks: every board, RF lead route, the patch, the INA3221 cradle and the SMA
// clip are placed in body coordinates from these; the redesign keeps them bit-identical.
assert(ctw_shelf_z() == 29 && ctw_tx == -46 && ctw_ty == -6.6, "Tower moved in the body");
assert(abs(ctw_shelf_z() + ctw_stack_gap + ctw_clamp_bot(0) + ctw_clamp_t - 124.7) < 1e-6,
       "Cap frame top (Zc) moved off 124.7: the SMA clip, INA cradle and RF routes depend on it");

// Board frame -> cleat local. w is absolute local z.
module ctw_at_board(w = 0) {
    multmatrix([[0, 1, 0, ctw_v0_x], [-1, 0, 0, ctw_u0_y], [0, 0, 1, w], [0, 0, 0, 1]]) children();
}
function ctw_xy(u, v) = [ctw_v0_x + v, ctw_u0_y - u];
// Board-bottom z of each level (local), with the nominal stack gap.
function ctw_level_w(level) =
    ctw_z_st() + ctw_stack_gap + (
        level == "alta" ? ctw_alta_bot() :
        level == "hra" ? ctw_hra_bot() :
        level == "pi" ? ctw_pi_bot() :
        level == "ai" ? ctw_ai_bot() :
        level == "lc" ? ctw_lc_bot() :
        level == "hrp" ? ctw_hrp_bot() : 0);
// Cap frame underside (local z). dz is kept for the accessors' old signature; the cap is fixed.
function ctw_clamp_z(dz = 0) = ctw_z_st() + ctw_stack_gap + ctw_clamp_bot(dz);
// The single catch tooth: its underside 0.3 above the finger tooth's catch face (seated cap).
function ctw_catch_z() = ctw_clamp_z(0) - ctw_finger_tooth + 0.3;
// Local frame -> body: +90 degrees about Z (board u -> body +X, v -> body +Y).
module ctw_to_body(dx = 0, dz = 0) {
    multmatrix([[0, -1, 0, ctw_tx + ctw_u0_y + dx], [1, 0, 0, ctw_ty - ctw_v0_x],
                [0, 0, 1, ctw_shelf_z() + dz], [0, 0, 0, 1]]) children();
}
// Board (u, v, w) -> body point, w above the shelf top.
function ctw_body(u, v, w = 0) = [ctw_tx + u, ctw_ty + v, ctw_shelf_z() + w];

// ---- Rack --------------------------------------------------------------------------------
module ctw_shelf() {
    u1 = ctw_shelf_u[1];
    // 0.5 wider than the posts' outer faces so no shelf face is coplanar with a post face.
    v0 = -ctw_post_gap - ctw_post_t - 0.5;
    v1 = hatp_pcb[1] + ctw_post_gap + ctw_post_t + 0.5;
    ctw_at_board(ctw_z_sb()) difference() {
        union() {
            box3([ctw_shelf_u[0] - 0.01, v0, 0], [u1, v1, ctw_shelf_t]);
            // Toe past the back wall: its end face is the lock catch (chassis.scad).
            box3([ctw_toe_u, v0, 0], [ctw_shelf_u[0], ctw_toe_v_max, ctw_shelf_t]);
        }
        // Airflow / wiring window.
        box3([ctw_window[0][0], ctw_window[0][1], -1], [ctw_window[1][0], ctw_window[1][1], ctw_shelf_t + 1]);
        // Keyholes over the chassis mushroom studs: the tower is lowered 6 mm -u of its seat
        // (entry over the head), then slid +u; the floor under each pocket is ctw_floor_t.
        for (st = ctw_studs) {
            hull() for (du = [0, ctw_slide]) translate([st[0] + du, st[1], -1])
                cylinder(d = ctw_key_w, h = ctw_shelf_t + 2);
            translate([st[0] + ctw_slide, st[1], -1]) cylinder(d = ctw_key_pocket_d, h = ctw_shelf_t + 2);
            hull() for (du = [0, ctw_slide]) translate([st[0] + du, st[1], ctw_floor_t])
                cylinder(d = ctw_key_pocket_d, h = ctw_shelf_t);
        }
    }
    // Solid bosses (45-degree root fillet) with the standoff-thread pilot.
    for (h = alta_holes) ctw_at_board(ctw_z_st()) translate([h[0], h[1], 0]) difference() {
        union() {
            translate([0, 0, -0.01]) cylinder(d = ctw_boss_od, h = ctw_boss_h + 0.01, $fn = 32);
            translate([0, 0, -0.5]) cylinder(d1 = ctw_boss_root_d + 1, d2 = ctw_boss_od,
                                             h = (ctw_boss_root_d - ctw_boss_od) / 2 + 0.5, $fn = 32);
        }
        translate([0, 0, ctw_boss_h - ctw_pilot_h]) cylinder(d = ctw_pilot_d, h = ctw_pilot_h + 1, $fn = 20);
        translate([0, 0, ctw_boss_h - 0.4]) cylinder(d1 = ctw_pilot_d, d2 = ctw_pilot_d + 0.8, h = 0.41, $fn = 20);
    }
}

// The catch tooth as a 2D profile (outward n, z): flat underside at z, 45 degrees above, so the
// finger's tooth passes it going down and catches under it going up.
module ctw_catch_2d() { polygon([[-0.01, ctw_catch_z()], [rt_h, ctw_catch_z()], [-0.01, ctw_catch_z() + rt_h + 0.01]]); }

// Root gusset under a post or wall face: a 45-degree triangle (n out from the face, z up).
// It overlaps 0.5 into the face and the shelf (a 0.01 overlap left sliver triangles).
module ctw_gusset_2d(g) { polygon([[-0.5, ctw_z_st() - 0.5], [g + 0.5, ctw_z_st() - 0.5], [-0.5, ctw_z_st() + g + 0.5]]); }
ctw_gusset = 3;

module ctw_posts() {
    yp0 = ctw_u0_y - (ctw_post_u[1] - 0.5);   // stops 0.5 short of the shelf front face
    yp1 = ctw_u0_y - ctw_post_u[0];
    z_top = ctw_z_st() + ctw_stack_gap + ctw_post_top();
    // -x post: profile in (x, z), catch tooth on the outer (-x) face.
    xz_prism(yp0, yp1) union() {
        translate([ctw_x0(), ctw_z_st() - 0.01]) square([ctw_post_t, z_top - ctw_z_st() + 0.01]);
        translate([ctw_x0(), 0]) mirror([1, 0]) ctw_catch_2d();
    }
    xz_prism(yp0, yp1) union() {
        translate([ctw_x1() - ctw_post_t, ctw_z_st() - 0.01]) square([ctw_post_t, z_top - ctw_z_st() + 0.01]);
        translate([ctw_x1(), 0]) ctw_catch_2d();
    }
    // Root gussets on each post's -u face (over the shelf; the outer faces stand at its edge).
    for (x = [ctw_x0(), ctw_x1() - ctw_post_t])
        yz_prism(x + 0.3, x + ctw_post_t - 0.3) translate([yp1, 0]) ctw_gusset_2d(ctw_gusset);   // ends off the post faces
}

// Back catch strips: a backing strip proud of the wall by ctw_back_proud with its tooth,
// extruded along x as one profile; the strip's back is buried 0.5 in the wall.
ctw_back_proud = 0.3;
function ctw_back_face() = cr_plate_front - ctw_back_proud;
module ctw_back_catches() {
    for (r = ctw_back_finger_x)
        yz_prism(r[0] + 0.5, r[1] - 0.5) union() {
            translate([ctw_back_face(), ctw_catch_z() - 3]) square([ctw_back_proud + 0.5, 3 + rt_h + 3]);
            translate([ctw_back_face(), 0]) mirror([1, 0]) ctw_catch_2d();
        }
}

// Back wall behind the microSD end (u -11 .. -8), up to the cap's back crossbar; root gusset on
// its outer face, labels on that face.
function ctw_back_top() = ctw_z_st() + ctw_stack_gap + ctw_post_top();
module ctw_back_wall() {
    box3([ctw_x0(), cr_plate_front, ctw_z_sb()], [ctw_x1(), cr_plate_back, ctw_back_top()]);
    // Root gusset on its outer face, over the toe only (the toe is notched past v 46).
    yz_prism(ctw_x0() + 0.5, ctw_v0_x + ctw_toe_v_max - 0.5) translate([cr_plate_back, 0]) ctw_gusset_2d(ctw_gusset);
}
// Embossed on the back wall's outer (-u, body -X) face, readable from the -X side.
tower_label_lines = ["ALTA + PI 5 STACK", "RJ45 END -->", "M2.5 KIT STANDOFFS"];
module tower_labels() {
    for (i = [0 : len(tower_label_lines) - 1])
        translate([(ctw_x0() + ctw_x1()) / 2, cr_plate_back - 0.01, ctw_z_st() + 52 - 9 * i])
            rotate([90, 0, 180]) linear_extrude(height = sig_label_t + 0.01) label_2d(tower_label_lines[i], 4.2);
}
module tower_rack() {
    ctw_back_wall();
    ctw_shelf();
    ctw_posts();
    ctw_back_catches();
}

// ---- Cap ---------------------------------------------------------------------------------
ctw_bar_w = 7;
ctw_back_u = [-10.8, 1];      // back crossbar: on the back wall (u -11 .. -8; 0.2 short of its
                              // outer face, off the (-62, 52) bolt column), to the old bar
ctw_front_u = ctw_post_u;
function ctw_finger_v() = [
    -ctw_post_gap - ctw_post_t - 0.4 - rt_tooth_out - rt_finger_t,     // -side body start
    hatp_pcb[1] + ctw_post_gap + ctw_post_t + 0.4 + rt_tooth_out];     // +side body start
function ctw_back_finger_y() =
    [ctw_back_face() - 0.4 - rt_tooth_out - rt_finger_t, ctw_back_face() - 0.4 - rt_tooth_out];

module tower_cap() {
    zc = ctw_clamp_z(0);
    zf = zc - ctw_finger_tooth;
    fv = ctw_finger_v();
    ctw_at_board(zc) {
        // Ladder frame: two long bars over the hole rows, back and front crossbars.
        for (v = [0, hatp_pcb[1] - ctw_bar_w])
            box3([ctw_back_u[1] - 0.01, v, 0], [ctw_front_u[1], v + ctw_bar_w, ctw_clamp_t]);
        // Back crossbar, as wide as the back wall so it lands on the wall top.
        box3([ctw_back_u[0], ctw_x0() - ctw_v0_x + 0.5, 0], [ctw_back_u[1], ctw_x1() - ctw_v0_x - 0.5, ctw_clamp_t]);
        // Front crossbar over the posts; it reaches out to the post fingers only across the
        // finger band (the bands rest on the post tops), so nothing passes the shelf edges.
        box3([ctw_front_u[0], 0, 0], [ctw_front_u[1], hatp_pcb[1], ctw_clamp_t]);
        box3([ctw_post_u[0] + 2, fv[0], 0], [ctw_post_u[1] - 2, fv[1] + rt_finger_t, ctw_clamp_t]);
    }
    // Post fingers (flex in v), one tooth each toward the posts; 45-degree root fillets.
    ctw_at_board(0) for (s = [0, 1]) {
        v0 = fv[s];
        translate([ctw_post_u[0] + 2, 0, 0]) rotate([90, 0, 90])
            linear_extrude(height = ctw_post_u[1] - ctw_post_u[0] - 4) union() {
                translate([v0, zc - ctw_finger_len]) square([rt_finger_t, ctw_finger_len + 0.01]);
                // Tooth toward the post, and a 1 mm 45-degree root fillet on the post side
                // (under the band; 1 mm off the post's outer face).
                if (s == 0) {
                    polygon([[v0 + rt_finger_t - 0.01, zf], [v0 + rt_finger_t + rt_tooth_out, zf],
                             [v0 + rt_finger_t - 0.01, zf - rt_tooth_out]]);
                    polygon([[v0 + rt_finger_t - 0.01, zc + 0.01], [v0 + rt_finger_t + 1, zc + 0.01],
                             [v0 + rt_finger_t - 0.01, zc - 1]]);
                } else {
                    polygon([[v0 + 0.01, zf], [v0 - rt_tooth_out, zf], [v0 + 0.01, zf - rt_tooth_out]]);
                    polygon([[v0 + 0.01, zc + 0.01], [v0 - 1, zc + 0.01], [v0 + 0.01, zc - 1]]);
                }
            }
    }
    // Back fingers (flex in y), one tooth each toward the back catch strips; each rises 3 mm
    // into the back crossbar.
    by = ctw_back_finger_y();
    for (r = ctw_back_finger_x)
        yz_prism(r[0], r[1]) union() {
            translate([by[0], zc - ctw_finger_len]) square([rt_finger_t, ctw_finger_len + 3]);
            polygon([[by[1] - 0.01, zf], [by[1] + rt_tooth_out, zf], [by[1] - 0.01, zf - rt_tooth_out]]);
        }
}
// Engraved on the cap's top face (the bed face) over the back crossbar: points at the INA3221.
module cap_labels() {
    ctw_at_board(ctw_clamp_z(0) + ctw_clamp_t - 0.5)
        translate([(ctw_back_u[0] + ctw_back_u[1]) / 2, hatp_pcb[1] / 2, 0]) rotate([0, 0, 90])
            linear_extrude(height = 1) label_2d("CAP: INA3221 0X40", 4.5);
}

// Accessors for ina_holder.scad and sma_clip.scad (both snap onto this frame): the frame's top
// face (local z above the shelf top) and the front crossbar's u span.
function ctw_clamp_top_w(dz = 0) = ctw_clamp_z(dz) + ctw_clamp_t;
function ctw_front_bar_u() = ctw_front_u;

// ---- Print poses -------------------------------------------------------------------------
module tower_rack_print() { translate([0, 0, -ctw_z_sb()]) { tower_rack(); tower_labels(); } }
module tower_cap_print() {
    zc = ctw_clamp_z(0);
    translate([0, 0, zc + ctw_clamp_t]) rotate([180, 0, 0]) difference() { tower_cap(); cap_labels(); }
}
