// Fixed-fit, tool-less square-post collar. PETG, bed-down, mm.
// Print frame_print (front/saddle half) and mechanisms_print (rear/snap half).
part = "frame_print";
coupon = false; // mount_interface.scad: full-size box saddle
include <mount_interface.scad>
$fn = 48;

post_side_mm = 3.75 * 25.4; // owner-specified dimension across flats
fit_per_face_mm = 0.80; // adds 1 mm across flats to the former 95.85 mm opening
probe_post_side_mm = post_side_mm;
wall_mm = 12;
height_mm = 30;
seam_mm = 0.5;
inner = post_side_mm / 2 + fit_per_face_mm;
outer = inner + wall_mm;
box_rear_clearance_mm = 38; // space for the deeper hanger and solid backing
pm_box_back_y = -outer - box_rear_clearance_mm;
snap_root_y = 29;
snap_release_deg = 5;
snap_inner_x = outer + 12;
snap_outer_x = snap_inner_x + 2.8;
rail_x = outer - 0.7; // put the pull-off shoulders farther inside the jaw
rail_head_half_mm = 6.5;
rail_clear_mm = 0.5;
rail_floor_mm = 4;
rail_seat_gap_mm = 0.5;
lug_bottom_mm = 15.5;
lug_top_mm = 19;

module collar_shell(front) linear_extrude(height_mm) difference() {
    translate([-outer, front ? -outer : seam_mm]) square([2 * outer, front ? outer : outer - seam_mm]);
    translate([-inner, front ? -inner : seam_mm - 1])
        square([2 * inner, inner + 1 - (front ? 0 : seam_mm)]);
}

module rail_profile() translate([rail_x, 0]) polygon([
    [-3.5, 4], [3.5, 4], [3.5, -0.5],
    [rail_head_half_mm, -6], [rail_head_half_mm, -9],
    [-rail_head_half_mm, -9], [-rail_head_half_mm, -6], [-3.5, -0.5]
]);

module rail_socket() translate([0, 0, rail_floor_mm])
    linear_extrude(height_mm) offset(delta = rail_clear_mm) rail_profile();

module rail_key() intersection() {
    linear_extrude(height_mm) rail_profile();
    // The bed-down lead-in grows at 45° from the rear jaw. A flat toe
    // bottoms against the socket floor before the latched halves can slide down.
    translate([rail_x - 7, 0, 0]) rotate([90, 0, 90]) linear_extrude(14)
        polygon([[-1, rail_floor_mm + rail_seat_gap_mm], [5, rail_floor_mm + rail_seat_gap_mm],
                 [5, height_mm + 1], [-10, height_mm + 1],
                 [-10, rail_floor_mm + rail_seat_gap_mm + 9]]);
}

module snap_keeper() {
    // End posts support the underside of the square locking ledge.
    for (y = [-12, -3.5])
        translate([outer + 8.5, y, 0]) cube([3.2, 1.5, lug_top_mm]);
    translate([outer + 8.5, -12, lug_bottom_mm])
        cube([3.2, 10, lug_top_mm - lug_bottom_mm]);
}

module rear_snap(angle = 0) {
    // The latch stops vertical withdrawal; the dovetails take transverse load.
    translate([outer - 1, snap_root_y, 0])
        cube([snap_outer_x - outer + 1, 6, height_mm]);
    translate([snap_inner_x, snap_root_y, 0]) rotate([0, 0, angle])
        translate([-snap_inner_x, -snap_root_y, 0]) union() {
            translate([snap_inner_x, -10, 0])
                cube([snap_outer_x - snap_inner_x, snap_root_y + 11, height_mm]);
            // 45° lower cam opens the tab during insertion; the flat top
            // catches the ledge without wedging the tab open under lift.
            hull() {
                translate([snap_inner_x - 0.1, -9, lug_bottom_mm - 3.1])
                    cube([0.5, 4, 0.1]);
                translate([outer + 9.5, -9, lug_bottom_mm - 0.6])
                    cube([2.9, 4, 0.1]);
            }
        }
}

module front_body() {
    difference() {
        union() {
            collar_shell(true);
            for (s = [-1, 1]) scale([s, 1, 1]) {
                translate([outer - 8, -14, 0]) cube([17, 14, height_mm]);
                snap_keeper();
            }
        }
        for (s = [-1, 1]) scale([s, 1, 1]) rail_socket();
    }
    // Back the saddle across its rear wall, without moving its contact faces.
    bridge_h = rw_top + sd_tf;
    pad_v = v_rw0 + 0.6;
    translate([-sd_w / 2, pm_box_back_y + pad_v, 0])
        cube([sd_w, v_back + 1 - pad_v, bridge_h]);
    // Spread the load into nearly the full front jaw. The flare starts behind
    // the saddle; the outside lanes still clear the rear antenna posts.
    jaw_half_w = outer - 3;
    hull() {
        translate([-sd_w / 2, pm_box_back_y + v_back + 0.2, 0])
            cube([sd_w, 0.6, bridge_h]);
        translate([-jaw_half_w, -outer, 0])
            cube([2 * jaw_half_w, 4, bridge_h + sd_bridge_rise]);
    }
}

// Saddle coordinates: back of the box at y=0, underside at z=0.
module post_saddle_pose() translate([0, pm_box_back_y, sd_tf]) children();

module post_front() {
    front_body();
    post_saddle_pose() saddle();
}

module post_rear(angle = 0) {
    collar_shell(false);
    for (s = [-1, 1]) scale([s, 1, 1]) {
        translate([outer - 8, seam_mm, 0]) cube([17, 12, height_mm]);
        rear_snap(angle);
        rail_key();
    }
}

module post_gauge(size = post_side_mm) translate([-size / 2, -size / 2, -1])
    cube([size, size, height_mm + 2]);

module post_box_pose(box_depth_mm) post_saddle_pose()
    translate([0, -box_depth_mm, 0]) children();

module saddle_keepout_probe() intersection() {
    union() { post_front(); post_rear(); }
    post_saddle_pose() union() {
        span = 4 * (outer + sd_arm_len);
        e = 0.01; // nominal on-plane contact is allowed
        translate([-span, -span, rw_top + e])
            cube([2 * span, span + ko_drop_v, span]); // rule 1: box drop path
        translate([-ko_drain_x, 0, -sd_tf - 25])
            cube([2 * ko_drain_x, ko_drain_v, 25 - e]); // rule 4: drain and finger access
        for (s = [-1, 1]) scale([s, 1, 1])
            translate([sd_w / 2 + e, -span, -span])
                cube([span, span - e, 2 * span]); // rule 5: beside the box
    }
}

module post_mount_rigid_seat() {
    // During a drop the hanger intentionally flexes the saddle leaf. Only
    // the rigid saddle and clamp must stay clear.
    front_body();
    post_saddle_pose() saddle(leaf = false);
    post_rear();
}

module post_mount_drop_region() {
    // The box only moves up from its seat. Ahead of its back wall all saddle
    // material is below its floor; above the rigid mount nothing can hit.
    half_w = max(sd_w / 2, snap_outer_x) + 0.02;
    top = max(height_mm, sd_tf + rw_top + sd_bridge_rise);
    post_saddle_pose() translate([-half_w, -0.02, -sd_tf])
        cube([2 * half_w, 4 * outer, top + 0.02]);
}


if (part == "frame_print") post_front();
else if (part == "mechanisms_print") post_rear();
else if (part == "assembly") {
    color("SteelBlue") post_front();
    color("Orange") post_rear();
    color("BurlyWood", 0.65) translate([-post_side_mm / 2, -post_side_mm / 2, -12])
        cube([post_side_mm, post_side_mm, height_mm + 54]);
}
else if (part == "pole_probe") intersection() {
    union() { post_front(); post_rear(); }
    post_gauge(probe_post_side_mm);
}
else if (part == "seam_probe") intersection() { post_front(); post_rear(); }
else if (part == "hold_probe") intersection() {
    post_front();
    // Test the rails alone, not the snap tabs or either jaw.
    translate([0, 1.5, 0])
        for (s = [-1, 1]) scale([s, 1, 1]) rail_key();
}
else if (part == "rail_wall_probe") difference() {
    // Require 2.5 mm of actual material alongside the socket's widest cut.
    // Start just outside the offset face to avoid a coincident CSG surface.
    for (s = [-1, 1]) scale([s, 1, 1])
        translate([rail_x + rail_head_half_mm + rail_clear_mm + 0.02,
                   -8.8, rail_floor_mm + 0.1])
            cube([2.5, 2, height_mm - rail_floor_mm - 0.2]);
    post_front();
}
else if (part == "lift_hold_probe") intersection() {
    post_front();
    translate([0, 0, 1.2]) post_rear();
}
else if (part == "seat_stop_probe") intersection() {
    post_front();
    translate([0, 0, -1]) post_rear(snap_release_deg);
}
else if (part == "release_probe") intersection() {
    post_front();
    minkowski() {
        post_rear(snap_release_deg);
        translate([-0.001, -0.001, 0]) cube([0.002, 0.002, height_mm + 1]);
    }
}
else if (part == "saddle_probe") difference() {
    // No missing saddle material or collar geometry in the saddle's service space.
    union() {
        difference() {
            intersection() {
                post_front();
                translate([-outer - 1, pm_box_back_y - sd_arm_len - 1, -1])
                    cube([2 * outer + 2, v_back + sd_arm_len + 0.39,
                          max(height_mm, sd_tf + rw_top + sd_bridge_rise) + 2]);
            }
            post_saddle_pose() saddle();
        }
        difference() {
            post_saddle_pose() saddle();
            post_front();
        }
    }
}
else if (part == "saddle_keepout_probe") saddle_keepout_probe();
else assert(false, str("Unknown post mount part: ", part));
