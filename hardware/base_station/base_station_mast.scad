// Tool-free GNSS mast: hinge-side structural dock, rear cable outlet at the existing SMA-F port.
// Process: PETG, 0.4 mm nozzle, 0.2 mm layers; strengthened 40 x 40 x 4 mm tube interface.
// 40 mm-radius 90-degree elbow and integrated hinge-face carrier shorten and brace the load path.
// Two front-hinge lugs embed through the enclosure wall/floor; the rear spigot is cable-only.
// No load, wind, fatigue, snap-retention, cable-seal, or antenna-footprint rating is claimed.

mast_segment_len_mm = 381;        // 15 in overall STL length, exactly 381 mm
mast_tube_w_mm = 40;              // stronger square-hollow section at user's request
mast_tube_wall_mm = 4;
mast_tube_bore_mm = mast_tube_w_mm - 2 * mast_tube_wall_mm;
mast_spigot_w_mm = mast_tube_bore_mm - 0.8; // 0.4 mm clearance per face
mast_spigot_wall_mm = 2.4;
mast_spigot_len_mm = 30.2;
mast_snap_leaf_t_mm = 1.2;
mast_snap_leaf_w_mm = 5;
mast_snap_leaf_len_mm = 20;
mast_snap_tooth_mm = 0.8;
mast_snap_root_overlap_mm = 0.8; // Two nozzle widths embed snap ramps into their leaves.
mast_snap_tooth_z_mm = 20;
mast_socket_window_w_mm = 6;
mast_socket_window_h_mm = 4;
mast_top_cap_w_mm = mast_tube_w_mm + 10;
mast_top_cap_t_mm = 8;             // thickened flat antenna plate
mast_top_taper_h_mm = 5;
mast_top_cable_d_mm = 6;
mast_top_cable_offset_mm = mast_top_cap_w_mm / 2 - 5; // 20 mm off centre on the 50 mm cap.
mast_root_cable_d_mm = 12;
mast_bend_offset_mm = 40;          // centreline radius for the 90-degree elbow
mast_elbow_outer_w_mm = mast_tube_w_mm + 12; // reinforced elbow shoulders and bend
mast_carrier_x_mm = -70;
mast_carrier_z_mm = -25;
mast_root_y_mm = ib(port_rtk)[1];   // rear cable outlet; not a structural dock
mast_box_lug_w_mm = 12;             // width across the front wall
mast_box_lug_exposed_mm = 6;
mast_box_lug_embed_mm = t_w;        // embed through the full 3.5 mm front wall
mast_box_lug_out_mm = mast_box_lug_exposed_mm + mast_box_lug_embed_mm;
mast_box_lug_h_mm = 6;
mast_box_lug_x_mm = [-85, -40];     // 45 mm anchor span
mast_box_lug_y_mm = -mast_box_lug_exposed_mm; // front/hinge face; y=0 is outside
mast_box_lug_z_bases_mm = [0];
mast_dock_clear_mm = 0.4;
mast_dock_slot_w_mm = mast_box_lug_w_mm + 2 * mast_dock_clear_mm;
mast_dock_slot_y_mm = mast_box_lug_exposed_mm + 2 * mast_dock_clear_mm;
mast_dock_slot_h_mm = mast_box_lug_h_mm + 2 * mast_dock_clear_mm;
mast_dock_outer_w_mm = 20;
mast_dock_outer_h_mm = 20;
mast_dock_outer_depth_mm = 28;     // carrier forms the installed lid stop near 130 degrees
mast_dock_outer_y_min_mm = 3 - mast_dock_outer_depth_mm;
mast_dock_leaf_len_mm = -3 - mast_dock_outer_y_min_mm;
mast_carrier_beam_w_mm = 12;
mast_carrier_beam_h_mm = 12;
mast_carrier_socket_arm_gap_mm = 0.6;
mast_carrier_collar_w_mm = mast_tube_w_mm + 10;
mast_carrier_collar_bore_mm = mast_tube_w_mm - 2; // 1 mm fused overlap into the tube wall
mast_carrier_collar_depth_mm = 12;
mast_carrier_support_y_mm = -mast_box_lug_exposed_mm / 2;
mast_hinge_station_mm = mast_root_y_mm - mast_carrier_support_y_mm;
mast_carrier_lug_centres = [
    for (x = mast_box_lug_x_mm)
        [x - mast_carrier_x_mm,
         mast_box_lug_h_mm / 2 - mast_carrier_z_mm, mast_hinge_station_mm]
];
mast_carrier_arm_root_x_mm = 18;
mast_carrier_arm_root_y_mm = 18;
mast_carrier_arm_socket_y_mm = mast_carrier_lug_centres[0][1]
    - mast_dock_slot_h_mm / 2 - mast_carrier_socket_arm_gap_mm - mast_dock_outer_w_mm / 2;
mast_carrier_print_z_mm = -(mast_carrier_lug_centres[0][0]
    - mast_dock_outer_w_mm / 2 - mast_carrier_socket_arm_gap_mm - mast_carrier_beam_w_mm / 2);
mast_elbow_out = [0, 1, 0];
mast_elbow_shoulder = [0, mast_bend_offset_mm, mast_bend_offset_mm];
mast_elbow_mid = [0, mast_bend_offset_mm * (1 - cos(45)),
                  mast_bend_offset_mm * sin(45)];
mast_elbow_root_overlap_mm = 1.0;  // Avoid face-only contact where both spigots meet the elbow shell.
mast_elbow_throat_relief_mm = 0.4; // 0.2 mm per side to avoid a coincident outlet-bore seam.

module mast_box_lugs() {
    if (!coupon) for (x = mast_box_lug_x_mm, z0 = mast_box_lug_z_bases_mm)
        translate([x - mast_box_lug_w_mm / 2, mast_box_lug_y_mm, z0])
            cube([mast_box_lug_w_mm, mast_box_lug_out_mm, mast_box_lug_h_mm]);
}

module mast_cross_slice(p, angle_deg, width_mm, thickness_mm = 0.2) {
    translate(p) rotate([angle_deg, 0, 0])
        translate([-width_mm / 2, -width_mm / 2, -thickness_mm / 2])
            cube([width_mm, width_mm, thickness_mm]);
}

module mast_spigot_leaf_positive() {
    half_w = mast_spigot_w_mm / 2;
    translate([half_w - mast_snap_leaf_t_mm, -mast_snap_leaf_w_mm / 2, 3])
        cube([mast_snap_leaf_t_mm, mast_snap_leaf_w_mm, mast_snap_leaf_len_mm]);
    hull() {
        translate([half_w - mast_snap_root_overlap_mm, -mast_snap_leaf_w_mm / 2,
                   mast_snap_tooth_z_mm - 2])
            cube([mast_snap_root_overlap_mm, mast_snap_leaf_w_mm, 1]);
        translate([half_w + mast_snap_tooth_mm - mast_snap_root_overlap_mm,
                   -mast_snap_leaf_w_mm / 2, mast_snap_tooth_z_mm - 1])
            cube([mast_snap_root_overlap_mm, mast_snap_leaf_w_mm, 1]);
    }
    translate([half_w - mast_snap_root_overlap_mm, -mast_snap_leaf_w_mm / 2,
               mast_snap_tooth_z_mm - 1])
        cube([mast_snap_tooth_mm + mast_snap_root_overlap_mm,
              mast_snap_leaf_w_mm, 2]);
}

module mast_spigot(root_exit = false) {
    half_w = mast_spigot_w_mm / 2;
    difference() {
        union() {
            hull() {
                mast_cross_slice([0, 0, 0], 0, mast_spigot_w_mm - 2);
                mast_cross_slice([0, 0, 1.5], 0, mast_spigot_w_mm);
            }
            translate([-half_w, -half_w, 1.49])
                cube([mast_spigot_w_mm, mast_spigot_w_mm,
                      mast_spigot_len_mm - 1.49]);
        }
        translate([-mast_spigot_w_mm / 2 + mast_spigot_wall_mm,
                   -mast_spigot_w_mm / 2 + mast_spigot_wall_mm, -1])
            cube([mast_spigot_w_mm - 2 * mast_spigot_wall_mm,
                  mast_spigot_w_mm - 2 * mast_spigot_wall_mm,
                  mast_spigot_len_mm + 2]);
        for (side = [-1, 1]) {
            translate([-3.2, side > 0 ? half_w - mast_spigot_wall_mm : -half_w - 0.1,
                       5])
                cube([6.4, mast_spigot_wall_mm + 0.2, mast_spigot_len_mm - 4]);
            translate([-3.2, side > 0 ? half_w - mast_spigot_wall_mm : -half_w - 0.1,
                       mast_snap_tooth_z_mm - 1])
                cube([6.4, mast_spigot_wall_mm + 0.2, 2]);
        }
        if (root_exit)
            translate([mast_spigot_w_mm / 2 - 4, 0, mast_spigot_len_mm - 4])
                rotate([0, 90, 0]) cylinder(d = mast_root_cable_d_mm, h = 16, center = true, $fn = 32);
    }
    rotate([0, 0, 90]) mast_spigot_leaf_positive();
    mirror([0, 1, 0]) rotate([0, 0, 90]) mast_spigot_leaf_positive();
}

module mast_socket_windows(len_mm, cap_top = false, root_exit = false) {
    for (side = [-1, 1], end = [0, 1])
        if (!(cap_top && end == 1))
            translate([-mast_socket_window_w_mm / 2,
                       side > 0 ? mast_tube_w_mm / 2 - mast_tube_wall_mm - 0.1
                                : -mast_tube_w_mm / 2 - 0.1,
                       end == 0 ? 8 : len_mm - 8 - mast_socket_window_h_mm])
                cube([mast_socket_window_w_mm, mast_tube_wall_mm + 0.2,
                      mast_socket_window_h_mm]);
    if (root_exit)
        translate([mast_tube_w_mm / 2 - 3, 0, 4])
            rotate([0, 90, 0]) cylinder(d = mast_root_cable_d_mm, h = 16, center = true, $fn = 32);
}

module mast_tube_piece(root_exit = false, cap_top = false) {
    cap_start = mast_segment_len_mm - mast_top_cap_t_mm - mast_top_taper_h_mm;
    difference() {
        union() {
            translate([-mast_tube_w_mm / 2, -mast_tube_w_mm / 2, 0])
                cube([mast_tube_w_mm, mast_tube_w_mm,
                      cap_top ? cap_start : mast_segment_len_mm]);
            if (cap_top) {
                hull() {
                    mast_cross_slice([0, 0, cap_start], 0, mast_tube_w_mm);
                    mast_cross_slice([0, 0, cap_start + mast_top_taper_h_mm], 0,
                                     mast_top_cap_w_mm);
                }
                translate([-mast_top_cap_w_mm / 2, -mast_top_cap_w_mm / 2,
                           mast_segment_len_mm - mast_top_cap_t_mm])
                    cube([mast_top_cap_w_mm, mast_top_cap_w_mm, mast_top_cap_t_mm]);
            }
        }
        translate([-mast_tube_bore_mm / 2, -mast_tube_bore_mm / 2, -1])
            cube([mast_tube_bore_mm, mast_tube_bore_mm,
                  cap_top ? cap_start + 1 : mast_segment_len_mm + 2]);
        mast_socket_windows(mast_segment_len_mm, cap_top, root_exit);
        if (cap_top) {
            translate([mast_top_cable_offset_mm, 0, cap_start - 1])
                cylinder(d = mast_top_cable_d_mm, h = mast_top_cap_t_mm + mast_top_taper_h_mm + 3,
                         $fn = 32);
            hull() {
                translate([mast_top_cable_offset_mm, 0,
                           mast_segment_len_mm - mast_top_cap_t_mm + 1])
                    sphere(d = mast_top_cable_d_mm, $fn = 24);
                translate([mast_tube_bore_mm / 2 - 1, 0, cap_start - 2])
                    sphere(d = mast_top_cable_d_mm, $fn = 24);
            }
        }
    }
}

module mast_elbow90() {
    p1 = mast_elbow_shoulder;
    p_mid = mast_elbow_mid;
    spigot_bore = mast_spigot_w_mm - 2 * mast_spigot_wall_mm;
    tip_out = [p1[0] + mast_spigot_len_mm * mast_elbow_out[0],
               p1[1] + mast_spigot_len_mm * mast_elbow_out[1],
               p1[2] + mast_spigot_len_mm * mast_elbow_out[2]];
    outlet_origin = [tip_out[0] - mast_elbow_root_overlap_mm * mast_elbow_out[0],
                     tip_out[1] - mast_elbow_root_overlap_mm * mast_elbow_out[1],
                     tip_out[2] - mast_elbow_root_overlap_mm * mast_elbow_out[2]];
    difference() {
        hull() {
            mast_cross_slice([0, 0, 0], 0, mast_elbow_outer_w_mm);
            mast_cross_slice(p_mid, 45, mast_elbow_outer_w_mm);
            mast_cross_slice(p1, 90, mast_elbow_outer_w_mm);
        }
        hull() {
            mast_cross_slice([0, 0, 0], 0, spigot_bore);
            mast_cross_slice(p_mid, 45, mast_tube_bore_mm);
            mast_cross_slice(p1, 90, spigot_bore + mast_elbow_throat_relief_mm);
        }
    }
    translate([0, 0, -mast_spigot_len_mm + mast_elbow_root_overlap_mm]) mast_spigot();
    translate(outlet_origin) rotate([90, 0, 0]) mast_spigot();
}

module mast_beam_between(a, b, width_mm = mast_carrier_beam_w_mm,
                         height_mm = mast_carrier_beam_h_mm) {
    hull() {
        translate(a) cube([width_mm, width_mm, height_mm], center = true);
        translate(b) cube([width_mm, width_mm, height_mm], center = true);
    }
}

module mast_dock_socket_local(xc, z0) {
    difference() {
        translate([xc - mast_dock_outer_w_mm / 2, mast_dock_outer_y_min_mm,
                   z0 - mast_dock_outer_h_mm / 2])
            cube([mast_dock_outer_w_mm, mast_dock_outer_depth_mm, mast_dock_outer_h_mm]);
        translate([xc - mast_dock_slot_w_mm / 2, -mast_dock_slot_y_mm / 2,
                   z0 - mast_dock_slot_h_mm / 2])
            cube([mast_dock_slot_w_mm, mast_dock_slot_y_mm, mast_dock_slot_h_mm]);
        translate([xc - mast_dock_slot_w_mm / 2, mast_dock_outer_y_min_mm - 0.1,
                   z0 - mast_dock_slot_h_mm / 2])
            cube([mast_dock_slot_w_mm, -mast_dock_slot_y_mm / 2
                  - mast_dock_outer_y_min_mm + 0.1, mast_dock_slot_h_mm]);
        translate([xc - 5, mast_dock_outer_y_min_mm - 0.1, z0 - 10])
            cube([10, -3 - mast_dock_outer_y_min_mm + 0.1, 5.8]);
    }
    translate([xc - 5, mast_dock_outer_y_min_mm, z0 - 4.2])
        cube([10, mast_dock_leaf_len_mm, 1.2]);
    hull() {
        translate([xc - 5, -3 - 2 * mast_snap_root_overlap_mm,
                   z0 - 3 - mast_snap_root_overlap_mm])
            cube([10, mast_snap_root_overlap_mm, mast_snap_root_overlap_mm]);
        translate([xc - 5, -2.2 - mast_snap_root_overlap_mm,
                   z0 - 1.8 - mast_snap_root_overlap_mm])
            cube([10, mast_snap_root_overlap_mm, mast_snap_root_overlap_mm]);
    }
}

module mast_front_dock_socket(lug) {
    multmatrix([[1, 0, 0, lug[0]], [0, 0, 1, lug[1]],
                [0, -1, 0, lug[2]], [0, 0, 0, 1]])
        mast_dock_socket_local(0, 0);
}

module mast_front_mount_on_lower_tube() {
    left_lug = mast_carrier_lug_centres[0];
    right_lug = mast_carrier_lug_centres[1];
    station = mast_hinge_station_mm;
    left_arm_end_x = left_lug[0] - mast_dock_outer_w_mm / 2 - mast_carrier_socket_arm_gap_mm;
    right_arm_end_x = right_lug[0] + mast_dock_outer_w_mm / 2 + mast_carrier_socket_arm_gap_mm;
    union() {
        difference() {
            translate([-mast_carrier_collar_w_mm / 2, -mast_carrier_collar_w_mm / 2,
                       station - mast_carrier_collar_depth_mm / 2])
                cube([mast_carrier_collar_w_mm, mast_carrier_collar_w_mm,
                      mast_carrier_collar_depth_mm]);
            translate([-mast_carrier_collar_bore_mm / 2, -mast_carrier_collar_bore_mm / 2,
                       station - mast_carrier_collar_depth_mm / 2 - 1])
                cube([mast_carrier_collar_bore_mm, mast_carrier_collar_bore_mm,
                      mast_carrier_collar_depth_mm + 2]);
        }
        mast_beam_between([-mast_carrier_arm_root_x_mm, mast_carrier_arm_root_y_mm, station],
                          [left_arm_end_x, mast_carrier_arm_socket_y_mm, station],
                          mast_carrier_beam_w_mm, mast_dock_outer_w_mm);
        mast_beam_between([mast_carrier_arm_root_x_mm, mast_carrier_arm_root_y_mm, station],
                          [right_arm_end_x, mast_carrier_arm_socket_y_mm, station],
                          mast_carrier_beam_w_mm, mast_dock_outer_w_mm);
        mast_front_dock_socket(left_lug);
        mast_front_dock_socket(right_lug);
    }
}

module mast_lower_tube_piece() union() {
    mast_tube_piece(root_exit = true);
    mast_front_mount_on_lower_tube();
}

module mast_root_cable_spigot_local()
    translate([0, -mast_spigot_len_mm, 0]) rotate([-90, 0, 0])
        mast_spigot(root_exit = true);

module mast_root_cable_spigot() translate([mast_carrier_x_mm, mast_root_y_mm,
                                            mast_carrier_z_mm])
    mast_root_cable_spigot_local();

module mast_assembly() {
    root = [mast_carrier_x_mm, mast_root_y_mm, mast_carrier_z_mm];
    elbow_in = [root[0], root[1] - mast_segment_len_mm, root[2]];
    riser_start = [elbow_in[0], elbow_in[1] - mast_bend_offset_mm,
                   elbow_in[2] + mast_bend_offset_mm];
    mast_root_cable_spigot();
    translate(root) rotate([90, 0, 0]) mast_lower_tube_piece();
    translate(elbow_in) rotate([90, 0, 0]) mast_elbow90();
    translate(riser_start) mast_tube_piece(cap_top = true);
}

module mast_print() {
    // Both 381 mm sections lie flat; the front carrier is integrated into the lower tube.
    translate([mast_segment_len_mm, 20,
               mast_carrier_print_z_mm])
        rotate([0, -90, 0]) mast_lower_tube_piece();
    translate([0, 95, mast_top_cap_w_mm / 2])
        rotate([0, 90, 0]) mast_tube_piece(cap_top = true);
    translate([70, 150, mast_elbow_outer_w_mm / 2])
        rotate([0, 90, 0]) mast_elbow90();
    translate([245, 300, mast_spigot_len_mm + 0.1]) rotate([90, 0, 0])
        mast_root_cable_spigot_local();
}

assert(mast_segment_len_mm <= 400, "A 15-inch tube must fit the 400 mm bed");
assert(mast_tube_bore_mm >= 18.4, "Tube lumen must pass the connector-sized cable end");
assert(mast_tube_wall_mm >= 2.4, "Tube wall too thin for the first printed mast");
