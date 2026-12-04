// One enclosure dimensional contract, mm. ASA, 0.2 mm FDM; NOT IP-rated.
// The electronics inside the box (Pi 5 + Alta tower and interface carriers) live on the
// removable chassis in control_77603/; it locates on the four floor bosses below.
// Printer: 420 x 420 x 500 (user-stated). Body prints bed-down at ~211 x 285 x 185.
include <common.scad>
box_inner_l = 169;
box_inner_w = 128;
box_inner_h = 180;
box_wall = 4;
box_floor = 4.5;
box_flange = 17;
box_flange_t = 7;
box_corner = 8;
box_outer_l = box_inner_l + 2 * box_wall;
box_outer_w = box_inner_w + 2 * box_wall;
box_flange_l = box_outer_l + 2 * box_flange;
box_flange_w = box_outer_w + 2 * box_flange;
box_top = box_floor + box_inner_h;
seal_cord = 3;
seal_width = 3.8;
seal_depth = 2.4;
seal_offset = 3.5;
seal_fill_ratio = PI * pow(seal_cord / 2, 2) / (seal_width * seal_depth);
lid_screw_d = m4_clear;
lid_screw_offset = 11;
lid_thickness = 5;
lid_skirt_clearance = 0.6;
lid_skirt_wall = 3.4;
lid_skirt_drop = 7;
lid_skirt_out = lid_skirt_clearance + lid_skirt_wall;
lid_rib_h = 4;
lid_rib_w = 4;
lid_length = box_flange_l + 2 * lid_skirt_out;
lid_width = box_flange_w + 2 * lid_skirt_out;
lid_nut_pocket_d = 8.5;             // M4 hex 7mm AF + FDM allowance
lid_nut_pocket_depth = 3.6;          // accessible from flange underside
lid_screw_points = concat(
    [for (x = [-70, -24, 24, 70], s = [-1, 1]) [x, s * (box_outer_w / 2 + lid_screw_offset)]],
    [for (y = [-26, 26], s = [-1, 1]) [s * (box_outer_l / 2 + lid_screw_offset), y]]
);
// Floor bosses and the four box-to-arm_layer_center M4 bolts. Legacy tray_* names are kept
// (hitch_arm_layer.scad and enclosure_body.scad read them); the electronics tray itself is
// gone. The control_77603 chassis plate lies on these bosses and the bolts are FLIPPED there:
// head + washer under the layer, nut held in a collar on the plate (control_77603/parameters.scad).
tray_lift = 10;                    // boss height above the floor top
tray_bottom_z = box_floor + tray_lift;   // boss top: M4 washer land
tray_support_d = 12;               // boss diameter
tray_fixing_d = m4_clear;
tray_fixings = [[-62,-52], [62,-52], [-62,52], [62,52]];
// ---- Rear hitch tongue (integral to enclosure_body.scad) ----
// A thick slab off the bottom of the +Y wall rests on the mower's horizontal
// hitch plate and bolts through its existing ball hole ("reverse trailer hitch,
// no ball"). The box stands vertical BESIDE the plate, hung from the tongue as a
// cantilever -- so the tongue is thick, wide and gusseted. Printed bed-down, its
// bending stress runs along the filament (in-plane), not across layers.
// Load check in enclosure_body.scad. The print bed is z=0 = floor bottom = tongue bottom.
tongue_w = 140;
tongue_t = 16;
tongue_reach = 100;                // wall face to bolt centre; MEASURE the plate depth first
tongue_end_margin = 32;            // material beyond the bolt centre
tongue_gusset_h = 90;
tongue_gusset_t = 8;
tongue_aux_bolt_x = 40;            // optional M6 anti-twist holes, only if the plate may be drilled
// UNVERIFIED: no Toro-specific or hitch-ball-standard source was confirmed for this
// mower. 20 mm is a generic starting point (roughly a 3/4in shank hole); print
// enclosure_body.scad's -D body_part="hitch_gauge" and measure the actual
// ball/bolt/hole before printing the body.
hitch_hole_d = 20;
function tongue_bolt_y() = box_outer_w / 2 + tongue_reach;
function tongue_end_y() = tongue_bolt_y() + tongue_end_margin;
// ---- Servo arm sandwich layer (hitch_arm_layer.scad) ----
// The sandwich layer shares the enclosure flange footprint, then runs along the
// hitch tongue to the ball hole. Motor arms bolt to outboard shoulder stations.
layer_t = 8;
layer_y_min = -box_flange_w / 2;
layer_y_max = tongue_end_y();
layer_corner_r = box_corner + box_flange;
hitch_bore_d = 20.8;               // provisional FDM clearance about hitch_hole_d
aux_bore_d = m6_clear;
gland_pass_d = 24;                 // provisional around locknuts; measure actual glands first
arm_joint_bore_d = m6_clear;
joint_x = [-12, 12];                // 24 mm pitch, four M6 per side, centred on the arm axis
joint_y = [-24, 24];                // 48 mm transverse pitch, within the box-width footprint
arm_layer_lug_out_mm = 42;          // keeps a 3 mm edge beyond the shifted root washer
arm_ear_y0 = 58;
arm_ear_y1 = 160;                   // root clears box flange forward of y=85
hitch_plate_width_mm = 160;          // SCHEMATIC ONLY: measure actual mower plate width
hitch_plate_depth_mm = 120;          // SCHEMATIC ONLY: measure actual plate depth
hitch_plate_t_mm = 8;                // SCHEMATIC ONLY: measure actual plate thickness
// ---- Servo arm: splayed column carrying a measured servo station ----
// MEASURED on this mower: the servo station sits 8-1/4 in (209.55 mm) left and
// right of the centre ball hole, reached by a 1 ft 6 in (457.2 mm) arm. The splay
// angle is not a free choice -- it is what those two numbers give once the root
// is pushed outboard far enough to clear the hitch plate, the tongue and the box.
//
// DATUM: the 1 ft 6 in is from the ball-hole PLATE TOP to the servo face.
// arm_foot_z is the extrapolated arm-axis origin BELOW the printed part.
// The solid root seats on TOP of the sandwich layer (z=0), avoiding any
// overlap with its eight-millimetre ear; the measured servo datum is unchanged.
servo_station_x = 209.55;              // MEASURED 8-1/4 in from the centre ball hole
arm_len_mm = 457.2;                    // MEASURED 1 ft 6 in, plate-top datum to servo face
arm_root_x = 110;                      // arm axis at the foot; clears plate/tongue/box
arm_rake_deg = asin((servo_station_x-arm_root_x)/arm_len_mm);
arm_rise_mm = arm_len_mm*cos(arm_rake_deg);
arm_foot_h = 50;                       // solid root height ABOVE the layer seat
arm_foot_datum_z = -layer_t-hitch_plate_t_mm;
arm_col_w = 70;
arm_col_d = 50;
arm_col_wall = 6;
arm_root_foot_d = 60;                // solid root wider than the hollow column
arm_root_nut_z = 16;                 // steel M6 nut slots above the layer seat
arm_root_nut_h = 6.5;                // verify purchased nut thickness
arm_root_nut_af = 12;                // square slide-in pocket, across-corners clearance
arm_foot_z = arm_foot_datum_z-arm_foot_h; // extrapolated arm-axis origin
arm_seat_z = 0;                        // top of the sandwich-layer ear
arm_tip_z = arm_foot_datum_z+arm_rise_mm;
// Both steering servo stations stand servo_station_raise_mm ABOVE that measured datum
// (owner direction: 4 in on 2026-11-01, a further 5 in on 2026-11-05): the right head carries
// the throttle MG995 BELOW its steering servo, so the steering servo moved up, and the left
// head is raised by the same amount. The head's rib is upright, so the rise is vertical and the measured station X
// is unchanged. arm_tip_z stays the measured datum: the lap-bar estimate is a point on the
// mower and does not move with the servos.
servo_station_raise_mm = 228.6;        // 9 in = 4 in (2026-11-01) + 5 in (2026-11-05)
servo_station_z = arm_tip_z+servo_station_raise_mm;
assembly_arm_y = 123;                  // entire foot clears box flange (y<=85)
arm_joint_t = 355;                     // joint clears the upper pad; bed-limited
arm_joint_z = arm_foot_z+arm_joint_t*cos(arm_rake_deg);
arm_joint_x = arm_root_x+arm_joint_t*sin(arm_rake_deg);
arm_joint_flange_t = 12;
arm_joint_flange = 88;
arm_joint_bolt = 26;                   // half pitch of the four M6 joint bolts
arm_joint_spigot = 30;
arm_joint_spigot_h = 5;
// Rear six-hole bracket face is normal to machine X. The long motor body hangs DOWN;
// the MOVING attachment is the U crossplate, not the disc; the printed adapter uses the
// arm heads' six-hole pattern and opening (user direction 2026-10-12).
// Vendor envelope and photo-derived capacities are first-article inputs, not measured fits.
servo_case_l = 65;                     // long dimension along Z
servo_case_w = 30;                     // short dimension along Y
servo_case_axial = 48;
servo_axial_env = 61.4;
servo_bracket_outer_span_mm = 65.5;    // vendor bracket envelope; check purchased assembly
servo_case_axis_offset_z_mm = 19.5;    // scaled vendor view; shaft is above case midpoint
servo_disc_t = (servo_axial_env-servo_case_axial)/2;
servo_disc_d = 30;                     // photo/drawing capacity, not a measured disc diameter
function servo_shaft_y() = assembly_arm_y;
servo_face_neutral_deg = 45;           // USER: handles at middle/stop
servo_face_reverse_deg = 90;           // USER: full reverse
servo_face_forward_check_deg = 0;      // opposite analysis bound; not confirmed OEM/PWM calibration
servo_moving_plate_width_mm = 52;      // axial X; bracket drawing plus tape/photo estimate
servo_moving_plate_length_mm = 30;     // tangential V; first-article envelope
servo_moving_face_r_mm = 25.4;         // radial position CAPACITY; verify metal crossplate seating
servo_moving_plate_t_mm = 2;           // hardware clearance capacity; check actual plate
servo_adapter_pad_w_mm = 64;           // X; the inboard ear grows out of its outboard edge
servo_adapter_pad_l_mm = 44;           // tangential V
servo_adapter_pad_t_mm = 10;           // flat washer/nut land over all six passages
servo_adapter_ear_t_mm = 9;
servo_adapter_ear_inner_mm = 40;       // X from moving crossplate centre
servo_adapter_gap_mm = 12;            // 8 mm rod eye + 2 mm shim/trim space each side
servo_adapter_pivot_od_mm = 24;
servo_adapter_floor_v_max_mm = 6;      // clevis floor stops well behind the rod-eye sweep
// Same six passages, slot trim and Ø13.5 opening as the arm heads (servo_rear_hole_*):
// bracket Y -> tangential V, bracket Z -> shaft axis +X (the 18.5 row toward the clevis).
// Assumed orientation: only this one fits the 52 x 30 crossplate envelope. Check it
// on the real moving plate with servo_adapter_gauge before printing adapters.
function servo_adapter_hole_points_mm() = [for(p=servo_rear_hole_points_mm()) [p[1],p[0]]];
servo_crank_r_band_mm = [40,70];
servo_face_t = 6;
servo_face_w = 70;                     // head land; six-hole rear bracket occupies only part of it
servo_face_h = 60;                     // up
servo_face_out_x = arm_col_d/2;       // outboard face of the column; the head's reach to
                                      // the servo plate is derived, never assumed
// ---- Drive-lever linkage: Toro TimeCutter MAX 50 in MyRIDE, model 77502 ----
// ESTIMATES, not measurements. Toro publishes no lever coordinates; these come
// from the 77502 specification/product images and the measured servo station.
// See TORO_77502_LINKAGE.md, then measure the lapbar_pin_* and crank values.
// The printed clevis is clocked +45 degrees to the moving plate tangent. At face45,
// its pin is directly above the shaft; face90 moves it rear/up, not into a dead centre.
servo_crank_r = 55;                    // design pin radius; fit/load qualification still required
function servo_adapter_pin_local(crank_r=servo_crank_r) =
    [servo_adapter_ear_inner_mm+servo_adapter_gap_mm/2,
     crank_r/sqrt(2),crank_r/sqrt(2)-servo_moving_face_r_mm];
function servo_adapter_outer_x_mm() =
    servo_adapter_ear_inner_mm+servo_adapter_gap_mm+servo_adapter_ear_t_mm;
lapbar_pin_fwd_mm = 889;     // ESTIMATE 35 in: hitch-hole centre forward to clamp pin
lapbar_pin_x_mm = 355.6;     // ESTIMATE 14 in: lap-bar clamp pin from mower centreline
lapbar_pin_dz_mm = 0;        // clamp pin above the DATUM crank height (arm_tip_z+crank)
function servo_crank_eye_x() =
    servo_station_x+servo_bracket_outer_span_mm/2+servo_adapter_pin_local()[0];
function servo_crank_pin_at(side, face_angle_deg, crank_r=servo_crank_r) =
    [side*servo_crank_eye_x(),
     servo_shaft_y()-crank_r*sin(face_angle_deg-servo_face_neutral_deg),
     servo_station_z+crank_r*cos(face_angle_deg-servo_face_neutral_deg)];
function servo_crank_pin(side, crank_r=servo_crank_r) =
    servo_crank_pin_at(side,servo_face_neutral_deg,crank_r);
function lapbar_pin(side) =
    [side*lapbar_pin_x_mm, tongue_bolt_y()+lapbar_pin_fwd_mm,
     arm_tip_z+servo_crank_r+lapbar_pin_dz_mm];
// Common frame for BOTH mirrored assemblies: +Y forward, +Z up, rotation about +X.
// Electrical command direction must be calibrated separately for left/right motors.
module servo_adapter_pose(side,face_angle_deg=servo_face_neutral_deg) {
    translate([side*(servo_station_x+servo_bracket_outer_span_mm/2),servo_shaft_y(),servo_station_z])
        rotate([face_angle_deg,0,0]) translate([0,0,servo_moving_face_r_mm])
            if(side<0) mirror([1,0,0]) children(); else children();
}
module servo_body_envelope(side,disc_d=servo_disc_d) {
    axial0 = (servo_bracket_outer_span_mm-servo_case_axial)/2;
    translate([side>0 ? servo_station_x+axial0 : -servo_station_x-axial0-servo_case_axial,
               servo_shaft_y()-servo_case_w/2,
               servo_station_z-servo_case_axis_offset_z_mm-servo_case_l/2])
        cube([servo_case_axial,servo_case_w,servo_case_l]);
    for(sign=[-1,1])
        translate([side*(servo_station_x+servo_bracket_outer_span_mm/2
                        +sign*(servo_case_axial+servo_disc_t)/2)-servo_disc_t/2,
                   servo_shaft_y(),servo_station_z])
            rotate([0,90,0]) cylinder(d=disc_d,h=servo_disc_t);
}
// The moving member: U crossplate (six passages + opening, as the adapter) and two bearing legs.
module servo_moving_bracket(side,face_angle_deg=servo_face_neutral_deg) {
    servo_adapter_pose(side,face_angle_deg) difference() {
        union() {
            translate([-servo_moving_plate_width_mm/2,-servo_moving_plate_length_mm/2,-servo_moving_plate_t_mm])
                cube([servo_moving_plate_width_mm,servo_moving_plate_length_mm,servo_moving_plate_t_mm]);
            for(x=[-servo_moving_plate_width_mm/2,servo_moving_plate_width_mm/2-servo_moving_plate_t_mm])
                translate([x,-servo_moving_plate_length_mm/2,-servo_moving_face_r_mm-15])
                    cube([servo_moving_plate_t_mm,servo_moving_plate_length_mm,
                          servo_moving_face_r_mm+15]);
        }
        for(p=servo_adapter_hole_points_mm())
            translate([p[0],p[1],-servo_moving_plate_t_mm-1])
                cylinder(d=servo_mount_clear_d_mm,h=servo_moving_plate_t_mm+2);
        translate([0,0,-servo_moving_plate_t_mm-1])
            cylinder(d=servo_rear_clearance_d_mm,h=servo_moving_plate_t_mm+2);
        translate([-servo_moving_plate_width_mm/2-1,0,-servo_moving_face_r_mm])
            rotate([0,90,0]) cylinder(d=14.5,h=servo_moving_plate_width_mm+2);
    }
}
// Printed sway bars tie each arm section back to the camera base mount's column.
// Each bar lies in a vertical plane at the tower column centreline, so it lands square
// on both the tower's +X face and a wedge pad on the arm's inboard face.
// The bar/collar dimensions need tower_od and tower_y, so they follow that block.
//
// All three pads sit on the lower arm's column. Station 0 anchors to the tower
// base below its joint flange; stations 1/2 sit above the base. Each bar is
// laterally fitted, not slid over the tower's flanged joints.
arm_brace_z = [110, 190, 250];
arm_brace_pad_x = 20;
arm_brace_pad_w = 46;
arm_brace_pad_h = 50;
arm_brace_pad_bolt_pitch = 34;
arm_brace_nut_af = 9;                    // M5 nut square pocket
arm_brace_nut_t = 5;
arm_brace_pad_bolt_wall = 6;          // solid pad material ahead of an M5 nut
// Pad mate plane shared with the arm's wedge profile.
// Pad mate plane in assembly X: arm_pose() rotates the sloping column +rake.
// In arm-local XZ, the wedge's outer edge satisfies
// x*cos(rake) + z*sin(rake) = -(column_depth/2)*cos(rake) - pad_reach.
// Rotation cancels z, leaving this offset from arm_point(t)[0].
function arm_brace_mate_x() = -arm_col_d/2*arm_cos()-arm_brace_pad_x;
// Four vertical M6 per foot, centred on the arm axis at the seat height.
function arm_root_bolt_x_offset() = (arm_seat_z-arm_foot_z)*tan(arm_rake_deg);
function arm_root_bolt_points() =
    [for (x = joint_x, y = joint_y)
        [arm_root_x + arm_root_bolt_x_offset() + x, assembly_arm_y + y]];
// ---- Shared splayed-arm frames ----
// Local arm frame: origin on the extrapolated axis below the printed foot,
// +Z along the raked axis, +X outboard and +Y lateral. arm_pose() places
// the arm; arm_vertical(t) gives an upright station frame.
function arm_sin() = sin(arm_rake_deg);
function arm_cos() = cos(arm_rake_deg);
function arm_seat_local_z() = (arm_seat_z-arm_foot_z)/arm_cos();
function arm_point(t) = [arm_root_x+t*arm_sin(), assembly_arm_y, arm_foot_z+t*arm_cos()];
module arm_pose() { translate([arm_root_x, assembly_arm_y, arm_foot_z]) rotate([0,arm_rake_deg,0]) children(); }
module arm_vertical(t) { translate(arm_point(t)) children(); }
// Sloped station on the arm axis that lands at absolute z: the inverse of arm_point's
// z. arm_support.scad uses it to find each sway pad's mate face.
function arm_brace_t(z) = (z-arm_foot_z)/arm_cos();
assembly_layer_z = -layer_t;


// ---- Camera tower (camera_tower.scad) on the +Y wall, standing on the tongue ----
// Hollow square column; the bore routes a USB camera cable down into the box
// through a wall port between the two electronics stacks. Split into flanged
// segments for a 420 x 420 x 500 printer; segments print LYING FLAT so bending
// stress runs along the filament (ASA interlayer is ~4x weaker than in-plane).
tower_od = 50;
tower_wall = 5;
tower_flange = 70;                 // square joint flange side
tower_flange_t = 6;
tower_flange_bolt = 28;            // half pitch of the 4 M4 joint bolts
tower_spigot_len = 15;
tower_spigot_clear = 0.4;          // per side; spigot slides into the next bore
tower_base_w = 110;                // wall flange width (X); fits between the tongue gussets
tower_base_h = 150;                // wall flange height above the tongue top
tower_base_t = 8;
tower_base_bolts = [for (x = [-40, 40], z = [40, 90, 140]) [x, z]];   // wall XZ, z from box floor
tower_wall_bolt_d = m5_clear;
tower_port_w = 30;                 // connector overmold capacity is verified with a swept gauge
tower_port_h = 50;                 // extra height permits a rigid USB-A plug to turn into the box
tower_port_z = 110;                // between relay decks 98/138 and the two stack columns at x=0
tower_foot_bolts = [[-35, box_outer_w / 2 + 25], [35, box_outer_w / 2 + 25]];  // XY through tongue
tower_y = box_outer_w / 2 + tower_base_t + 15 + tower_od / 2;   // tube centre: clears the lid skirt
tower_base_top_z = 160;            // absolute z of the base's joint flange top
tower_cap_t = 24;                  // 18 mm socket + 6 mm closed roof
camera_housing_h = 80;
camera_stereo_housing_h_mm = 34;       // upper tower adapter flange-to-flange
function stereo_tower_axis_z() = 24;  // case clears the mounting feet and lower flange
camera_extension_mm = 304.8;       // user-requested 12-inch clear tower span BETWEEN housings
tower_height = 900;                // lower Pi camera optical centre; mower sightline still unverified
tower_seg_max = 400;               // lying flat on a 420 bed, spigot included
cam_foot_bolt_x = 22;              // camera_mount.scad camera_foot() slot centres
function tower_seg_span() = tower_height - tower_base_top_z - camera_housing_h / 2;
function tower_seg_count() = ceil(tower_seg_span() / tower_seg_max);
function tower_seg_len() = tower_seg_span() / tower_seg_count();
function tower_flange_z(i) = tower_base_top_z + i * tower_seg_len();   // joint i, i=0 is base top
function camera_lower_z() = tower_flange_z(tower_seg_count());
function camera_upper_z() = camera_lower_z() + camera_housing_h + camera_extension_mm;
function camera_lens_z(kind) = kind == "pi" ? camera_lower_z() + camera_housing_h / 2 :
    camera_upper_z() + stereo_tower_axis_z();
function tower_upper_cap_z() = camera_upper_z() + camera_stereo_housing_h_mm;
// Sway bars reach the camera base mount, whose column is defined above.
arm_brace_y = tower_y;                   // camera tower column centreline
arm_brace_bar_t = 12;
arm_brace_bar_w = 34;
arm_brace_collar_t = 12;
arm_brace_collar_od = tower_od+20;
arm_brace_collar_id = tower_od+2;      // 1 mm per side keeps the base webs clear
arm_brace_collar_bolt_y = 14;          // +/-Y in the collar wall; not +/-Z
arm_brace_pair_gap = 0.4;             // gap between the two handed jaw halves
assert(arm_brace_z[0] > tongue_t+tower_base_t,
       "Lowest sway station lands inside the camera base foot, not on its column");
assert(arm_brace_y+tower_od/2 <= box_outer_w/2+box_flange_w/2,
       "Sway bar collar fouls the camera tower column");
assert(tower_seg_len() >= 100, "Tower segments would be shorter than 100 mm; lower tower_height");
assert(tower_seg_len() + tower_spigot_len <= 420, "Tower segment exceeds the 420 mm bed lying flat");
assert(tower_y - tower_od / 2 >= lid_width / 2 + 2, "Tower tube fouls the lid skirt");
assert(tongue_bolt_y() - tower_y - tower_od / 2 >= 18, "Hitch bolt head fouls the tower tube");
assert(tower_base_w + 2 * tongue_gusset_t + 4 <= tongue_w, "Tower base does not fit between gussets");
assert(box_flange_w / 2 + tongue_end_y() <= 420 && box_flange_l <= 420, "Body exceeds the 420 bed");
gland_cutout_d = 15.5;              // PG9 provisional print clearance; verify actual thread/locknut
vent_cutout_d = 12.5;               // M12 provisional print clearance; verify purchased fitting
// Floor cable glands along the -Y side, pointing DOWN with drip loops.
gland_centres = [[-40,-49], [0,-49], [40,-49]];
assert(lid_length <= 420 && lid_width <= 420, "Lid exceeds the 420 bed");
assert(seal_fill_ratio < 0.85 && seal_fill_ratio > 0.7);
assert(lid_screw_offset - seal_offset - seal_width/2 - lid_nut_pocket_d/2 >= 1,
       "Nut pocket/gasket ligament too thin");
assert(box_flange - lid_screw_offset - lid_nut_pocket_d/2 >= 0.7);
// ---- Keep-outs that the chassis leaves free (DESIGN CAPACITIES) ----
gland_keepout_d = 26;              // ESTIMATE: PG9 locknut across corners + spanner
gland_keepout_h = 26;              // above the floor top: locknut + cable bend start
box_mount_access_d = 10;           // DESIGN: M4 washer + driver corridor above each boss
module gland_keepout() {
    for (p = gland_centres) translate([p[0], p[1], box_floor - 0.01])
        cylinder(d = gland_keepout_d, h = gland_keepout_h);
}
// Washer + driver corridors above the four box-mounting bolts (a removable chassis may
// cover them; bolt service = lift the chassis out).
module box_mount_access() {
    for (p = tray_fixings) translate([p[0], p[1], tray_bottom_z])
        cylinder(d = box_mount_access_d, h = box_top - tray_bottom_z);
}

module enclosure_rounded_prism(l,w,h,r) { plate(l,w,h,r); }
module enclosure_seal_path(h, width=seal_width) {
    difference() {
        plate(box_outer_l+2*seal_offset+width, box_outer_w+2*seal_offset+width, h,
              box_corner+seal_offset+width/2);
        translate([0,0,-0.5])
            plate(box_outer_l+2*seal_offset-width, box_outer_w+2*seal_offset-width, h+1,
                  box_corner+seal_offset-width/2);
    }
}
module enclosure_lid_transform() {
    translate([0,0,box_top+lid_thickness]) rotate([180,0,0]) children();
}
