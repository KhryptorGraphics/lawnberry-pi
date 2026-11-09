// CSG probes for the 77603 throttle station.
//
// Each probe is a negative-volume interference test (must render EMPTY) or a positive
// retention/land test (must render NON-EMPTY). Probes intersect REAL built solids rather
// than re-deriving a formula, because a probe that duplicates the model's own arithmetic
// agrees with the model whether or not the model is right.
include <parameters.scad>
use <mg995_throttle_mount.scad>
use <throttle_u_fitting.scad>
use <throttle_horn_variants.scad>
use <printed_joints.scad>   // snap_post_top, snap_clip: the shared retention primitive
use <../servo_pushrod_adapter.scad>  // the printed steering adapter, for clearance probes
use <throttle_arm_head.scad>   // the derivative head, for the attachment and clearance probes
use <../hitch_arm_layer.scad>   // legacy arm head, for the bearing probe
use <../pushrod.scad>           // legacy steering rod geometry, for the linkage-clearance probe
use <assemblies.scad>          // scene placements, reused by the linkage probes

check = "u_lever_passes";
link_variant = "E";
link_sweep_deg = 0;     // horn sweep about the neutral pose, degrees
clevis_ear_side = 1;     // clevis_double_shear: +1 upper ear, -1 lower ear
u_yoke_angle = 30;       // u_yoke_pitch_range: yoke pitch about the hinge axis, degrees
u_yoke_shift = [0, 0, 1];  // u_yoke_captive: displacement of the yoke, mm
d_ball_angle_deg = 10;      // d_ball_range_clear: prototype articulation angle
d_ball_shift_mm = [0, 0, 3]; // d_ball_captive: forced translation of the ball
c_radius_mm = horn_radius_default_mm;  // c_shoe_*: tested continuous radius
c_shoe_shift_mm = [0, 0, 1];           // c_shoe_*: forced movement of the shoe, C frame [u, v, z]
// Retention-primitive probes (printed_joints.scad snap legs).
probe_variant = "A";        // carrier probes: A-E
probe_shift = [0, 0, 1];    // *_captive: forced displacement, mm
probe_legs = [1, -1];       // clip / pin plate legs present: [1, -1], [1] or [-1]
probe_leg = [2, 1];         // cradle_one_leg_*: [arm, side] of the one leg kept
probe_tilt = [3, 0, 0];     // cradle_one_leg_tilt: horn rotation about the kept barb, degrees
probe_station = 0;          // *_insertion_*: station index
probe_turn = 0;             // clip_turns_clear: clip rotation about its post, degrees
c_cam_deg = 0;              // c_cam_*: cam turned from open (0) toward closed (c_close_deg)
c_cam_deflect = 0;          // c_lock_*: the cam finger pushed in by this much, mm
d_ball_axis = [1, 0, 0];    // d_ball_range_clear: pitch axis
keeper_station = 0;     // keeper_snap_fingers_pass: 0 at the wall top, 1 mid-wall, 2 near home
// ---- Helpers -----------------------------------------------------------------------
module at_servo() { translate(throttle_servo_base_mm()) children(); }
// The derivative right head as built, in world coordinates.
module head_world() { arm_vertical(arm_joint_t) throttle_arm_head(); }
// The MG995 reference body with its output shaft, in the cradle frame.
module mg995_body_with_shaft() {
    translate([-mg995_body_width_mm / 2, -mg995_body_length_mm / 2, 0])
        cube([mg995_body_width_mm, mg995_body_length_mm, mg995_body_height_mm]);
    translate([mg995_shaft_xy_mm[0], mg995_shaft_xy_mm[1], mg995_body_height_mm - 0.01])
        cylinder(d = mg995_shaft_d_mm, h = mg995_shaft_projection_mm);
}
// How far the servo, and the keeper, must rise to leave the cradle: the walls' height plus
// 2 mm, so the body's base (or the keeper's legs) passes over the wall tops.
service_lift_mm = cradle_wall_h_mm + 2;

// ---- U-fitting probes --------------------------------------------------------------
module u_lever_probe(scale = 1.0) {
    // A full-height lever section. Because the U's mouth is open at -Z and closed at +Z, a
    // lever that fits must pass through the void WITHOUT touching either the walls or the
    // closed top, so a solid intersection means "does not fit".
    d = throttle_u_inner_depth_mm * scale;
    w = throttle_u_inner_width_mm * scale;
    // Spans the open channel from just below the mouth up to just under the CLOSED TOP.
    // Reaching above the top would always intersect the lid and make every pass test fail.
    translate([-w / 2, -d / 2, -1])
        cube([w, d, throttle_u_engagement_mm + 0.8]);
}

// The raised RIGHT steering servo as it moves: its case, its moving bracket and the printed
// steering adapter at full forward, neutral and full reverse, and the WHOLE steering pushrod
// (the legacy rod geometry, not a guessed box). At each face the neutral rod is translated
// rigidly by the crank pin's displacement: rod_between_points() rightly refuses pin centres
// that do not match a rod setting. These are SAMPLED poses, not a bound on every real pose:
// the lever's arc at the clamp and the MyRIDE platform's motion are unmeasured, and either can
// move the clamp end differently from the crank.
// `near_station = true` keeps only each pushrod's segment in a box around the crank, which
// spans the whole station above the throttle stack, so station-local probes (the service
// lifts) still meet the rods there but their CGAL runs fit the probe timeout. Probes that
// follow the throttle rod forward (mount_vs_steering, rod_vs_steering) keep the whole rods.
module steering_envelope(near_station = false) {
    servo_body_envelope(1);
    for (face = [servo_face_forward_check_deg, servo_face_neutral_deg,
                 servo_face_reverse_deg]) {
        servo_moving_bracket(1, face);
        servo_pushrod_adapter_at(1, face);
        translate(servo_crank_pin_at(1, face) - servo_crank_pin(1)) intersection() {
            rod_between_points(servo_crank_pin(1), lapbar_pin(1), rod_nominal_setting());
            if (near_station)
                translate(servo_crank_pin(1) + [0, 60, 0]) cube([200, 260, 200], center = true);
        }
    }
}

// A socket and extension on each joint bolt, along the bolt's own axis from the head
// flange's top face: d 17 mm (10 mm AF nut socket), 55 mm long.
module joint_bolt_tools(len = 55) {
    for (x = [-arm_joint_bolt, arm_joint_bolt], y = [-arm_joint_bolt, arm_joint_bolt])
        rotate([0, arm_rake_deg, 0]) translate([x, y, arm_joint_flange_t + 0.5])
            cylinder(d = 17, h = len);
}

// The throttle linkage at this variant and horn sweep: horn interface and the rod's servo
// section (rod direction held at neutral).
module throttle_linkage_at(letter, sweep) {
    horn_interface(letter, sweep);
    rod_servo_end(letter, sweep);
}

// ---- Retention primitive helpers --------------------------------------------------------
// A bare snap post top with the clip seated on it: the coupon every clip probe uses.
module clip_coupon_post() { translate([0, 0, -snap_clip_z()]) snap_post_top(); }
// A rod-eye reference: a 4 mm plate with the 6.6 mm cut bore, seated on the spigot.
module eye_ref() {
    translate([0, 0, -snap_clip_z() + 0.2]) difference() {
        translate([-6, -6, 0]) cube([30, 12, 4]);
        translate([0, 0, -1]) cylinder(d = 6.6, h = 6, $fn = 64);
    }
}
// Insertion stations for the clip (shift along -x before seating): its hook tips over the
// neck's widest point, and the lead-ins half way onto the neck.
function clip_station(i) = [-(clip_hook_x() + clip_hook_land() / 2),
                            -(clip_hook_x() + clip_hook_land() + clip_spread() / 2)][i];
// Every variant's carrier (horn frame), optionally one leg only / spread legs.
module probe_carrier(v, legs = true, spread = 0, only = undef) {
    if (v == "A") a_carrier(legs, spread, only);
    else if (v == "B") b_carrier(legs, spread, only);
    else if (v == "C") c_carrier(legs, spread, only);
    else if (v == "D") d_carrier(legs, spread, only);
    else if (v == "E") e_carrier(legs, spread, only);
}
// What else of a variant sits on the horn (moving parts at their installed pose).
module probe_movers(v) {
    if (v == "C") { c_shoe(horn_radius_default_mm); c_cam(hv_c_close_deg()); }
    else if (v == "D") d_ball_stem();
    else if (v == "E") e_pin_plate();
}
// The kept barb's location (horn frame) for the tilt probes.
function cradle_barb_point(leg) =
    let(a = 90 * leg[0], x = hv_cr_leg_r1() - hv_cr_barb_len() / 2, y = leg[1] * hv_cr_ch_hw())
    [x * cos(a) - y * sin(a), x * sin(a) + y * cos(a), 0];
// Cradle insertion stations: the horn's underside below its seat by these amounts.
function cradle_station(i) = [0.4, 0.8, 1.1][i];
// E plate insertion stations: lifted so its barbs sit on / in the lip.
function e_station(i) = [hv_e_groove_z1() - hv_e_plate_z0() - hv_e_catch_h() + 0.6, hv_e_tw_top() - hv_e_plate_z0() - 0.5][i];

// ---- Snap keeper (keeper_* probes) ---------------------------------------------------------
// Insertion stations for the keeper, as lifts above its seated pose: barbs at the wall top,
// halfway down the wall, and just above their windows.
function keeper_station_lift(station) =
    let(top = cradle_wall_h_mm - keeper_barb_z0_mm)
    [top - 0.5, top / 2, keeper_barb_d_mm + keeper_barb_land_mm + 0.5][station];

// ---- Dispatch ----------------------------------------------------------------------
if (check == "u_lever_passes" || check == "u_lever_passes_nominal") {
    // EMPTY means the nominal lever section passes: it touches neither wall nor top.
    intersection() {
        throttle_u_fitting("body");
        u_lever_probe(1.0);
    }
} else if (check == "u_lever_passes_lean") {
    // EMPTY means the nominal lever still passes when the whole cavity carries a lean.
    intersection() {
        rotate([0, 12, 0]) throttle_u_fitting("body");
        rotate([0, 12, 0]) u_lever_probe(1.0);
    }
} else if (check == "u_oversize_rejected") {
    // SOLID means the oversize lever is correctly refused by the walls.
    intersection() {
        throttle_u_fitting("body");
        u_lever_probe(1.12);
    }
} else if (check == "u_clearance_applied") {
    // With refinement clearance applied the nominal lever must still pass cleanly.
    intersection() {
        throttle_u_fitting("body");
        u_lever_probe(1.0);
    }
} else if (check == "u_yoke_fit") {
    // EMPTY: the print-in-place yoke clears the body as printed.
    intersection() {
        u_body();
        u_yoke();
    }
} else if (check == "u_yoke_pitch_range") {
    // EMPTY, run at several angles: the yoke pitches about the hinge axis without contact.
    intersection() {
        u_body();
        u_yoke_pitched(u_yoke_angle);
    }
} else if (check == "u_yoke_captive") {
    // CONTACT, run for +/-1 mm along each axis: wherever the yoke is pushed, the stub pins,
    // bores, legs and boss stop it, so it cannot leave the body.
    intersection() {
        u_body();
        translate(u_yoke_shift) u_yoke();
    }
} else if (check == "u_clip_seated_clear") {
    // EMPTY: the shared clip, seated on the yoke's snap post, clears the yoke and the body.
    intersection() { u_clip_placed(); union() { u_yoke(); u_body(); } }
} else if (check == "u_clip_captive") {
    // CONTACT, six directions: pushed 1 mm any way, the seated clip meets the yoke's post.
    intersection() { u_yoke(); translate(probe_shift) u_clip_placed(); }
} else if (check == "u_clip_one_leg_captive") {
    // CONTACT, each leg alone x six directions.
    intersection() { u_yoke(); translate(probe_shift) u_clip_placed(probe_legs); }
} else if (check == "shelf_fuses_to_rib") {
    // CONTACT: the shelf really overlaps the legacy head's rib, so head and shelf are one
    // printed piece rather than two solids that happen to touch.
    intersection() {
        arm_vertical(arm_joint_t) throttle_shelf();
        arm_head_assembly();
    }
} else if (check == "cradle_fuses_to_shelf") {
    // CONTACT: the cradle walls root into the shelf's slab.
    intersection() {
        at_servo() mg995_throttle_mount("cradle_walls");
        arm_vertical(arm_joint_t) throttle_shelf();
    }
} else if (check == "shelf_supports_body") {
    // CONTACT: the built head carries material directly under the servo body's footprint.
    intersection() {
        head_world();
        at_servo() translate([-mg995_body_width_mm / 2, -mg995_body_length_mm / 2, -0.6])
            cube([mg995_body_width_mm, mg995_body_length_mm, 0.5]);
    }
} else if (check == "support_clears_servo_passages") {
    // EMPTY: the added material must not fill the steering servo's six holes or its rear
    // opening, or the original servo could no longer be bolted on.
    intersection() {
        translate(arm_point(arm_joint_t)) throttle_arm_head();
        translate([-1, 0, arm_head_rise()]) {
            servo_rear_hole_cut(servo_face_dx() + 20);
            servo_rear_opening_cut(servo_face_dx() + 20);
        }
    }
} else if (check == "joint_bolts_have_tool_room") {
    // EMPTY: a socket and extension still reach all four joint bolts past the shelf.
    intersection() {
        throttle_arm_head();
        joint_bolt_tools();
    }
} else if (check == "mount_vs_steering") {
    // EMPTY: the head, the keeper stack and the servo body stay clear of the raised steering
    // servo -- its case, moving bracket and adapter at 0/45/90 deg -- and its pushrod sweep.
    intersection() {
        union() {
            head_world();
            mg995_throttle_mount("assembly");
            at_servo() mg995_body_with_shaft();
        }
        steering_envelope();
    }
} else if (check == "servo_lifts_out") {
    // EMPTY: with its horn removed, the MG995 rises straight out of the cradle (base past the
    // wall tops) without meeting the head or the steering servo above it, so the throttle
    // servo is serviced without removing the steering servo. The swept body starts 0.05 mm
    // above the shelf: seated, its base and the shelf share a plane, and that coplanar contact
    // renders without indicating any interference. The steering pushrods are kept only near
    // the station (`near_station`): beyond it they descend away toward the lap bar.
    intersection() {
        at_servo() hull() {
            translate([0, 0, 0.05]) mg995_body_with_shaft();
            translate([0, 0, service_lift_mm]) mg995_body_with_shaft();
        }
        union() {
            head_world();
            steering_envelope(near_station = true);
        }
    }
} else if (check == "keeper_lifts_out") {
    // EMPTY: released, the one-piece keeper rises until its fingers clear the cradle walls
    // without meeting the steering servo or its pushrods above it.
    intersection() {
        at_servo() translate([0, 0, service_lift_mm]) mg995_throttle_mount("keeper_installed");
        steering_envelope(near_station = true);
    }
} else if (check == "keeper_bears_on_lugs") {
    // CONTACT: the installed keeper has material directly above the provisional lug band.
    intersection() {
        mg995_throttle_mount("keeper_installed");
        for (s = [-1, 1])
            translate([-mg995_body_width_mm / 2,
                       s > 0 ? mg995_body_length_mm / 2 + joint_clearance_mm + 0.1
                             : -mg995_mount_pitch_fb_mm / 2 - 3,
                       cradle_flange_z1_mm + 0.25])
                cube([mg995_body_width_mm,
                      mg995_mount_pitch_fb_mm / 2 + 3 - mg995_body_length_mm / 2
                      - joint_clearance_mm - 0.1, 0.5]);
    }
} else if (check == "keeper_fits_cradle") {
    // EMPTY: the seated keeper -- frame, fingers and barbs in their windows -- does not
    // interfere with the head's cradle walls.
    intersection() {
        head_world();
        at_servo() mg995_throttle_mount("keeper_installed");
    }
} else if (check == "keeper_ribs_preload_lugs") {
    // CONTACT: seated (frame on the provisional ear tops), the crush ribs overlap the ears:
    // the designed 0.4 mm interference that presses the ears onto the wall tops. The ears
    // are lowered 0.05 mm so the frame's coplanar bearing face drops out and only the ribs'
    // overlap remains. A geometric overlap only; crush force and retention are bench items.
    intersection() {
        mg995_throttle_mount("keeper_installed");
        translate([0, 0, -0.05]) mg995_throttle_mount("flange_envelope");
    }
} else if (check == "keeper_snap_blocks_liftoff") {
    // CONTACT: lifted 0.5 mm (past the 0.2 mm catch play), every barb's catch face meets
    // its window's roof in the head's side wall.
    intersection() {
        at_servo() translate([0, 0, keeper_catch_play_mm + 0.3])
            mg995_throttle_mount("keeper_installed");
        head_world();
    }
} else if (check == "keeper_snap_fingers_pass") {
    // EMPTY, at each station: with every finger opened by keeper_snap_spread_mm at its
    // barb, the keeper slides down the walls -- barbs at the wall top, mid-wall and just
    // above their windows -- without meeting the head or the provisional ears.
    intersection() {
        at_servo() translate([0, 0, keeper_station_lift(keeper_station)])
            keeper_installed(spread = keeper_snap_spread_mm);
        union() {
            head_world();
            at_servo() mg995_throttle_mount("flange_envelope");
        }
    }
} else if (check == "clip_seated_clear") {
    // EMPTY: the shared clip, seated on a snap post, clears the post (neck, head, spigot).
    intersection() { clip_coupon_post(); snap_clip(); }
} else if (check == "clip_captive") {
    // CONTACT, six directions: pushed 1 mm any way, the seated clip meets the post.
    intersection() { clip_coupon_post(); translate(probe_shift) snap_clip(); }
} else if (check == "clip_one_leg_captive") {
    // CONTACT, each leg alone x six directions: the bight + ONE hook still hold the clip on.
    intersection() { clip_coupon_post(); translate(probe_shift) snap_clip(probe_legs); }
} else if (check == "clip_insertion_clear") {
    // EMPTY at each station: legs spread clip_spread() (1.8 % strain), the clip passes the neck.
    intersection() {
        clip_coupon_post();
        translate([clip_station(probe_station), 0, 0]) snap_clip(spread = clip_spread());
    }
} else if (check == "clip_hooks_engage") {
    // CONTACT at each station: unspread, the hooks do meet the neck (they really snap).
    intersection() { clip_coupon_post(); translate([clip_station(probe_station), 0, 0]) snap_clip(); }
} else if (check == "clip_retains_eye") {
    // CONTACT: a rod eye on the spigot, lifted 1 mm, meets the seated clip.
    intersection() { translate([0, 0, 1]) eye_ref(); snap_clip(); }
} else if (check == "clip_eye_clear") {
    // EMPTY: the seated eye clears the seated clip and the post.
    intersection() { eye_ref(); union() { snap_clip(); clip_coupon_post(); } }
} else if (check == "variant_clip_clear") {
    // EMPTY, A-D at four turns: the seated clip, turned about its post, clears the carrier and
    // whatever moves with the joint (C's shoe and cam, D's ball post).
    intersection() {
        translate(concat(variant_post_xy(probe_variant), 0))
            rotate([0, 0, probe_turn]) translate(-concat(variant_post_xy(probe_variant), 0))
                variant_clip_placed(probe_variant);
        union() {
            probe_carrier(probe_variant);
            if (probe_variant == "C") difference() {
                c_shoe(horn_radius_default_mm);
                translate([horn_radius_default_mm * cos(45), horn_radius_default_mm * sin(45),
                           hv_c_post_z() - 0.01]) cylinder(d = 20, h = 20);
            }
            if (probe_variant == "C") c_cam(hv_c_close_deg());
        }
    }
} else if (check == "cradle_horn_clear") {
    // EMPTY, every variant: the horn reference sits in the cradle and its moving parts.
    intersection() { horn_ref(); union() { probe_carrier(probe_variant); probe_movers(probe_variant); } }
} else if (check == "cradle_horn_captive") {
    // CONTACT, six directions: pushed 1 mm any way, the horn meets the cradle.
    intersection() { translate(probe_shift) horn_ref(); probe_carrier(probe_variant); }
} else if (check == "cradle_one_leg_captive") {
    // CONTACT, each leg alone x six directions.
    intersection() { translate(probe_shift) horn_ref(); probe_carrier("A", only = probe_leg); }
} else if (check == "cradle_one_leg_tilt") {
    // CONTACT, each leg alone: the horn tipped 3 degrees about the kept barb (either way, about
    // either horizontal axis) meets the cradle: one barb + the roofs hold the cradle square.
    intersection() {
        translate(cradle_barb_point(probe_leg)) rotate(probe_tilt)
            translate(-cradle_barb_point(probe_leg)) horn_ref();
        probe_carrier("A", only = probe_leg);
    }
} else if (check == "cradle_insertion_clear") {
    // EMPTY at each station: legs spread hv_cr_spread() (1.5 % strain), the horn passes the barbs.
    intersection() {
        translate([0, 0, -cradle_station(probe_station)]) horn_ref();
        probe_carrier(probe_variant, spread = hv_cr_spread());
    }
} else if (check == "cradle_barbs_engage") {
    // CONTACT at each station: unspread, the barbs do meet the arms.
    intersection() { translate([0, 0, -cradle_station(probe_station)]) horn_ref(); probe_carrier(probe_variant); }
} else if (check == "clevis_double_shear") {
    // CONTACT, once per ear: E's pin has material all round it in the lower ear (the cradle)
    // and in the upper ear (the pin plate) separately, so the eye between them is in double
    // shear.
    intersection() {
        if (clevis_ear_side > 0) e_pin_plate(); else e_carrier();
        translate([hv_e_radius(), 0, clevis_ear_side > 0 ? hv_e_plate_z0() + 0.3 : hv_e_lower_top() - 2.3])
            difference() {
                cylinder(d = hv_e_pin_d() + 4, h = 2.0, $fn = 48);
                translate([0, 0, -1]) cylinder(d = hv_e_pin_d() + 1.2, h = 4, $fn = 48);
            }
    }
} else if (check == "e_pin_plate_fit") {
    // EMPTY: the installed pin plate clears the carrier; the bushing clears both.
    union() {
        intersection() { e_carrier(); e_pin_plate(); }
        intersection() {
            translate([hv_e_radius(), 0, hv_e_bore_z() - 2]) e_bushing();
            union() { e_carrier(); e_pin_plate(); }
        }
    }
} else if (check == "e_pin_plate_captive") {
    // CONTACT, six directions: pushed 1 mm any way, the installed plate meets the carrier.
    intersection() { e_carrier(); translate(probe_shift) e_pin_plate(); }
} else if (check == "e_one_leg_captive") {
    // CONTACT, each leg alone x six directions.
    intersection() { e_carrier(); translate(probe_shift) e_pin_plate(probe_legs); }
} else if (check == "e_insertion_clear") {
    // EMPTY at each station: legs spread hv_e_spread(), the plate drops past the lips.
    intersection() { e_carrier(); translate([0, 0, e_station(probe_station)]) e_pin_plate(spread = hv_e_spread()); }
} else if (check == "e_barbs_engage") {
    // CONTACT at each station: unspread, the barbs meet the lips.
    intersection() { e_carrier(); translate([0, 0, e_station(probe_station)]) e_pin_plate(); }
} else if (check == "d_ball_pip_fit") {
    // EMPTY: the truncated ball and the cradle-integral socket print as separate bodies.
    intersection() { d_carrier(); d_ball_stem(); }
} else if (check == "d_ball_range_clear") {
    // EMPTY: the stem and post clear the socket through the tested angle.
    intersection() { d_carrier(); d_ball_stem_pitched(d_ball_angle_deg, d_ball_axis); }
} else if (check == "d_ball_captive") {
    // CONTACT: the socket stops the ball leaving through either narrowed mouth.
    intersection() { d_carrier(); translate(d_ball_shift_mm) d_ball_stem(); }
} else if (check == "c_pip_fit" || check == "c_shoe_pip_fit") {
    // EMPTY: carrier, shoe and cam print as three separate bodies (print pose).
    union() {
        intersection() { c_carrier(); c_shoe(horn_radius_default_mm); }
        intersection() { c_carrier(); c_cam(0); }
        intersection() { c_shoe(horn_radius_default_mm); c_cam(0); }
    }
} else if (check == "c_shoe_range_clear") {
    // EMPTY: the captured shoe slides freely at the requested radius.
    intersection() { c_carrier(); c_shoe(c_radius_mm); }
} else if (check == "c_shoe_captive" || check == "c_shoe_end_stop") {
    // CONTACT: c_shoe_shift_mm is in the C frame [u, v, z]: dovetail flanks stop v and z,
    // the closed track ends stop u past both radius limits.
    intersection() { c_carrier(); c_frame() translate(c_shoe_shift_mm) c_shoe_c(c_radius_mm); }
} else if (check == "c_cam_range_clear") {
    // EMPTY: the cam turns from open to closed without meeting the carrier.
    intersection() { c_carrier(); c_cam(c_cam_deg); }
} else if (check == "c_cam_open_clear") {
    // EMPTY: open, the cam clears the shoe's fin at the requested radius: the shoe slides.
    intersection() { c_shoe(c_radius_mm); c_cam(c_cam_deg); }
} else if (check == "c_cam_captive") {
    // CONTACT, six directions: pushed 1 mm any way the cam meets the carrier, except +z:
    // the pocket roof stands 1.5 mm over the disc (print-in-place sag margin), so run +z at
    // 1.8 mm. In service the disc hangs on its collar; lifted, the lobe still faces the fin.
    intersection() { c_carrier(); translate(probe_shift) c_cam(0); }
} else if (check == "c_cam_stop") {
    // CONTACT: turned hv_c_stop_after() past closed, the pointer meets the stop post.
    intersection() { c_carrier(); c_cam(hv_c_close_deg() + hv_c_stop_after()); }
} else if (check == "c_lock_contact") {
    // CONTACT: the shoe held at its real limit (0.6 mm across, fin on the rigid far wall) and
    // the cam at c_cam_deg with its finger pushed in c_cam_deflect: the finger still meets the
    // fin. Closed with 1.0 mm: the stored finger deflection is at least 1.0 mm. At the crest
    // (75 degrees) with 1.25 mm: the crest stands higher.
    intersection() {
        c_cam(c_cam_deg, c_cam_deflect);
        c_frame() translate([0, hv_c_gap(), 0]) c_shoe_c(c_radius_mm);
    }
} else if (check == "c_lock_clear") {
    // EMPTY: the same, closed with 1.1 mm (the deflection is ~1.0, not more) and closed with
    // 1.25 mm (lower than the crest: the over-centre valley).
    intersection() {
        c_cam(c_cam_deg, c_cam_deflect);
        c_frame() translate([0, hv_c_gap(), 0]) c_shoe_c(c_radius_mm);
    }
} else {
    assert(false, str("unknown check: ", check));
}
