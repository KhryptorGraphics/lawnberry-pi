// CSG probes for the print-in-place throttle pushrod (throttle_pushrod.scad) and its linkage.
//
// Each probe intersects REAL built solids: EMPTY means no interference, NON-EMPTY (contact)
// means the named geometry carries material where the probe samples it. A contact probe is
// NOT proof of retention, clamp force or holding; those are coupon tests. Run one probe with
//   openscad --export-format binstl -o /dev/null -D 'check="name"' rod_checks.scad
// and treat any WARNING as a failure (an undefined name renders empty: a false pass).
//
// Frames: rod probes work in the rod's TUBE-AXIS frame at installed stations (see
// throttle_pushrod.scad); the capture's as-printed probes in the sleeve's own frame (mouth at
// z = 0); the linkage probes in the world frame through assemblies.scad.
// Locks: rod_joint 0 = joint A (spigot in socket), 1 = joint B (bar in socket); the cam is the
// length lock on the sliding sleeve. "Seated" = moved by the closed lever across the side play
// and on by the jaw's deflection (pip_rod_joints.scad).
include <parameters.scad>
use <throttle_pushrod.scad>
use <../pip_rod_joints.scad>
use <assemblies.scad>
use <fit_checks.scad>            // steering_envelope(), head_world(), throttle_linkage_at()
use <mg995_throttle_mount.scad>

check = "rod_capture_pip_fit";
link_variant = "E";
link_sweep_deg = 0;              // horn sweep about the neutral pose, degrees
rod_setting = rods_nominal_span_mm;  // pin-to-pin setting, mm
rod_shift = [0, 0, 1];           // forced displacement for captive/drive probes, mm
rod_joint = 0;                   // 0: joint A (servo/middle), 1: joint B (middle/bar)
rod_phi = 45;                    // lever angle: 0 as printed, 90 closed
rod_lock = "cam";                // jaw probes: "cam", "a" or "b"

// Plan unit vector of the rod's run for the selected variant (from the servo eye).
function rc_run() =
    [cos(run_angle_deg(link_variant)), sin(run_angle_deg(link_variant)), 0];
// Under the clamp reaction a closed lever slides outward on its pins by the bore's play.
function rc_play() = pip_get(rod_cam_spec(), "gap") * rod_lever_n();
function rc_spec() = rod_lock == "cam" ? rod_cam_spec() : rod_joint_spec(rod_lock == "a" ? 0 : 1);
// The sleeve at a setting moved a further `d` mm onto its lever beyond its seated pose (the bar
// d mm deeper into the jaw).
module rc_sleeve_far(length_mm, d) {
    translate(d * rod_lever_n()) rod_sleeve_at(length_mm, seat = true) rod_sleeve(lug = false);
}
// The cam lever at angle phi on the sleeve at a setting (rod frame).
module rc_cam_lever_at(length_mm, phi) { rod_sleeve_at(length_mm) rod_cam_lever(phi); }
// A U-post-sized pin (6.2 mm) through the throttle eye's plane at rod-local z.
module rc_eye_pin(z) {
    translate([0, 0, z]) rotate([0, 90, 0]) cylinder(d = 6.2, h = 6, center = true, $fn = 48);
}
// The member a lock clamps, at its SEATED pose, in its lock's frame (cam: sleeve frame, mouth
// at 0, the bar moved away from the lever; joints: rod frame).
module rc_member_seated() {
    if (rod_lock == "cam") translate(-pip_get(rod_cam_spec(), "seat") * rod_lever_n())
        translate([0, 0, -rod_bar_station(rod_setting)]) rod_bar();
    else rod_joint_spigot_seated(rod_lock == "a" ? 0 : 1);
}
module rc_jaw(closed) { if (rod_lock == "cam") rod_cam_jaw(closed); else rod_joint_jaw(rod_lock == "a" ? 0 : 1, closed); }
module rc_jaw_pads() { if (rod_lock == "cam") rod_cam_jaw_pads(); else rod_joint_jaw_pads(rod_lock == "a" ? 0 : 1); }
module rc_jaw_tongue(side, closed) {
    if (rod_lock == "cam") rod_cam_frame() pip_jaw_tongue(rod_cam_spec(), side, closed);
    else rod_joint_frame(rod_lock == "a" ? 0 : 1) pip_jaw_tongue(rc_spec(), side, closed);
}

// ---- Dispatch ----------------------------------------------------------------------------
if (check == "rod_capture_pip_fit") {
    // EMPTY: as printed (sleeve mouth down) the sleeve and bar are separate bodies, the lug in
    // the groove, the bar's ends clear of the mouth plane and the bore roof, the gap all round.
    intersection() {
        rod_sleeve();
        rod_bar();
    }
} else if (check == "rod_cam_pip_fit") {
    // EMPTY: the cam lever as printed clears the sleeve (cheeks, pins, window, jaw) and the bar.
    intersection() {
        rod_cam_lever(0);
        union() {
            rod_sleeve();
            rod_bar();
        }
    }
} else if (check == "rod_cam_captive") {
    // CONTACT, per direction: pushed rod_shift from its print pose, the cam lever meets the
    // sleeve's pins or cheeks, so it cannot leave the sleeve.
    intersection() {
        translate(rod_shift) rod_cam_lever(0);
        rod_sleeve();
    }
} else if (check == "rod_cam_swing_clear") {
    // EMPTY at each angle: swinging from open to closed, the cam lever never meets its own
    // housing (lobe in the window, arm outside the wall, landing on the face when closed).
    intersection() {
        rod_cam_lever(rod_phi);
        rod_sleeve();
    }
} else if (check == "rod_cam_open_clear") {
    // EMPTY at each setting: the open cam lever clears the bar, so the slide is free.
    intersection() {
        rc_cam_lever_at(rod_setting, 0);
        rod_bar_installed();
    }
} else if (check == "rod_cam_clamps") {
    // CONTACT at each setting: closed, and pushed outward by its pins' full play, the lever's
    // flat still reaches the bar with the jaw bent 1.02 mm (jaw_d - 0.18): >= 1.0 mm of stored
    // deflection across the whole travel.
    intersection() {
        translate(rc_play()) rod_sleeve_at(rod_setting, seat = true) rod_cam_lever(90);
        translate(0.18 * rod_lever_n()) rod_bar_installed();
    }
} else if (check == "rod_cam_overcentre") {
    // CONTACT: at its corner angle (corner_deg before closed) the lever reaches the bar set half
    // the bump deeper into the jaw than seated: the corner passes further than the flat.
    intersection() {
        translate(rc_play()) rod_sleeve_at(rod_setting, seat = true)
            rod_cam_lever(90 - pip_get(rod_cam_spec(), "corner_deg"));
        translate(-pip_get(rod_cam_spec(), "bump") / 2 * rod_lever_n()) rod_bar_installed();
    }
} else if (check == "rod_cam_rest") {
    // EMPTY: closed, the flat stops short of that same bar: the closed lever sits in a valley
    // behind the corner (over-centre), so opening it means bending the jaw a further bump.
    intersection() {
        translate(rc_play()) rod_sleeve_at(rod_setting, seat = true) rod_cam_lever(90);
        translate(-pip_get(rod_cam_spec(), "bump") / 2 * rod_lever_n()) rod_bar_installed();
    }
} else if (check == "rod_capture_range_clear") {
    // EMPTY at each setting: the sleeve (lug in the groove) clears the centred bar.
    intersection() {
        rod_sleeve_at(rod_setting) rod_sleeve();
        rod_bar_installed();
    }
} else if (check == "rod_capture_locked_clear") {
    // EMPTY at each setting: the sleeve seated by the closed cam, its jaw drawn bent, clears the
    // bar lifted 0.02 mm off the pads: only the pads (bent) bear; the relieved wall stands off.
    intersection() {
        rod_sleeve_at(rod_setting, seat = true) {
            difference() { rod_sleeve(); rod_cam_jaw(false); }
            rod_cam_jaw(true);
        }
        translate(0.02 * rod_lever_n()) rod_bar_installed();
    }
} else if (check == "rod_overlap_capture") {
    // CONTACT at each setting: the sleeve forced 1 mm past the overtravel catch (the lug's flat
    // face reaching the groove's far end) meets the bar.
    intersection() {
        translate([0, 0, rod_groove_ends()[1] - (rod_lug_u_mm() + rod_lug_len_mm()
                   + rod_bar_station(rod_setting)) + 1])
            rod_sleeve_at(rod_setting) rod_sleeve();
        rod_bar_installed();
    }
} else if (check == "rod_overlap_capture_reverse") {
    // CONTACT: retracted 1 mm past its 940 mm clearance, the sleeve's mouth meets socket B's
    // boss: the reverse stop (the groove's near end is a further catch before assembly).
    intersection() {
        translate([0, 0, -rod_mouth_clearance() - 1]) rod_sleeve_at(rods_span_min_mm) rod_sleeve();
        rod_middle_body();
    }
} else if (check == "rod_sleeve_clears_chain") {
    // EMPTY at each setting: the moving end (sleeve and closed cam lever) clears the middle
    // section and its closed joint lever.
    intersection() {
        rod_sleeve_at(rod_setting) { rod_sleeve(); rod_cam_lever(90); }
        union() {
            rod_middle_body();
            rod_joint_lever(1, 90);
        }
    }
} else if (check == "rod_jaw_preload") {
    // CONTACT, per lock: the seated member moved 0.98 mm back toward its lever still overlaps
    // the FREE jaw pads: the closed jaw is bent >= 1.0 mm (nominal 1.2).
    intersection() {
        rc_jaw_pads();
        translate((pip_get(rc_spec(), "jaw_d") - 0.22) * rod_lever_n()) rc_member_seated();
    }
} else if (check == "rod_jaw_open_clear") {
    // EMPTY, per lock: the member pushed only across its side play (lever open) clears the
    // free pads: the slide and the insertion are free.
    intersection() {
        rc_jaw_pads();
        translate((pip_get(rc_spec(), "jaw_d") + 0.02) * rod_lever_n()) rc_member_seated();
    }
} else if (check == "rod_jaw_tips_clear") {
    // EMPTY, per lock: the two tongues, both bent closed, stay apart (the centre slit stays
    // open, so the tongues bend independently).
    intersection() {
        rc_jaw_tongue(1, true);
        rc_jaw_tongue(-1, true);
    }
} else if (check == "rod_joint_pip_fit") {
    // EMPTY, per joint: the joint lever as printed clears its socket section.
    intersection() {
        rod_joint_lever(rod_joint, 0);
        rod_joint_socket_part(rod_joint);
    }
} else if (check == "rod_joint_captive") {
    // CONTACT, per joint and direction: pushed rod_shift from its print pose, the joint lever
    // meets its section's pins or cheeks.
    intersection() {
        translate(rod_shift) rod_joint_lever(rod_joint, 0);
        rod_joint_socket_part(rod_joint);
    }
} else if (check == "rod_joint_swing_clear") {
    // EMPTY, per joint and angle: the joint lever and its tooth swing from open to closed
    // without meeting the socket section (clamp window and tooth arc window).
    intersection() {
        rod_joint_lever(rod_joint, rod_phi);
        rod_joint_socket_part(rod_joint);
    }
} else if (check == "rod_joint_insert_clear") {
    // EMPTY, per joint: with the lever open the member slides fully home past it: the centred
    // member clears the socket section (jaw pads included) and the open lever.
    intersection() {
        rod_joint_spigot_part(rod_joint);
        union() {
            rod_joint_socket_part(rod_joint);
            rod_joint_lever(rod_joint, 0);
        }
    }
} else if (check == "rod_joint_locked_clear") {
    // EMPTY, per joint: the seated member, lifted 0.02 mm off the bent jaw, clears the socket
    // section with its jaw drawn bent: only the pads bear; the relieved wall stands off.
    intersection() {
        translate(0.02 * rod_lever_n()) rod_joint_spigot_seated(rod_joint);
        difference() { rod_joint_socket_part(rod_joint); rod_joint_jaw(rod_joint, false); }
    }
} else if (check == "rod_joint_clamps") {
    // CONTACT, per joint: closed and pushed outward by its pins' full play, the lever's flat
    // still reaches the member with the jaw bent 1.02 mm (jaw_d - 0.18).
    intersection() {
        translate(rc_play()) rod_joint_lever(rod_joint, 90);
        translate(0.18 * rod_lever_n()) rod_joint_spigot_seated(rod_joint);
    }
} else if (check == "rod_joint_tooth_engages") {
    // CONTACT, per joint: the closed tooth reaches below the seated member's face (into the
    // member's square envelope): it is in the pocket, not merely against the face.
    intersection() {
        rod_joint_tooth(rod_joint, 90);
        rod_seat(rod_joint_spec(rod_joint)) rod_spigot_envelope(rod_joint);
    }
} else if (check == "rod_joint_tooth_clear") {
    // EMPTY, per joint: the closed tooth clears the pocket in the seated member and the arc
    // window in the socket section.
    intersection() {
        rod_joint_tooth(rod_joint, 90);
        union() {
            rod_joint_spigot_seated(rod_joint);
            rod_joint_socket_part(rod_joint);
        }
    }
} else if (check == "rod_joint_blocks_withdrawal") {
    // CONTACT, per joint (and with the lever displaced along the rod, rod_shift): the seated
    // member pulled 1 mm out of its socket meets the closed tooth. The lock is positive.
    intersection() {
        translate(rod_shift) rod_joint_tooth(rod_joint, 90);
        translate([0, 0, 1]) rod_joint_spigot_seated(rod_joint);
    }
} else if (check == "rod_joint_blocks_rotation") {
    // CONTACT, per joint and direction: the member's envelope turned rod_phi degrees about the
    // rod axis meets the socket: the square keys the joint against rotation.
    intersection() {
        rotate([0, 0, rod_phi]) rod_spigot_envelope(rod_joint);
        rod_joint_socket_part(rod_joint);
    }
} else if (check == "rod_joint_tooth_bears_on_boss") {
    // CONTACT, per joint: the closed tooth dragged 1 mm toward the mouth by a withdrawing
    // member meets the inner wall of its arc window in the boss. The withdrawal load therefore
    // runs member -> tooth -> boss wall, not through the lever's pins.
    intersection() {
        translate([0, 0, 1]) rod_joint_tooth(rod_joint, 90);
        rod_joint_socket_part(rod_joint);
    }
} else if (check == "rod_span_reachable") {
    // EMPTY at each limit: a 6.2 mm post through rod-local z = setting passes the throttle
    // eye's 6.6 mm bore without touching the moving end: the eye is AT the setting.
    intersection() {
        rc_eye_pin(rod_setting);
        throttle_pushrod("throttle_end", length_mm = rod_setting);
    }
} else if (check == "rod_span_eye_located") {
    // CONTACT at each limit: the same post 1 mm further along meets the eye plate, so the
    // previous probe passes through the bore, not through empty space.
    intersection() {
        rc_eye_pin(rod_setting + 1);
        throttle_pushrod("throttle_end", length_mm = rod_setting);
    }
} else if (check == "linkage_servo_end_fit") {
    // EMPTY: the rod's servo section clears the horn interface, the mount stack and the
    // servo envelope at this horn sweep (rod direction held at neutral).
    intersection() {
        rod_servo_end(link_variant, link_sweep_deg);
        union() {
            horn_interface(link_variant, link_sweep_deg);
            mg995_throttle_mount("assembly");
            mg995_reference();
        }
    }
} else if (check == "linkage_servo_eye_lift") {
    // CONTACT: lifting the servo eye 1 mm meets its cap or upper clevis ear.
    intersection() {
        translate([0, 0, 1]) rod_servo_end(link_variant);
        horn_interface(link_variant);
    }
} else if (check == "linkage_servo_eye_pull") {
    // CONTACT: pulling the servo eye 1 mm along the run meets its pivot.
    intersection() {
        translate(rc_run()) rod_servo_end(link_variant);
        horn_interface(link_variant);
    }
} else if (check == "linkage_throttle_end_fit") {
    // EMPTY: the rod's moving end (sleeve, closed cam lever) clears the U fitting on its post.
    intersection() {
        rod_throttle_end_placed(link_variant);
        throttle_end(link_variant);
    }
} else if (check == "linkage_throttle_eye_lift") {
    // CONTACT: lifting the throttle eye 1 mm meets the U post's cap.
    intersection() {
        translate([0, 0, 1]) rod_throttle_end_placed(link_variant);
        throttle_end(link_variant);
    }
} else if (check == "linkage_throttle_eye_pull") {
    // CONTACT: pulling the throttle eye 1 mm back along the run meets the U post.
    intersection() {
        translate(-rc_run()) rod_throttle_end_placed(link_variant);
        throttle_end(link_variant);
    }
} else if (check == "linkage_vs_steering") {
    // EMPTY, per variant and horn sweep: the horn interface and the rod's servo section (with
    // its closed joint lever) clear the steering servo, its adapter and its pushrod sweep.
    intersection() {
        throttle_linkage_at(link_variant, link_sweep_deg);
        steering_envelope();
    }
} else if (check == "keeper_clears_horn") {
    // EMPTY, per variant and horn sweep: the horn interface (the X horn and the printed parts
    // that reach under it) clears the snap keeper bearing on the ears below it.
    intersection() {
        horn_interface(link_variant, link_sweep_deg);
        mg995_throttle_mount("assembly");
    }
} else if (check == "linkage_vs_head") {
    // EMPTY, per variant and horn sweep: the same linkage clears the head's rib, land, shelf
    // and cradle walls.
    intersection() {
        throttle_linkage_at(link_variant, link_sweep_deg);
        head_world();
    }
} else if (check == "rod_vs_steering") {
    // EMPTY, per variant: the WHOLE throttle rod, servo eye to throttle eye with all three
    // levers closed, clears the raised steering servo, its adapter and the falling steering
    // pushrod whose plan path it crosses. Slow: the real rod and three whole steering rods.
    intersection() {
        rod_run(link_variant);
        steering_envelope();
    }
} else {
    assert(false, str("unknown rod check: ", check));
}
