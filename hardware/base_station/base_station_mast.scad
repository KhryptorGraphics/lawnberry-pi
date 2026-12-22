// GNSS mast: a tool-free rail dock under the hinge side, with bolted tube joints.
// Process: PETG, 0.4 mm nozzle, 0.2 mm layers; strengthened 50 x 50 x 5 mm square tubes. The dock
// (2026-12-04) is sized for the owner's 1.0 mm nozzle and 0.5 mm layers: its walls and lips are >= 2 mm.
// Two horizontal tube sections feed the 40 mm-radius 90-degree elbow and vertical riser. The lower
// tube's 89 mm rail slides into a channel under the box floor and a thumb latch holds it; the rear
// spigot is cable-only.
// Weather: the conduit is outside the sealed box. It sheds rain (snap-on drip hat, drip seat
// under the riser) and drains through underside weeps and the open sheltered rear cable fitting.
// Bolt-joint and snap retention, wind/fatigue, cable OD and antenna fit are unqualified.

mast_segment_len_mm = 381;        // the extension and the riser are 15 in overall, exactly 381 mm
// Owner 2026-12-21: "the section of the mast that connects to the basestation box using the
// groove on the bottom of the box" 3 in longer. It grows at its front end: its rail, latch and
// lid stop stay where they are under the box, and the other sections move 76.2 mm further out.
mast_lower_len_mm = mast_segment_len_mm + 3 * 25.4;   // 18 in, 457.2 mm
mast_tube_w_mm = 50;              // strengthened square-hollow section
mast_tube_wall_mm = 5;
mast_tube_bore_mm = mast_tube_w_mm - 2 * mast_tube_wall_mm;
mast_spigot_w_mm = mast_tube_bore_mm - 0.8; // 0.4 mm clearance per face
mast_spigot_wall_mm = 3;
mast_spigot_len_mm = 30.2;
mast_snap_leaf_t_mm = 1.2;
mast_snap_leaf_w_mm = 5;
mast_snap_leaf_len_mm = 20;
mast_snap_tooth_mm = 0.8;
mast_snap_root_overlap_mm = 0.8; // Two nozzle widths embed snap ramps into their leaves.
mast_snap_tooth_z_mm = 20;
mast_socket_window_w_mm = 6;       // Rear cable fitting only.
mast_socket_window_h_mm = 4;
mast_socket_window_end_mm = 8;
mast_top_plug_est_d_mm = 10;       // ESTIMATE: straight SMA plug envelope (../mounts/antenna_mount.scad gn_plug_d)
mast_top_cable_d_mm = mast_top_plug_est_d_mm * 1.15; // +15%: clear width of the riser notch and hat duct
mast_top_notch_depth_mm = 12;      // U-notch in the riser's -x wall top; the cable passes under the hat plate
mast_hat_gap_mm = 2.5;             // skirt clearance off the riser keeps capillary rise to a few mm
mast_hat_skirt_t_mm = 2;
mast_hat_skirt_depth_mm = 26;      // skirt hangs this far below the riser top edge
mast_hat_plate_t_mm = 5;           // flat antenna platform
mast_hat_duct_depth_mm = 8;        // downward-opening cable duct; ASSUMES jacket OD <= 7.5 mm (unmeasured)
mast_hat_plate_w_mm = 2 * (mast_tube_w_mm / 2 + mast_hat_duct_depth_mm + mast_hat_skirt_t_mm + 5);
mast_hat_kerf_inset_mm = 2.5;      // drip kerf under the plate overhang
mast_hat_kerf_w_mm = 1.2;
mast_hat_kerf_d_mm = 1;
mast_hat_ring_wall_mm = 2.4;       // locating ring inside the riser bore keeps the skirt gap even
mast_hat_ring_depth_mm = 6;
mast_hat_tab_w_mm = 14;
mast_hat_tab_len_mm = 20;
mast_hat_tab_slot_mm = 0.8;
mast_hat_window_w_mm = 7;
mast_hat_catch_z_mm = -22;         // bump catch face, below the riser top
mast_hat_catch_gap_mm = 0.2;       // seated lift before a tab window meets its catch
mast_hat_bump_h_mm = mast_hat_gap_mm + 1;   // 1 mm engagement into the 2 mm tab
mast_hat_bump_half_w_mm = 5.5;
mast_hat_bump_ramp_mm = 4.5;
mast_hat_tab_defl_mm = mast_hat_bump_h_mm - mast_hat_gap_mm + 0.2;
mast_hat_window_h_mm = mast_hat_catch_gap_mm + mast_hat_bump_ramp_mm + 0.5;
mast_hat_lip_mm = 1.5;             // fingernail lip at each tab's free end
mast_root_cable_d_mm = 12;
mast_bend_offset_mm = 40;          // centreline radius for the 90-degree elbow
mast_elbow_outer_w_mm = mast_tube_w_mm + 12; // reinforced elbow shoulders and bend
mast_riser_drip_mm = 2;            // riser overhangs the elbow outlet seat, so it drips clear of the seam
mast_tube_x_mm = -70;               // lower tube axis (box frame); the tube runs under the box floor
mast_tube_z_mm = -25;               // its top face lies on the box bottom, z = 0
mast_root_y_mm = ib(port_rtk)[1];   // rear cable outlet; not structural
mast_elbow_out = [0, 1, 0];
mast_elbow_shoulder = [0, mast_bend_offset_mm, mast_bend_offset_mm];
mast_elbow_mid = [0, mast_bend_offset_mm * (1 - cos(45)),
                  mast_bend_offset_mm * sin(45)];
mast_elbow_root_overlap_mm = 1.0;  // Avoid face-only contact where both spigots meet the elbow shell.
// Side-to-side M4 through-bolt. A ramped web ties the spigot walls together around the hole.
mast_joint_hole_d_mm = 4.6;
mast_joint_bolt_y_mm = 12;
mast_joint_web_heel_mm = 5;
mast_joint_bolt_inset_mm = (mast_spigot_len_mm - mast_elbow_root_overlap_mm) / 2;
mast_cable_connector_d_mm = 18.4;
mast_elbow_throat_relief_mm = 0.4; // 0.2 mm per side to avoid a coincident outlet-bore seam.
mast_extension_body_len_mm = mast_segment_len_mm - mast_spigot_len_mm + mast_elbow_root_overlap_mm;
mast_horizontal_run_mm = mast_lower_len_mm + mast_extension_body_len_mm;
mast_joint_drain_d_mm = 3;

// ---- box-to-mast dock (2026-12-04) -------------------------------------------------------------
// Owner: the old connection "looks puny and like it might have a conflict problem with hinges".
// It was two 12 x 6 mm lugs on the hinge face inside the left knuckle set, and the carrier's
// sockets had to be cut round the knuckles. Now an 89 mm rail on the lower tube's top face slides
// into a channel moulded under the box floor. The channel enters through the 18 mm gap between the
// left set's base knuckles, under its lid knuckle. Seated, nothing of the dock stands in front of
// the hinge face above the box's bottom plane: it is clear of every knuckle span, of the lid, skirt
// and knuckle sweep over the full 0-184 deg swing, and of the pin's path (all gated).
// Box frame: x across (0 = centre), y back from the front face, z up from the box bottom. mm.
// A T-rail with two square hooks gives each side a flat bearing shelf, without wedging
// the channel walls outward. Center the 18 mm channel in the left hinge gap.
mast_dock_x_mm = -62;
mast_dock_root_hw_mm = 6;
mast_dock_hook_z_mm = 5.3;          // 4.8 mm lip under each hook after running clearance
mast_dock_hook_mm = 2.5;            // overhang on each side of the rail
mast_dock_h_mm = 10.2;
mast_dock_c_mm = 0.5;               // running clearance (1.0 mm nozzle)
mast_dock_roof_c_mm = 0.8;
mast_dock_roof_t_mm = 4;
mast_dock_embed_mm = 0.8;           // rail root fused into the tube top
mast_dock_y0_mm = 1;                // rail front end, seated: 1 mm behind the front face
mast_dock_len_mm = 89;              // ends short of the root spigot's top window
mast_dock_end_c_mm = 0.4;           // seated gap to the channel's closed end: the push stop
mast_dock_pad_wall_mm = 5;
mast_dock_lead_mm = 2;              // lead-in taper at the rail's back end
mast_dock_y1_mm = mast_dock_y0_mm + mast_dock_len_mm;
mast_dock_end_y_mm = mast_dock_y1_mm + mast_dock_end_c_mm;
mast_dock_neck_clear_hw_mm = mast_dock_root_hw_mm + mast_dock_c_mm;
mast_dock_void_hw_mm = mast_dock_neck_clear_hw_mm + mast_dock_hook_mm;
mast_dock_void_top_mm = mast_dock_h_mm + mast_dock_roof_c_mm;
mast_dock_pad_top_mm = mast_dock_void_top_mm + mast_dock_roof_t_mm;
mast_dock_pad_x0_mm = mast_dock_x_mm - mast_dock_void_hw_mm - mast_dock_pad_wall_mm;
mast_dock_pad_x1_mm = mast_dock_x_mm + mast_dock_void_hw_mm + mast_dock_pad_wall_mm;
mast_dock_pad_y1_mm = mast_dock_end_y_mm + mast_dock_pad_wall_mm;
mast_dock_pilot_floor_mm = mast_dock_void_top_mm + 2.2;  // standoff pilots over the channel stop here

// Thumb latch: a 6 x 2 mm spring finger along the lower tube's top -x edge,
// rooted 23 mm behind the front face. Its 0.8 mm tooth snaps into a pocket
// under the box's front-left corner; its front 8 mm stands out in front of the box, left of the
// hinge knuckle span, as the press tab. It sits in a rabbet open to the top and to the tube's -x
// face, so it drains sideways; a pad inside the lumen keeps 2 mm under the rabbet.
mast_latch_w_mm = 6;
mast_latch_t_mm = 2;
mast_latch_top_mm = -0.1;          // finger top, 0.1 mm under the tube top: it never rubs the box
mast_latch_x0_mm = mast_tube_x_mm - mast_tube_w_mm / 2;   // flush with the tube's -x face
mast_latch_tooth_mm = 0.8;
mast_latch_catch_y_mm = 4;          // tooth catch face
mast_latch_flat_mm = 0.6;
mast_latch_ramp_deg = 35;           // lead-in, met by the box's bottom front edge
mast_latch_root_y_mm = 23;
mast_latch_tab_y_mm = -8;           // tab front: behind the lid's front edge even at 184 deg
mast_latch_press_y_mm = -5;         // where the thumb presses
mast_latch_gap_mm = 0.6;            // finger side clearance
mast_latch_play_mm = 0.3;           // seated catch-face play
mast_latch_pocket_c_mm = 0.3;       // pocket clearance round the tooth
mast_latch_floor_box_mm = -3.8;     // rabbet floor under the box ...
mast_latch_floor_tab_mm = -4.6;     // ... and in front of it
mast_latch_rabbet_y0_mm = -10;
mast_latch_drop_mm = mast_latch_tooth_mm + 0.1;          // released: tooth top 0.1 under the box
mast_latch_tooth_y1_mm = mast_latch_catch_y_mm + mast_latch_flat_mm
    + (mast_latch_tooth_mm + 0.1) / tan(mast_latch_ramp_deg);
mast_latch_xi_mm = mast_latch_x0_mm + mast_latch_w_mm + mast_latch_gap_mm;  // rabbet wall foot
// Cantilever from the root, tooth at L_k, thumb at L_p, tab front at L_f, box front face at L_0.
// Pressed at L_p, the finger at L deflects L^2 (3 L_p - L) / (2 L_p^3) of the thumb's travel.
mast_latch_Lk = mast_latch_root_y_mm - (mast_latch_catch_y_mm + mast_latch_flat_mm / 2);
mast_latch_Lp = mast_latch_root_y_mm - mast_latch_press_y_mm;
mast_latch_Lf = mast_latch_root_y_mm - mast_latch_tab_y_mm;
mast_latch_L0 = mast_latch_root_y_mm;
function mast_latch_shape(L) = pow(L, 2) * (3 * mast_latch_Lp - L) / (2 * pow(mast_latch_Lp, 3));
mast_latch_press_mm = mast_latch_drop_mm / mast_latch_shape(mast_latch_Lk);
mast_latch_front_mm = mast_latch_press_mm
    * (1 + 1.5 * (mast_latch_press_y_mm - mast_latch_tab_y_mm) / mast_latch_Lp);
mast_latch_strain_in = 1.5 * mast_latch_t_mm * mast_latch_tooth_mm / pow(mast_latch_Lk, 2);
mast_latch_strain_press = 1.5 * mast_latch_t_mm * mast_latch_press_mm / pow(mast_latch_Lp, 2);
// Probes turn the pressed finger rigidly about its root: more travel near the root than bending
// gives, so the rabbet gate is conservative.
mast_latch_tooth_deg = asin(mast_latch_drop_mm / mast_latch_Lk);
mast_latch_full_deg = atan(mast_latch_front_mm / mast_latch_Lf);

// Lid stop. Not part of the dock: it has to stand in the lid's sweep. A wedge on the tube top
// about 35 mm in front of the hinge face meets the lid's top face 8.5 mm behind its front edge.
// 2026-12-15: sized for the 46 mm box (z_a - rim_dz) so the printed mast stays as it is. The
// 2.5 x deeper box's hinge stands rim_dz higher; its lid passes over the wedge to its own ~190 deg
// stop, clear of the whole mast (probe_base_station.py checks 0-184 deg).
mast_stop_deg = 129.2;              // first contact on the 46 mm box
mast_stop_t_mm = 12;                // contact point on the lid top, from the axis foot (closed y = 4)
mast_stop_y_mm = y_a + mast_stop_t_mm * cos(mast_stop_deg) - (Hb + t_l - z_a) * sin(mast_stop_deg);
mast_stop_z_mm = z_a - rim_dz + mast_stop_t_mm * sin(mast_stop_deg)
    + (Hb + t_l - z_a) * cos(mast_stop_deg);
mast_stop_x1_mm = -58;
mast_stop_top_w_mm = 6;
mast_stop_depth_mm = 10;
mast_stop_flank_deg = 43;

// The 2026-11-27 dock, kept only as the knuckle gate's negative control and for the strength
// comparison: two 12 x 9.5 x 6 mm lugs on the hinge face (6 mm exposed), 45 mm apart.
mast_old_lug_w_mm = 12;
mast_old_lug_exposed_mm = 6;
mast_old_lug_h_mm = 6;
mast_old_lug_x_mm = [-85, -40];

// ---- dock loads and capacities: calculated, not tested -----------------------------------------
// Design gust 35 m/s (126 km/h) on the mast, q = 0.5 rho V^2. Cd 2.0 on the square tubes, elbow
// and hat, 1.2 on the antenna (ASSUMED 70 dia x 25 mm). Dead load: the 16.5 N at 550 mm the mount
// is sized for (mount_interface.scad). Allowables as the mount's: 40 MPa along the layers, 12 in
// tension and 8 in shear across them; shear along them taken as 20.
mast_wind_ms = 35;
mast_wind_q = 0.5 * 1.225 * pow(mast_wind_ms, 2) * 1e-6;   // N/mm^2
mast_ant_d_mm = 70;
mast_ant_h_mm = 25;
mast_ref_y = mast_dock_y0_mm;                    // moments about the rail's front end
mast_elbow_y = mast_root_y_mm - mast_horizontal_run_mm;
mast_riser_y = mast_elbow_y - mast_bend_offset_mm;
mast_riser_z0 = mast_tube_z_mm + mast_bend_offset_mm;
mast_riser_top = mast_riser_z0 + mast_segment_len_mm;
// [area, Cd, y, z] side-on; the horizontal run is exposed from the box front face to the elbow.
mast_wind_side = [
    [-mast_elbow_y * mast_tube_w_mm, 2.0, mast_elbow_y / 2, mast_tube_z_mm],
    [pow(mast_elbow_outer_w_mm, 2), 2.0, mast_elbow_y - mast_bend_offset_mm / 2,
     mast_tube_z_mm + mast_bend_offset_mm / 2],
    [mast_tube_w_mm * mast_segment_len_mm, 2.0, mast_riser_y, mast_riser_z0 + mast_segment_len_mm / 2],
    [mast_hat_plate_w_mm * (mast_hat_plate_t_mm + mast_hat_skirt_depth_mm), 2.0, mast_riser_y,
     mast_riser_top + (mast_hat_plate_t_mm - mast_hat_skirt_depth_mm) / 2],
    [mast_ant_d_mm * mast_ant_h_mm, 1.2, mast_riser_y,
     mast_riser_top + mast_hat_plate_t_mm + mast_ant_h_mm / 2]];
mast_wind_fa = [for (i = [1 : len(mast_wind_side) - 1]) mast_wind_side[i]];   // run end-on
function mast_sum(v, i = 0) = i >= len(v) ? 0 : v[i] + mast_sum(v, i + 1);
function mast_force(p) = mast_wind_q * p[1] * p[0];
mast_side_N = mast_sum([for (p = mast_wind_side) mast_force(p)]);
mast_yaw = mast_sum([for (p = mast_wind_side) mast_force(p) * (mast_ref_y - p[2])]);   // N mm
mast_roll = mast_sum([for (p = mast_wind_side) mast_force(p) * p[3]]);                // about z = 0
mast_pull = mast_sum([for (p = mast_wind_fa) mast_force(p)]);
mast_pitch_wind = mast_sum([for (p = mast_wind_fa) mast_force(p) * p[3]]);
mast_pitch_dead = mi_mast_N * (mast_ref_y - (Do - mi_mast_v));
// New dock. Yaw: the rail root in shear across the tube's layers, as a couple along its length.
// Pitch: the hook pulls down near the front and the tube top bears on the floor behind, triangular
// (peak 3 M / L^2 per mm). Count only one hook, not twice its capacity. For roll, the hook
// on the lifting side bears against the opposite tube edge. Use the shorter of the two arms.
mast_t_in = mi_s_in / 2;
mast_dock_lip_t = mast_dock_hook_z_mm - mast_dock_c_mm;
mast_dock_head_t = mast_dock_h_mm - mast_dock_hook_z_mm;
mast_dock_cap_yaw = mi_t_il * 2 * mast_dock_root_hw_mm * pow(mast_dock_len_mm, 2) / 6;
mast_dock_q = min(mi_t_il * mast_dock_lip_t,
                  mi_s_in * pow(mast_dock_lip_t, 2) / (6 * (mast_dock_hook_mm / 2 + mast_dock_c_mm)),
                  mi_t_il * mast_dock_head_t,
                  mi_s_il * pow(mast_dock_head_t, 2) / (6 * mast_dock_hook_mm / 2));
mast_roll_lever = mast_tube_w_mm / 2 + mast_dock_root_hw_mm + mast_dock_hook_mm / 2
    - abs(mast_dock_x_mm - mast_tube_x_mm);
mast_dock_cap_pitch = mast_dock_q * pow(mast_dock_len_mm, 2) / 3;
mast_dock_cap_roll = mast_dock_q * mast_dock_len_mm * mast_roll_lever;
mast_q_side = 3 * mast_pitch_dead / pow(mast_dock_len_mm, 2)
    + mast_roll / (mast_roll_lever * mast_dock_len_mm);
mast_q_fa = 3 * (mast_pitch_dead + mast_pitch_wind) / pow(mast_dock_len_mm, 2);
mast_latch_cap = min(
    mast_t_in * mast_latch_w_mm * (mast_latch_tooth_y1_mm - mast_latch_catch_y_mm),   // tooth root
    mi_s_in * mast_latch_w_mm * mast_latch_tooth_mm,                                  // tooth face
    mi_t_il * (mast_latch_w_mm + 2 * mast_latch_pocket_c_mm)                          // pocket wall
        * (mast_latch_catch_y_mm - mast_latch_play_mm)
        + 2 * mast_t_in * (mast_latch_catch_y_mm - mast_latch_play_mm)
        * (mast_latch_tooth_mm + mast_latch_pocket_c_mm),
    mi_s_in * mast_latch_w_mm * mast_latch_t_mm);                                     // finger
mast_dock_m = [mast_dock_cap_yaw / mast_yaw, mast_dock_q / mast_q_side, mast_dock_q / mast_q_fa,
               mast_latch_cap / mast_pull];
// Old dock, same allowables. Box side: the lug roots, 12 x 6 at the wall face; the keeper lips,
// 8.8 x 0.8. Carrier side, printed sideways like the new rail: the right socket's 22.9 mm,
// 12 x 20 mm arm bending across the layers; the left socket's 5.5 mm roof over its 12.8 mm slot.
mast_old_pull = 2 * mi_t_il * 8.8 * 0.8;
mast_old_cap_yaw = 2 * mi_s_in * mast_old_lug_h_mm * pow(mast_old_lug_w_mm, 2) / 6
    + mast_old_pull / 2 * (mast_old_lug_x_mm[1] - mast_old_lug_x_mm[0]);   // upper bound
mast_old_lug_v = mi_t_il * mast_old_lug_w_mm * mast_old_lug_h_mm;
mast_old_v = [min(mast_old_lug_v, mi_s_il * (6.8 * pow(5.5, 2) / 6) / (12.8 / 12)),
              min(mast_old_lug_v, mi_s_il * (20 * pow(12, 2) / 6) / 22.9)];
mast_old_cap_pitch = (mast_old_v[0] + mast_old_v[1]) * 2 / 3 * (mast_root_y_mm + 3);
mast_old_cap_roll = min(mast_old_v[0] * (mast_tube_x_mm + mast_tube_w_mm / 2 - mast_old_lug_x_mm[0]),
                        mast_old_v[1] * (mast_old_lug_x_mm[1] - (mast_tube_x_mm - mast_tube_w_mm / 2)));
mast_old_m = [mast_old_cap_yaw / mast_yaw,
              1 / (mast_pitch_dead / mast_old_cap_pitch + mast_roll / mast_old_cap_roll),
              mast_old_cap_pitch / (mast_pitch_dead + mast_pitch_wind), mast_old_pull / mast_pull];
// Wind speed at which a wind-only margin reaches 1 (yaw, pull-off).
function mast_v_limit(m) = mast_wind_ms * sqrt(m);
function mast_r(x, d = 10) = round(x * d) / d;
echo(str("DOCKLOADS at ", mast_wind_ms, " m/s plus the dead load: yaw ", mast_r(mast_yaw / 1000),
         " N m, roll ", mast_r(mast_roll / 1000), " N m, pitch ",
         mast_r((mast_pitch_dead + mast_pitch_wind) / 1000), " N m (dead ",
         mast_r(mast_pitch_dead / 1000), "), side ", mast_r(mast_side_N), " N, pull-off ",
         mast_r(mast_pull), " N"));
echo(str("DOCK rail ", mast_dock_len_mm, " mm, hook line ", mast_r(mast_dock_q), " N/mm: yaw ",
         mast_r(mast_dock_cap_yaw / 1000), " N m, pitch ", mast_r(mast_dock_cap_pitch / 1000),
         " N m, roll ", mast_r(mast_dock_cap_roll / 1000), " N m, latch ", round(mast_latch_cap),
         " N; margins yaw ", mast_r(mast_dock_m[0], 100), ", side ", mast_r(mast_dock_m[1], 100),
         ", fore-aft ", mast_r(mast_dock_m[2], 100), ", pull-off ", mast_r(mast_dock_m[3], 100),
         "; yaw limit ", round(mast_v_limit(mast_dock_m[0])), " m/s; latch strain ",
         mast_r(100 * mast_latch_strain_in, 100), " % riding in, ",
         mast_r(100 * mast_latch_strain_press, 100), " % pressed (thumb ", mast_r(mast_latch_press_mm, 100),
         " mm)"));
echo(str("OLDDOCK yaw ", mast_r(mast_old_cap_yaw / 1000), " N m, pitch ",
         mast_r(mast_old_cap_pitch / 1000), " N m, roll ", mast_r(mast_old_cap_roll / 1000),
         " N m, latch ", round(mast_old_pull), " N; margins yaw ", mast_r(mast_old_m[0], 100),
         ", side ", mast_r(mast_old_m[1], 100), ", fore-aft ", mast_r(mast_old_m[2], 100),
         ", pull-off ", mast_r(mast_old_m[3], 100), "; yaw limit ",
         round(mast_v_limit(mast_old_m[0])), " m/s"));
echo(str("LIDSTOP ", mast_stop_deg, " deg at y=", mast_r(mast_stop_y_mm, 100), " z=",
         mast_r(mast_stop_z_mm, 100)));
// probe_base_station.py reads the dock gates' press angle and insertion / release drags here.
echo(str("DOCKGATE press=", mast_latch_full_deg, " insert=", mast_dock_len_mm + 3,
          " release=", mast_latch_root_y_mm + 2));

// dock checks
for (xc = hinge_x, s = base_segs(xc))
    assert(mast_dock_x_mm + mast_dock_void_hw_mm <= s[0] - 0.8
           || mast_dock_x_mm - mast_dock_void_hw_mm >= s[1] + 0.8, "dock channel cuts a base knuckle");
assert(mast_latch_x0_mm + mast_latch_w_mm <= hinge_x[0] - set_half - 1,
       "latch tab inside the left knuckle span");
assert(mast_dock_y1_mm <= mast_root_y_mm - mast_socket_window_end_mm - mast_socket_window_h_mm - 1,
       "rail covers the root spigot's top window");
assert(mast_dock_x_mm - mast_dock_root_hw_mm - (mast_latch_xi_mm - mast_latch_floor_box_mm) >= 2,
       "rail root on the latch rabbet");
assert(mast_dock_lip_t >= 2 && mast_dock_head_t >= 2 && mast_latch_w_mm >= 2 && mast_latch_t_mm >= 2
       && mast_dock_roof_t_mm >= 2 && mast_dock_pad_wall_mm >= 2
       && t_f - mast_latch_tooth_mm - mast_latch_pocket_c_mm >= 2,
       "dock wall, lip or finger under two 1.0 mm nozzle widths");
assert(max(mast_latch_strain_in, mast_latch_strain_press) <= 0.012, "latch finger strain over 1.2 %");
assert(mast_latch_top_mm - mast_latch_t_mm - mast_latch_press_mm * mast_latch_shape(mast_latch_L0)
       >= mast_latch_floor_box_mm + 0.3
       && mast_latch_top_mm - mast_latch_t_mm - mast_latch_L0 * tan(mast_latch_full_deg)
          >= mast_latch_floor_box_mm + 0.2
       && mast_latch_top_mm - mast_latch_t_mm - mast_latch_front_mm >= mast_latch_floor_tab_mm + 0.3,
       "pressed latch finger bottoms in its rabbet");
assert(min(mast_dock_m) >= 2, "dock margin under 2 at the design gust");
assert(mast_stop_x1_mm - mast_stop_top_w_mm - (mast_stop_z_mm + 0.5) / tan(mast_stop_flank_deg)
       >= mast_tube_x_mm - mast_tube_w_mm / 2 + 2 && mast_stop_x1_mm <= mast_tube_x_mm + mast_tube_w_mm / 2,
       "lid stop off the tube top");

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

// A teardrop roof preserves the round M4 clearance without bridging above the bore.
module mast_joint_across_x(z, side = 1)
    along_x(-mast_tube_w_mm / 2 - 4, mast_tube_w_mm + 8)
        translate([side * mast_joint_bolt_y_mm, z]) children();

module mast_joint_bolt_hole(z, side = 1) mast_joint_across_x(z, side) hull() {
    circle(d = mast_joint_hole_d_mm, $fn = 64);
    translate([0, mast_joint_hole_d_mm / sqrt(2) - 0.01]) square(0.02, center = true);
}

module mast_spigot_bolt_web(z) {
    half_w = mast_spigot_w_mm / 2;
    y0 = mast_joint_bolt_y_mm - mast_joint_web_heel_mm;
    y1 = half_w - mast_spigot_wall_mm + 0.35;
    ramp = y1 - y0;
    along_x(-half_w + 0.01, mast_spigot_w_mm - 0.02)
        polygon([[y1, z - 4 - ramp], [y1, z + 4 + ramp], [y0, z + 4], [y0, z - 4]]);
}

module mast_spigot(root_exit = false) {
    half_w = mast_spigot_w_mm / 2;
    bore = mast_spigot_w_mm - 2 * mast_spigot_wall_mm;
    difference() {
        union() {
            difference() {
                union() {
                    hull() {
                        mast_cross_slice([0, 0, 0], 0, mast_spigot_w_mm - 2);
                        mast_cross_slice([0, 0, 1.5], 0, mast_spigot_w_mm);
                    }
                    translate([-half_w, -half_w, 1.49])
                        cube([mast_spigot_w_mm, mast_spigot_w_mm, mast_spigot_len_mm - 1.49]);
                }
                translate([-bore / 2, -bore / 2, -1])
                    cube([bore, bore, mast_spigot_len_mm + 2]);
            }
            if (!root_exit) mast_spigot_bolt_web(mast_joint_bolt_inset_mm);
        }
        if (root_exit) {
            // Only the sheltered cable fitting retains its original snap leaves.
            for (side = [-1, 1]) {
                translate([-3.2, side > 0 ? half_w - mast_spigot_wall_mm - 0.7 : -half_w - 0.1,
                           5])
                    cube([6.4, mast_spigot_wall_mm + 0.9, mast_spigot_len_mm - 4]);
                translate([-3.2, side > 0 ? half_w - mast_spigot_wall_mm : -half_w - 0.1,
                           mast_snap_tooth_z_mm - 1])
                    cube([6.4, mast_spigot_wall_mm + 0.2, 2]);
            }
            translate([mast_spigot_w_mm / 2 - 4, 0, mast_spigot_len_mm - 4])
                rotate([0, 90, 0]) cylinder(d = mast_root_cable_d_mm, h = 16, center = true, $fn = 32);
        } else mast_joint_bolt_hole(mast_joint_bolt_inset_mm);
    }
    if (root_exit)
        for (side = [-1, 1]) mast_mirror_y(side)
            rotate([0, 0, 90]) mast_spigot_leaf_positive();
}

// ---- box-to-mast dock geometry (parameters above) ----------------------------------------------
// 2D (x, z) children extruded along +y from y, over yl; the second centres x on the rail axis.
module mast_y_prism(y, yl) translate([0, y + yl, 0]) rotate([90, 0, 0]) linear_extrude(yl) children();
module mast_dock_prism(y, yl) translate([mast_dock_x_mm, 0, 0]) mast_y_prism(y, yl) children();

// Overlapping neck and full-width head, with the rear ends eased for insertion.
module mast_dock_profile(head, inset = 0) {
    a = mast_dock_root_hw_mm + (head ? mast_dock_hook_mm : 0) - inset;
    z0 = head ? mast_dock_hook_z_mm + inset : -mast_dock_embed_mm;
    translate([-a, z0]) square([2 * a, mast_dock_h_mm - inset - z0]);
}
// Sweep extends the front end to represent the whole insertion path.
module mast_dock_rail(sweep = 0) for (head = [false, true]) {
    y1 = mast_dock_y1_mm;
    lead = mast_dock_lead_mm;
    hull() {
        mast_dock_prism(mast_dock_y0_mm - sweep, 0.01) mast_dock_profile(head);
        mast_dock_prism(y1 - lead - (head ? 1 : 0), 0.01) mast_dock_profile(head);
        mast_dock_prism(y1 - (head ? lead : 0.01), 0.01) mast_dock_profile(head, 0.8);
    }
}

// Box half: the channel (open at the front face and the bottom) and the latch pocket, cut from the
// base; the floor pad that roofs the channel inside the box.
module mast_dock_channel_2d() {
    a = mast_dock_neck_clear_hw_mm;
    b = mast_dock_void_hw_mm;
    lip = mast_dock_lip_t;
    t = mast_dock_void_top_mm;
    polygon([[-a, -1], [a, -1], [a, lip], [b, lip], [b, t], [-b, t], [-b, lip], [-a, lip]]);
}
module mast_latch_pocket()
    translate([mast_latch_x0_mm - mast_latch_pocket_c_mm, mast_latch_catch_y_mm - mast_latch_play_mm, -1])
        cube([mast_latch_w_mm + 2 * mast_latch_pocket_c_mm,
              mast_latch_tooth_y1_mm + 0.4 - (mast_latch_catch_y_mm - mast_latch_play_mm),
              1 + mast_latch_tooth_mm + mast_latch_pocket_c_mm]);
module mast_box_dock_cuts() if (!coupon) {
    mast_dock_prism(-1, mast_dock_end_y_mm + 1) mast_dock_channel_2d();
    mast_latch_pocket();
}
module mast_box_dock_pad() if (!coupon)
    translate([mast_dock_pad_x0_mm, t_w - 0.01, t_f - 0.01])
        cube([mast_dock_pad_x1_mm - mast_dock_pad_x0_mm, mast_dock_pad_y1_mm - t_w + 0.01,
              mast_dock_pad_top_mm - t_f + 0.01]);

// Tube half, installed: the latch finger (k = 0 bar with the tab, 1 tooth). deg turns it down
// about its root, as pressed; sweep drags it forward (release and insertion paths). Without its
// root block (root = false) the bar stops 1 mm short of the root, for the free-span gate.
module mast_latch_turn(deg)
    translate([0, mast_latch_root_y_mm, -mast_latch_t_mm / 2]) rotate([deg, 0, 0])
        translate([0, -mast_latch_root_y_mm, mast_latch_t_mm / 2]) children();
module mast_latch_piece(k, root = true) {
    if (k == 0) translate([mast_latch_x0_mm, mast_latch_tab_y_mm, mast_latch_top_mm - mast_latch_t_mm])
        cube([mast_latch_w_mm, mast_latch_root_y_mm - (root ? 0 : 1) - mast_latch_tab_y_mm,
              mast_latch_t_mm]);
    else along_x(mast_latch_x0_mm, mast_latch_w_mm) polygon([   // its foot 0.5 mm into the bar
        [mast_latch_catch_y_mm, mast_latch_top_mm - 0.5],
        [mast_latch_catch_y_mm, mast_latch_tooth_mm],
        [mast_latch_catch_y_mm + mast_latch_flat_mm, mast_latch_tooth_mm],
        [mast_latch_tooth_y1_mm, -0.1], [mast_latch_tooth_y1_mm, mast_latch_top_mm - 0.5]]);
}
module mast_latch_root()
    translate([mast_latch_x0_mm, mast_latch_root_y_mm - 0.5, mast_latch_top_mm - mast_latch_t_mm])
        cube([mast_latch_w_mm, 1.5, mast_latch_t_mm]);
module mast_latch_finger(deg = 0, sweep = 0, root = true) {
    for (k = [0, 1]) hull() {
        mast_latch_turn(deg) mast_latch_piece(k, root);
        translate([0, -sweep, 0]) mast_latch_turn(deg) mast_latch_piece(k, root);
    }
    if (root) mast_latch_root();
}
// The free span through its whole travel, from rest to pressed deg.
module mast_latch_finger_swept(deg)
    for (k = [0, 1]) hull() {
        mast_latch_piece(k, false);
        mast_latch_turn(deg) mast_latch_piece(k, false);
    }
// The rabbet the finger lies in: open to the top and to the tube's -x face; its inner wall leans
// 45 deg so it prints as a 45 deg overhang over the finger.
module mast_latch_rabbet()
    for (s = [[mast_latch_rabbet_y0_mm, 0.01, mast_latch_floor_tab_mm],
              [0, mast_latch_root_y_mm, mast_latch_floor_box_mm]])
        mast_y_prism(s[0], s[1] - s[0]) polygon([[mast_latch_x0_mm - 1, s[2]], [mast_latch_xi_mm, s[2]],
            [mast_latch_xi_mm + 1 - s[2], 1], [mast_latch_x0_mm - 1, 1]]);
module mast_latch_lumen_pad() {
    x0 = mast_tube_x_mm - mast_tube_bore_mm / 2 - 0.1;
    y0 = mast_latch_rabbet_y0_mm - 2;
    z0 = mast_latch_floor_tab_mm - 2;
    translate([x0, y0, z0])
        cube([mast_latch_xi_mm + 8 - x0, mast_latch_root_y_mm + 3 - y0, -mast_tube_wall_mm + 0.1 - z0]);
}
module mast_stop_horn() {
    x0t = mast_stop_x1_mm - mast_stop_top_w_mm;
    x0b = x0t - (mast_stop_z_mm + 0.5) / tan(mast_stop_flank_deg);
    mast_y_prism(mast_stop_y_mm - mast_stop_depth_mm, mast_stop_depth_mm) polygon([
        [x0b, -0.5], [mast_stop_x1_mm, -0.5], [mast_stop_x1_mm, mast_stop_z_mm], [x0t, mast_stop_z_mm]]);
}

// Everything that docks, as installed: the rail and latch (tube half) and the floor pad (box half).
module mast_dock_installed() { mast_dock_rail(); mast_latch_finger(); mast_box_dock_pad(); }
// The old dock's lugs (negative control only).
module mast_old_box_lugs()
    for (x = mast_old_lug_x_mm) translate([x - mast_old_lug_w_mm / 2, -mast_old_lug_exposed_mm, 0])
        cube([mast_old_lug_w_mm, mast_old_lug_exposed_mm + t_w, mast_old_lug_h_mm]);
// Hinge keep-out: each knuckle set's span in front of the hinge face (and 0.6 mm into it, where
// the base knuckles root), from just above the box's bottom plane to above the knuckles; and the
// hinge pin's path, from a full pin length beyond its head to past its barb.
module mast_dock_hinge_keepout() {
    for (xc = hinge_x) translate([xc - set_half - 1, y_a - R_n - 1, 0.05])
        cube([2 * set_half + 2, R_n + 1 - y_a + 0.6, z_a + R_n + 1 - 0.05]);
    x0 = hp_x0 - hp_len - 10;
    x1 = hp_x1 + hp_barb_len + 10;
    translate([x0, y_a, z_a]) rotate([0, 90, 0]) cylinder(d = hp_head_d + 2, h = x1 - x0, $fn = 32);
}

module mast_root_socket_cuts() {
    for (side = [-1, 1]) mast_mirror_y(side)
        translate([-mast_socket_window_w_mm / 2, mast_tube_bore_mm / 2 - 0.1,
                   mast_socket_window_end_mm])
            cube([mast_socket_window_w_mm, mast_tube_wall_mm + 0.2, mast_socket_window_h_mm]);
    translate([mast_tube_w_mm / 2 - 3, 0, 4])
        rotate([0, 90, 0]) cylinder(d = mast_root_cable_d_mm, h = 16, center = true, $fn = 32);
}

// The old release window also drained the tube. Put its replacement weep on the underside,
// beyond the spigot tip so the seated spigot cannot block it.
module mast_horizontal_drain(len_mm, d = mast_joint_drain_d_mm)
    translate([0, -mast_tube_w_mm / 2 - 1, len_mm - mast_spigot_len_mm - 4])
        rotate([-90, 0, 0]) cylinder(d = d, h = mast_tube_wall_mm + 2, $fn = 32);

module mast_horizontal_socket_cuts(len_mm) {
    mast_joint_bolt_hole(len_mm - mast_joint_bolt_inset_mm);
    mast_horizontal_drain(len_mm);
}

module mast_tube_piece(len_mm = mast_segment_len_mm) difference() {
    translate([-mast_tube_w_mm / 2, -mast_tube_w_mm / 2, 0])
        cube([mast_tube_w_mm, mast_tube_w_mm, len_mm]);
    translate([-mast_tube_bore_mm / 2, -mast_tube_bore_mm / 2, -1])
        cube([mast_tube_bore_mm, mast_tube_bore_mm, len_mm + 2]);
    children();
}

module mast_elbow90() {
    p1 = mast_elbow_shoulder;
    p_mid = mast_elbow_mid;
    spigot_bore = mast_spigot_w_mm - 2 * mast_spigot_wall_mm;
    seat_w = mast_tube_w_mm - 2 * mast_riser_drip_mm;
    in_grow = (mast_elbow_outer_w_mm - mast_tube_w_mm) / 2;  // 45-degree, print-safe flares
    out_grow = (mast_elbow_outer_w_mm - seat_w) / 2;
    tip_out = [p1[0] + mast_spigot_len_mm * mast_elbow_out[0],
               p1[1] + mast_spigot_len_mm * mast_elbow_out[1],
               p1[2] + mast_spigot_len_mm * mast_elbow_out[2]];
    outlet_origin = [tip_out[0] - mast_elbow_root_overlap_mm * mast_elbow_out[0],
                     tip_out[1] - mast_elbow_root_overlap_mm * mast_elbow_out[1],
                     tip_out[2] - mast_elbow_root_overlap_mm * mast_elbow_out[2]];
    difference() {
        hull() {
            // Inlet is flush with the horizontal tube: no ledge dams water at that seam. End
            // slices sit inboard of their faces, so the faces lie exactly on the seams.
            mast_cross_slice([0, 0, 0.1], 0, mast_tube_w_mm);
            mast_cross_slice([0, 0, in_grow], 0, mast_elbow_outer_w_mm);
            mast_cross_slice(p_mid, 45, mast_elbow_outer_w_mm);
            mast_cross_slice(p1 - out_grow * mast_elbow_out, 90, mast_elbow_outer_w_mm);
            // Outlet seat sits inside the riser footprint, so the riser's bottom edge drips clear.
            mast_cross_slice(p1 - 0.1 * mast_elbow_out, 90, seat_w);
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

// Box frame -> the lower tube's own frame (the inverse of mast_place(0)).
module mast_to_lower_local()
    rotate([-90, 0, 0]) translate([-mast_tube_x_mm, -mast_root_y_mm, -mast_tube_z_mm]) children();

// The lower tube carries the dock rail, the lid stop, the latch finger in its rabbet and the
// lumen pad under it. finger = false leaves the finger out (latch gates).
module mast_lower_tube_piece(finger = true) {
    difference() {
        union() {
            mast_tube_piece(mast_lower_len_mm) {
                mast_root_socket_cuts();
                mast_horizontal_socket_cuts(mast_lower_len_mm);
            }
            mast_to_lower_local() { mast_dock_rail(); mast_stop_horn(); mast_latch_lumen_pad(); }
        }
        mast_to_lower_local() mast_latch_rabbet();
    }
    if (finger) mast_to_lower_local() mast_latch_finger();
}
module mast_extension_root_collar() difference() {
    collar_w = mast_tube_w_mm - 0.2;
    lumen_w = mast_spigot_w_mm - 2 * mast_spigot_wall_mm;
    translate([-collar_w / 2, -collar_w / 2, 0]) cube([collar_w, collar_w, 1.5]);
    translate([-lumen_w / 2, -lumen_w / 2, -0.1]) cube([lumen_w, lumen_w, 1.7]);
}

module mast_horizontal_extension_piece() union() {
    mast_tube_piece(mast_extension_body_len_mm)
        mast_horizontal_socket_cuts(mast_extension_body_len_mm);
    translate([0, 0, -mast_spigot_len_mm + mast_elbow_root_overlap_mm]) mast_spigot();
    mast_extension_root_collar();
}

module mast_mirror_y(side) if (side > 0) children(); else mirror([0, 1, 0]) children();

// Hat catch on a riser side face. 45-degree flanks keep it printable on the riser's side.
module mast_riser_hat_bump(side) {
    h = mast_tube_w_mm / 2;
    b = mast_hat_bump_half_w_mm;
    t = mast_hat_bump_h_mm;
    z0 = mast_segment_len_mm + mast_hat_catch_z_mm;
    mast_mirror_y(side) hull() {
        translate([0, 0, z0]) linear_extrude(height = 0.5)
            polygon([[-b - 0.5, h - 0.5], [b + 0.5, h - 0.5], [b - t, h + t], [-(b - t), h + t]]);
        translate([0, 0, z0 + mast_hat_bump_ramp_mm - 0.01]) linear_extrude(height = 0.01)
            polygon([[-b - 0.5, h - 0.5], [b + 0.5, h - 0.5], [b + 0.5, h], [-b - 0.5, h]]);
    }
}

// U-notch in the riser's -x wall top, under the hat plate; its rounded bottom carries the cable.
module mast_riser_cable_notch() {
    w = mast_top_cable_d_mm;
    x0 = -mast_tube_w_mm / 2 - 1;
    z0 = mast_segment_len_mm - mast_top_notch_depth_mm + w / 2;
    translate([x0, 0, z0]) rotate([0, 90, 0]) cylinder(d = w, h = mast_tube_wall_mm + 2, $fn = 48);
    translate([x0, -w / 2, z0]) cube([mast_tube_wall_mm + 2, w, mast_top_notch_depth_mm]);
}

// Open-topped riser: the hat closes it. No end windows; the hat catches sit on the y faces.
module mast_riser_piece() difference() {
    union() {
        mast_tube_piece() mast_joint_bolt_hole(mast_joint_bolt_inset_mm, -1);
        for (side = [-1, 1]) mast_riser_hat_bump(side);
    }
    mast_riser_cable_notch();
}

module mast_hat_tab_lip(side) {
    so = mast_tube_w_mm / 2 + mast_hat_gap_mm + mast_hat_skirt_t_mm;
    zb = mast_segment_len_mm - mast_hat_skirt_depth_mm;
    mast_mirror_y(side) hull() {
        translate([-mast_hat_tab_w_mm / 2, so - 0.01, zb])
            cube([mast_hat_tab_w_mm, mast_hat_lip_mm + 0.01, 0.6]);
        translate([-mast_hat_tab_w_mm / 2, so - 0.01, zb + 0.6 + mast_hat_lip_mm])
            cube([mast_hat_tab_w_mm, 0.01, 0.01]);
    }
}

// Snap-on drip hat in the riser frame: flat antenna plate with a drip kerf, a skirt held
// mast_hat_gap_mm off the riser, a -x cable duct open toward the riser and downward, two
// tab windows that catch the riser bumps, and a notched locating ring inside the bore.
module mast_top_hat() {
    L = mast_segment_len_mm;
    h = mast_tube_w_mm / 2;
    si = h + mast_hat_gap_mm;
    st = mast_hat_skirt_t_mm;
    so = si + st;
    dx = h + mast_hat_duct_depth_mm;
    dw = mast_top_cable_d_mm;
    pw = mast_hat_plate_w_mm / 2;
    zb = L - mast_hat_skirt_depth_mm;
    ro = mast_spigot_w_mm / 2;
    ri = ro - mast_hat_ring_wall_mm;
    k0 = pw - mast_hat_kerf_inset_mm;
    difference() {
        translate([-pw, -pw, L]) cube([2 * pw, 2 * pw, mast_hat_plate_t_mm]);
        translate([0, 0, L - 0.1]) linear_extrude(height = mast_hat_kerf_d_mm + 0.1) difference() {
            square(2 * k0, center = true);
            square(2 * (k0 - mast_hat_kerf_w_mm), center = true);
        }
    }
    difference() {
        union() {
            translate([-so, -so, zb]) cube([2 * so, 2 * so, L - zb + 0.01]);
            translate([-(dx + st), -(dw / 2 + st), zb]) cube([dx + st - si, dw + 2 * st, L - zb + 0.01]);
            for (s = [-1, 1]) mast_hat_tab_lip(s);
        }
        translate([-si, -si, zb - 1]) cube([2 * si, 2 * si, L - zb + 1]);
        translate([-dx, -dw / 2, zb - 1]) cube([dx - si + 0.1, dw, L - zb + 1]);
        for (s = [-1, 1]) mast_mirror_y(s) {
            for (xs = [-1, 1])
                translate([xs > 0 ? mast_hat_tab_w_mm / 2 : -mast_hat_tab_w_mm / 2 - mast_hat_tab_slot_mm,
                           si - 0.1, zb - 1])
                    cube([mast_hat_tab_slot_mm, st + 0.2, mast_hat_tab_len_mm + 1]);
            translate([-mast_hat_window_w_mm / 2, si - 0.1, L + mast_hat_catch_z_mm - mast_hat_catch_gap_mm])
                cube([mast_hat_window_w_mm, st + 0.2, mast_hat_window_h_mm]);
        }
    }
    translate([0, 0, L - mast_hat_ring_depth_mm]) difference() {
        translate([-ro, -ro, 0]) cube([2 * ro, 2 * ro, mast_hat_ring_depth_mm + 0.01]);
        translate([-ri, -ri, -1]) cube([2 * ri, 2 * ri, mast_hat_ring_depth_mm + 2]);
        translate([-ro - 1, -(dw / 2 + 0.5), -1]) cube([ro - ri + 2, dw + 1, mast_hat_ring_depth_mm + 2]);
    }
}

// The tab material below each window: the only part of a tab that rides over its bump.
module mast_hat_tab_bar(side, defl = 0, lift = 0)
    mast_mirror_y(side)
        translate([-mast_hat_tab_w_mm / 2, mast_tube_w_mm / 2 + mast_hat_gap_mm + defl,
                   mast_segment_len_mm - mast_hat_skirt_depth_mm + lift])
            cube([mast_hat_tab_w_mm, mast_hat_skirt_t_mm,
                  mast_hat_skirt_depth_mm + mast_hat_catch_z_mm - mast_hat_catch_gap_mm]);

// Largest cable the duct is sized for: up the lumen, out through the notch, down the duct.
module mast_hat_cable_envelope(d = mast_hat_duct_depth_mm - 0.5) {
    L = mast_segment_len_mm;
    xl = -(mast_tube_bore_mm / 2 - d / 2 - 3);
    xd = -(mast_tube_w_mm / 2 + mast_hat_duct_depth_mm / 2);
    zc = L - d / 2 - 0.5;
    pts = [[xl, 0, L - 60], [xl, 0, zc], [xd, 0, zc], [xd, 0, L - mast_hat_skirt_depth_mm - 10]];
    for (i = [0 : len(pts) - 2])
        hull() {
            translate(pts[i]) sphere(d = d, $fn = 24);
            translate(pts[i + 1]) sphere(d = d, $fn = 24);
        }
}


module mast_root_cable_spigot_local()
    translate([0, -mast_spigot_len_mm, 0]) rotate([-90, 0, 0])
        mast_spigot(root_exit = true);

module mast_root_cable_spigot() translate([mast_tube_x_mm, mast_root_y_mm, mast_tube_z_mm])
    mast_root_cable_spigot_local();

// Installed pose of each piece: 0 lower tube, 1 extension, 2 riser (and its hat), 3 elbow.
module mast_place(piece) {
    root = [mast_tube_x_mm, mast_root_y_mm, mast_tube_z_mm];
    elbow_in = root - [0, mast_horizontal_run_mm, 0];
    if (piece == 0) translate(root) rotate([90, 0, 0]) children();
    else if (piece == 1) translate(root - [0, mast_lower_len_mm, 0]) rotate([90, 0, 0]) children();
    else if (piece == 2)
        translate(elbow_in + [0, -mast_bend_offset_mm, mast_bend_offset_mm]) children();
    else translate(elbow_in) rotate([90, 0, 0]) children();
}

module mast_assembly() {
    mast_root_cable_spigot();
    mast_place(0) mast_lower_tube_piece();
    mast_place(1) mast_horizontal_extension_piece();
    mast_place(3) mast_elbow90();
    mast_place(2) { mast_riser_piece(); mast_top_hat(); }
}

// Frame centered on each assembled through-hole. The elbow turns the riser's spigot over in Y.
module mast_joint_probe_pose(joint) {
    d = mast_joint_bolt_inset_mm;
    if (joint == 0) mast_place(0) translate([0, 0, mast_lower_len_mm - d]) children();
    else if (joint == 1) mast_place(1) translate([0, 0, mast_extension_body_len_mm - d]) children();
    else mast_place(2) translate([0, 0, d]) mirror([0, 1, 0]) children();
}

module mast_print() {
    // End-down sections keep the cable bore vertical. Keep the installed dock and joint profiles:
    // use slicer supports for tube overhangs and a brim around each narrow footprint.
    translate([45, 45, 0]) mast_lower_tube_piece();
    // The spigot tip includes the lower half of a 0.2 mm slice.
    extension_shift = mast_spigot_len_mm - mast_elbow_root_overlap_mm + 0.1;
    translate([125, 45, extension_shift]) mast_horizontal_extension_piece();
    translate([205, 45, 0]) mast_riser_piece();
    translate([55, 135, mast_elbow_outer_w_mm / 2])
        rotate([0, 90, 0]) mast_elbow90();
    translate([141, 126, mast_spigot_len_mm + 0.1]) rotate([90, 0, 0])
        mast_root_cable_spigot_local();
    // The hat prints plate-down: skirt, tabs and ring stand up from the plate.
    translate([213, 147, mast_segment_len_mm + mast_hat_plate_t_mm]) rotate([180, 0, 0])
        mast_top_hat();
}




assert(max(mast_lower_len_mm, mast_segment_len_mm) + 0.1 <= 490,
       "The upright tubes must fit the printer's usable Z");
assert(mast_tube_bore_mm >= mast_cable_connector_d_mm, "Tube lumen must pass the connector-sized cable end");
assert(mast_spigot_w_mm / 2 - mast_spigot_wall_mm + mast_joint_bolt_y_mm - mast_joint_web_heel_mm
       >= mast_cable_connector_d_mm, "Bolted spigot web blocks the connector passage");
assert(mast_tube_wall_mm >= 2.4, "Tube wall too thin for the first printed mast");
assert(1.5 * mast_hat_skirt_t_mm * mast_hat_tab_defl_mm / pow(mast_hat_tab_len_mm, 2) <= 0.012,
       "Hat tab bending strain above 1.2 %");
assert(mast_hat_window_w_mm / 2 <= mast_hat_tab_w_mm / 2 - 3,
       "Hat tab needs >= 3 mm side strips beside its window");
assert(mast_hat_skirt_depth_mm + mast_hat_catch_z_mm - mast_hat_catch_gap_mm >= 3,
       "Hat tab bar below the window too short");
assert(mast_top_notch_depth_mm - mast_hat_duct_depth_mm >= 3,
       "Riser notch must clear the largest duct-sized cable under the hat plate");
