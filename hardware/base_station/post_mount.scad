// Tool-less, print-in-place POST CLAMP for the porch base-station box (corner clamp concept,
// chosen by the owner 2026-11-23). NOT PRINTED, NOT LOAD TESTED: geometry and beam theory only.
// Read POST_MOUNT.md for use; run probe_post_mount.py for the checks.
//
// One print job, four bodies, PETG, 1.0 mm nozzle, 0.5 mm layers, no supports.
//   frame  closed square hoop round the post + corner block (push-bar tunnel, lock) + the box
//          saddle (mount_interface.scad, the box author's file) on the front bar
//   gate   the back bar: vertical-axis hinge at the back-left corner, hook at the right end
//   bar    the diagonal push bar with a rigid 90-degree V foot and a toothed side
//   lever  the over-centre lock lever of ../mounts/pip_rod_joints.scad, with fins on its lobe
//
// Coordinates: seat corner (front-left inner corner) = origin, the post fills [0,s]^2, x right,
// y back (toward the gate), z up. u = (x+y)/sqrt2 runs along the diagonal, v = (y-x)/sqrt2.
// Housing frame H (corner block, bar, lock): origin on the bore centre at the lever,
// +X = lever side, +Y = toward the bar's tail, global = translate(pm_lock_xy) rotate(-45) H.
//
// CLI: -D 'part="print"' | coupon | frame | gate | bar | lever | assembly | lock_probe
//      -D pm_s=140 (post side) -D pm_phi=90 (lever: 0 open, 90 closed) -D pm_gate=96 (gate open)
//      -D pm_bar_dy=1.0 (lock_probe: bar pushed along its axis, mm)
part = "print";
pm_s = 140;
pm_phi = 0;
pm_gate = 0;
pm_bar_dy = 0;
pm_probe_dx = 0.1;           // lock_probe: bar this far beyond fully seated (negative = overlapped)
pm_box = true;               // assembly: show the box envelope on the saddle
coupon = false;              // for mount_interface.scad: false = the full saddle
include <mount_interface.scad>
use <../mounts/pip_rod_joints.scad>
$fn = 48;

// ---- hoop -------------------------------------------------------------------------------------
pm_W = 190;                  // inner opening (x and y)
pm_Ts = 20;                  // seat bars (front bar, left arm): they bend, so they are thick
pm_Tt = 12;                  // tie bars (right arm, gate): tension only
pm_H = 30;                   // original clamp height: preserves the small-post friction margin
pm_s_lo = 86;                // design post range (owner: 89..178)
pm_s_hi = 181;
pm_gr = 0.8;                 // grip ridge height (seat planes x = 0, y = 0 are the ridge tips)
pm_gp = 3.0;                 // grip ridge pitch (z)
// ---- lock (pip_rod_joints.scad lever; sizes in the housing frame) -------------------------------
pm_F = 9.8;                  // narrower bar: locked edge clears the rigid wall by 0.2 mm
pm_c0 = 0.25;                // seated: lobe flat stands this far off the rack crests (fins carry)
pm_clr = 0.6;                // 0.6 mm side play keeps the locked bar on the spring pads, off the wall
pm_B = pm_F + pm_clr;        // bore half-width (near wall inner face, pad line on the far side)
pm_nw = 6;                   // near wall thickness
pm_Wn = pm_B + pm_nw;        // near wall outer face
pm_Wf = 16.6;                // far wall outer face
pm_lw = 18.6;                // lever width (along the bar)
pm_p = 4.0;                  // coarse 4 mm tooth pitch: all flats exceed one nozzle width
pm_fa = 30;                  // tooth flank angle from the tooth's mid-plane
pm_gd = 1.0;                 // 1 mm rack depth keeps groove roots and fin tips > 1 mm
pm_cf = 1.5;                 // rack crest flat: 1.21 mm between adjacent fin roots
pm_tipc = 0.3;               // fin tip to groove bottom when seated
pm_ja = 22;                  // jaw tongue length (root to pad centre)
pm_jt = 2.8;                 // jaw tongue thickness
pm_E = 2000;                 // PETG modulus, MPa (assumed)
pm_rf = pm_p - pm_cf - 2 * pm_gd * tan(pm_fa);          // groove root flat
pm_fd = pm_gd - pm_tipc + pm_c0;                        // fin height above the lobe
pm_ft = pm_rf + 2 * pm_tipc * tan(pm_fa);               // fin tip flat
pm_fr = pm_ft + 2 * pm_fd * tan(pm_fa);                 // fin root width
pm_nfin = floor(pm_lw / pm_p);
pm_g = 1.2;                  // gate and closed-end gaps: > one nozzle width and two coarse layers
pm_lever_g = 1.2;            // lock lever pin radial clearance: > one nozzle width
pm_lg = pm_lever_g;          // all lever bores, cheeks and pin surfaces share the coarse gap
pm_ls = pip_lever_spec(pm_Wn, pm_B, pm_F, pivot_out = 3, arm = 36, width = pm_lw, pin_r = 4,
                       gap = pm_lg, jaw_d = 1.2, jaw_slit = 1.2, tooth_clear = 1.2, bump = 0.3, cheek_t = 5, roof = pm_fd + 1.3,
                       far_half = pm_Wf, side_half = pm_ja + 2, jaw_a = pm_ja, jaw_c = pm_H,
                       jaw_t = pm_jt, eps_max = 0.015);
pm_xp = pip_get(pm_ls, "xp");
pm_ro = pip_get(pm_ls, "ro");
pm_hf = pip_get(pm_ls, "hf");
pm_rm = pip_get(pm_ls, "rmax");
pm_rb = pip_get(pm_ls, "rb");
pm_seat = pip_get(pm_ls, "seat");        // sideways travel of the bar when the lever closes
pm_jr = pip_get(pm_ls, "jr");            // pad stand-out = far wall relief
pm_jd = pip_get(pm_ls, "jaw_d");
pm_xc = sqrt(pm_rm * pm_rm - pm_hf * pm_hf);   // half-length of the lobe flat
pm_Xf = -(pm_B + pm_jr);                 // channel far wall (H frame X)
// ---- bar ----------------------------------------------------------------------------------------
pm_hb = 20;                  // minimum side flat for the coarse lever, keeps clamp at 30 mm tall
pm_hc = 3;                   // 50-degree chamfers, top and bottom (V-way on lips and corbels)
pm_ca = 50;                  // their angle from horizontal (pip_gate calls 45 a flat overhang)
pm_rc = pm_hc / tan(pm_ca);
pm_Fc = pm_F - pm_c0;        // rack crest plane (bar-local X)
pm_wing = 28;                // V foot wing length
pm_wt = 6;                   // wing thickness
pm_nose = 3;                 // tall foot runs this far behind the V vertex
pm_dn = pm_clr + pm_c0 + 0.25;           // lip / corbel stand-off, near side (bar at the wall + 0.25)
pm_df = pm_B + pm_jr - pm_F + 0.25;      // the same, far side (bar on the rigid far wall + 0.25)
// ---- corner block (H frame) -----------------------------------------------------------------------
pm_uL = 294;                 // lock centre on the diagonal (u)
pm_Yb = pm_ja + 2;           // block end (tail side)
pm_Yj0 = -pm_ja;             // jaw tongue root
pm_Yj1 = 5.5;                // end portal's far leg starts here
pm_roof_u0 = sqrt(2) * (pm_s_hi + 1.5) + pm_nose + 1;   // roof starts behind the foot of the largest post
pm_Ya = pm_roof_u0 - pm_uL;  // block / roof start (H frame Y)
pm_bridge = 10;              // flat bridge closing the roof
pm_lock_xy = [(pm_uL + pm_seat) / sqrt(2), (pm_uL - pm_seat) / sqrt(2)];   // bore centre: v = -seat
pm_rack0 = 24;               // bar-local Y of the first groove
pm_head0 = pm_Yb - (sqrt(2) * (pm_s_lo - 1) - pm_uL);   // tail head: stops the bar at s_lo - 1
pm_head = 6;
pm_nteeth = floor((pm_head0 - 8 - pm_rack0) / pm_p);
// ---- gate ---------------------------------------------------------------------------------------
pm_hx = -20;                 // hinge axis clears the largest post's corner
pm_hy = pm_W + 10;
pm_rj = 16;                  // boss retains the gate through a 1.2 mm socket gap
pm_ring = 8;                 // socket ring (its lip beside the neck carries 1.5 x the gate tension)
pm_neck = 4;                 // neck joins the boss directly to the gate tie
pm_swing = 96;               // gate swing, degrees: retained by the coarse-gap C-socket
pm_vr = 2.0;                 // V-ridge height, coarse-layer-safe, 50-degree flanks
pm_xh = 130;                 // hook: stub end face (x)
pm_barb = 1.2;               // catch holds under tension and releases with a controlled ease
pm_hook_g = 0.45;            // bearing-face gap retains a firm hook; wider hinge gaps prevent welding
// ---- saddle (mount_interface.scad numbers) ---------------------------------------------------------
pm_post_mid = (89 + 178) / 2;
pm_sx = pm_post_mid / 2;     // box centre line (x): centred on a mid-size post
pm_back_y = -pm_Ts - v_back + 0.3;       // box back wall outer face (y); 0.3 fused into the bar
pm_box_w = 197;
pm_a = v_back + pm_Ts + 60;  // weight centre in front of the seat face (box centre 60 mm out)

// ---- derived engineering numbers (PETG; calculations, not measurements) -----------------------------
pm_Wbox = 9.81;                                   // 1 kg box
pm_Fp = 100;                                      // push-bar force the brief asks about, N
pm_sigma_lt = 5;                                  // long-term stress ceiling, MPa
// Jam: friction needed for the tilted hoop to hold with ZERO clamp force. Box weight W at pm_a in
// front of the seat face; the clamp's own weight k*W at yc BEHIND the seat face (it pulls the
// other way, so a heavy clamp needs more friction). mu = h / (2 d), d = load offset from the post.
pm_kmass = 0.72;                                  // clamp printed solid, 566 cm3 PETG / 1 kg box
pm_ycg = 94;                                      // clamp centre of mass behind the seat face, 89 mm post
pm_ycg7 = 106;                                    // the same, 178 mm post (both measured by the probe)
function pm_mu_jam(s, k = 0, yc = 0) = (1 + k) * pm_H / (2 * pm_a - 2 * yc * k + s * (1 + k));
function pm_jam_lo() = pm_Wbox * pm_a / pm_H;                     // foot force, friction at the front
function pm_jam_hi(s) = pm_Wbox * (pm_a + s) / pm_H;              // friction at the back
pm_backlash = pm_g + 0.2;                         // lever to window jamb + mesh
pm_slack = pm_p + pm_backlash;                    // worst slack along the diagonal: one tooth
pm_droop = atan(pm_slack / sqrt(2) / pm_H);       // zero-preload droop, worst case, degrees
// seat bars: cantilever from the post's edge to the tie bar, loaded by the tie (Fp / sqrt2)
function pm_seat_L(s) = pm_W + pm_Tt / 2 - s;
pm_seat_Z = pm_H * pm_Ts * pm_Ts / 6;
pm_seat_I = pm_H * pow(pm_Ts, 3) / 12;
function pm_seat_stress(s) = pm_Fp / sqrt(2) * pm_seat_L(s) / pm_seat_Z;
function pm_seat_defl(s) = pm_Fp / sqrt(2) * pow(pm_seat_L(s), 3) / (3 * pm_E * pm_seat_I);
pm_tie_stress = pm_Fp / sqrt(2) / (pm_Tt * pm_H);
pm_tie_k = 3 * pm_E * pm_H * pow(pm_Tt, 3) / 12 / pow(pm_W, 3);   // right arm sideways, N/mm
// bar: compression and Euler buckling (fixed in the tunnel, free at the foot), weak axis
pm_bar_free = sqrt(2) * (pm_W - pm_s_lo);
pm_bar_sigma = pm_Fp / (2 * pm_F * pm_hb);
pm_bar_Pcr = PI * PI * pm_E * (2 * pm_F * pow(pm_hb, 3) / 12) / pow(2 * pm_bar_free, 2);
// teeth: fins on the lobe flat (2 xc long), sheared and bent ACROSS layers; rack teeth in-plane
pm_fin_A = pm_nfin * pm_fr * 2 * pm_xc;
pm_fin_tau = pm_Fp / pm_fin_A;
pm_fin_sig = 6 * (pm_Fp / pm_nfin) * (pm_fd / 2) / (2 * pm_xc * pm_fr * pm_fr);
pm_tooth_cap_lt = pm_fin_A * pm_sigma_lt;         // N at the long-term ceiling
pm_tooth_cap_ult = pm_fin_A * 8;                  // N at 8 MPa across-layer shear (assumed)
pm_fin_bear = pm_Fp / (pm_nfin * (pm_gd - pm_tipc) * 2 * pm_xc);
// jaw: one uniform cantilever tongue, bends in the layer plane
pm_jaw_k = pm_E * pm_H * pow(pm_jt, 3) / (4 * pow(pm_ja, 3));
function pm_jaw_eps(d) = 3 * pm_jt * d / (2 * pm_ja * pm_ja);
pm_jaw_N = pm_jaw_k * pm_jd;
pm_mesh_hold = pm_jaw_N / tan(pm_fa);             // axial load the jaw preload alone keeps seated
// tunnel roof: the hoop's only tie across the bar. Gate-side leg hangs from the roof and carries
// the gate tension's component across the tunnel, across layers.
pm_leg_len = pm_Yj0 - pm_Ya;                      // far leg of the tunnel portal (along the bar)
pm_leg_t = pm_Tt * sqrt(2) / 2 + 2;               // its mean thickness inside the back bar
pm_leg_arm = (pm_hb - pm_hc + pm_dn * tan(pm_ca)) - pm_H / 2;   // corbel spring - load height
pm_leg_sig = 6 * (pm_Fp / 2) * max(pm_leg_arm, 1) / (pm_leg_len * pm_leg_t * pm_leg_t);
// hinge socket: the lip beside the neck holds the boss; it bends in the layer plane
pm_lip_sig = 6 * (1.5 * pm_Fp / sqrt(2)) * ((pm_rj + pm_g + pm_ring / 2) * sin(30)) / (pm_H * pm_ring * pm_ring);
// hook: finger root and the gate's strap, bent by the 71 N gate tension at the bearing face
pm_hook_sig = 6 * (pm_Fp / sqrt(2)) * 9.9 / (pm_H * 8 * 8);
// tail behind the hoop's outer corner at a 7 inch post
pm_tail = sqrt(2) * 178 + pm_head0 + pm_head - sqrt(2) * (pm_W + pm_Tt);
// hinge: opening chord against the boss diameter
pm_open_deg = pm_swing + 2 * (asin((pm_neck / 2 + pm_g) / (pm_rj + pm_g)) + 2);   // socket opening span
pm_chord = 2 * (pm_rj + pm_g) * sin(pm_open_deg / 2);

assert(pm_rf >= 0.3 && pm_fr <= pm_p, "tooth form does not close");
assert(pm_rb + pm_xc <= pm_hb - pm_hc && pm_rb - pm_xc >= pm_hc, "lobe flat must land on the bar's side flat");
assert(pm_jaw_eps(pm_jd) <= 0.015 && pm_jaw_eps(pm_jd + 0.2 + 0.3) <= 0.015, "jaw strain over 1.5 %");
assert(pm_fin_sig / pm_E <= 0.006 && pm_fin_sig <= pm_sigma_lt, "fins over the across-layer limit");
assert(pm_seat_stress(pm_s_lo) <= pm_sigma_lt, "seat bar over 5 MPa at 100 N");
assert(pm_leg_sig <= pm_sigma_lt, "tunnel roof leg over 5 MPa at 100 N");
assert(pm_lip_sig <= pm_sigma_lt && pm_hook_sig <= pm_sigma_lt, "hinge lip or hook over 5 MPa at 100 N");
assert(pm_bar_Pcr >= 5 * pm_Fp, "push bar buckling margin under 5");
assert(pm_chord <= 2 * pm_rj - 1.5, "hinge boss could leave its socket in plane");
assert(pm_mu_jam(89, pm_kmass, pm_ycg) <= 0.3, "zero-preload jam needs more friction than 0.3");
assert(pm_Ya <= pm_Yj0 - 8, "tunnel portal too short");
assert(pm_tooth_cap_lt >= 3 * pm_Fp, "tooth capacity under 3 x the push force");
echo(str("PM lock: ro=", pm_ro, " hf=", pm_hf, " rmax=", pm_rm, " flat=", 2 * pm_xc, " seat=", pm_seat,
         " fins=", pm_nfin, " fd=", pm_fd, " root=", pm_fr, " tip=", pm_ft, " teeth=", pm_nteeth));
echo(str("PM jam: mu box only 89/178=", pm_mu_jam(89), "/", pm_mu_jam(178), " with a solid 0.72 kg clamp=",
         pm_mu_jam(89, pm_kmass, pm_ycg), "/", pm_mu_jam(178, pm_kmass, pm_ycg7), " foot_force_N=", pm_jam_lo(), "..",
         pm_jam_hi(89), "/", pm_jam_hi(178), " slack_mm=", pm_slack, " droop_deg=", pm_droop));
echo(str("PM members at 100 N: seat bar MPa 89/140/178=", pm_seat_stress(89), "/", pm_seat_stress(140), "/",
         pm_seat_stress(178), " defl_mm=", pm_seat_defl(89), " tie MPa=", pm_tie_stress, " tie_k=", pm_tie_k,
         " bar MPa=", pm_bar_sigma, " Pcr=", pm_bar_Pcr, " roof_leg MPa=", pm_leg_sig,
         " hinge_lip MPa=", pm_lip_sig, " hook MPa=", pm_hook_sig));
echo(str("PM teeth: shear MPa=", pm_fin_tau, " bend MPa=", pm_fin_sig, " bearing MPa=", pm_fin_bear,
         " capacity N long-term/ultimate=", pm_tooth_cap_lt, "/", pm_tooth_cap_ult));
echo(str("PM jaw: k=", pm_jaw_k, " N=", pm_jaw_N, " eps closed/peak=", pm_jaw_eps(pm_jd), "/",
         pm_jaw_eps(pm_jd + 0.5), " mesh held by preload up to N=", pm_mesh_hold));
echo(str("PM layout: Ya=", pm_Ya, " head0=", pm_head0, " tail_mm=", pm_tail, " hinge_chord=", pm_chord,
         " box_off_centre_mm 89/178=", pm_sx - 44.5, "/", pm_sx - 89, " weight_arm=", pm_a));

// numbers probe_post_mount.py reads (keep the names)
echo(str("PMPROBE uL=", pm_uL, " seat=", pm_seat, " hx=", pm_hx, " hy=", pm_hy, " p=", pm_p, " rack0=", pm_rack0,
         " Ya=", pm_Ya, " Yb=", pm_Yb, " head0=", pm_head0, " sx=", pm_sx, " backy=", pm_back_y, " sdtf=", sd_tf,
         " vback=", v_back, " W=", pm_W, " Ts=", pm_Ts, " Tt=", pm_Tt, " slo=", pm_s_lo, " shi=", pm_s_hi,
         " xp=", pm_xp, " rb=", pm_rb, " xh=", pm_xh, " swing=", pm_swing, " rwtop=", rw_top, " sdw=", sd_w,
         " tail=", pm_tail, " H=", pm_H, " nose=", pm_nose, " gap=", pm_g));

// ================================================================================================
// helpers
// ================================================================================================
// a 2D (X, Z) outline swept along Y from y0 to y1
module pm_yprism(y0, y1) translate([0, y1, 0]) rotate([90, 0, 0]) linear_extrude(height = y1 - y0) children();
module pm_H_frame() translate([pm_lock_xy[0], pm_lock_xy[1], 0]) rotate([0, 0, -45]) children();
module pm_H_inv() rotate([0, 0, 45]) translate([-pm_lock_xy[0], -pm_lock_xy[1], 0]) children();
// GRIP: saw-tooth ridges in (d, z): 45-degree underside (prints without support), long ramp on
// top, so the sharp edge faces DOWN-and-in: it bites when the clamp tries to slide down the post.
module pm_grip_2d() polygon(concat([[-0.6, 0]],
    [for (k = [0:pm_H / pm_gp - 1]) each [[0, k * pm_gp], [pm_gr, k * pm_gp + pm_gr]]],
    [[0, pm_H], [-0.6, pm_H]]));
// ridges from the origin along +Y for length L, tips toward +X
module pm_grip(L) translate([0, L, 0]) rotate([90, 0, 0]) linear_extrude(height = L) pm_grip_2d();

// ================================================================================================
// lever: the library lever plus V-fins on its lobe (lever-local frame of pip_rod_joints.scad)
// ================================================================================================
// A fin is the lobe outline grown by g, in a thin slice normal to the pivot axis: turning the lever
// moves every fin inside its own plane, so the fins swing into straight vertical rack grooves and
// an axial load on the bar is parallel to the pivot (no torque on the lever).
module pm_fin_clip() translate([-pm_ro + 0.05, -(pm_hf + pm_fd + 1)])
    square([pm_ro + pm_xc + 1.5, pm_hf + pm_fd + 1 - (pip_get(pm_ls, "pin_bore_r") + 2.2)]);
module pm_lobe_g(g) intersection() {
    circle(r = pm_rm + g, $fn = 120);
    translate([-pm_ro - 1, -(pm_hf + g)]) square([4 * pm_rm, 4 * pm_rm]);
    pm_fin_clip();
}
module pm_fin() hull() {
    pip_prism(pm_fr + 2 * 0.3 * tan(pm_fa)) pm_lobe_g(-0.3);
    pip_prism(pm_ft) pm_lobe_g(pm_fd);
}
module pm_lever() {
    pip_lever(pm_ls);
    for (i = [0:pm_nfin - 1]) translate([0, (i - (pm_nfin - 1) / 2) * pm_p, 0]) pm_fin();
}
// phi: 0 open (as printed), 90 closed. seated: pushed back onto its pins by the clamp reaction.
module pm_lever_H(phi = 0, seated = false) pip_at_lever(pm_ls, 0, 0, -1)
    translate([seated ? pip_get(pm_ls, "gap") : 0, 0, 0]) rotate([0, phi, 0]) pm_lever();

// ================================================================================================
// push bar (bar-local = H frame moved along Y: V vertex at the origin, +Y toward the tail)
// ================================================================================================
module pm_groove_2d() polygon([[0.5, -(pm_rf / 2 + (pm_gd + 0.5) * tan(pm_fa))], [-pm_gd, -pm_rf / 2],
                               [-pm_gd, pm_rf / 2], [0.5, pm_rf / 2 + (pm_gd + 0.5) * tan(pm_fa)]]);
module pm_bar_section() polygon([[-pm_F + pm_rc, 0], [pm_Fc - pm_rc, 0], [pm_Fc, pm_hc],
    [pm_Fc, pm_hb - pm_hc], [pm_Fc - pm_rc, pm_hb], [-pm_F + pm_rc, pm_hb], [-pm_F, pm_hb - pm_hc],
    [-pm_F, pm_hc]]);
// low (tunnel) section from y0 to y1 with n grooves from r0
module pm_bar_low(y0, y1, r0, n) intersection() {
    linear_extrude(height = pm_hb) difference() {
        translate([-pm_F, y0]) square([pm_F + pm_Fc, y1 - y0]);
        for (k = [0:n - 1]) translate([pm_Fc, r0 + k * pm_p]) pm_groove_2d();
    }
    pm_yprism(y0 - 1, y1 + 1) pm_bar_section();
}
// rigid 90-degree V foot: two wings along the post's back and right faces, base faces pm_gr behind
// the post planes (the grip ridges reach the planes)
module pm_foot_2d() difference() {
    union() {
        rotate(45) {
            translate([-pm_wing, pm_gr]) square([pm_wing + pm_gr + pm_wt, pm_wt]);
            translate([pm_gr, -pm_wing]) square([pm_wt, pm_wing + pm_gr + pm_wt]);
        }
        translate([-pm_F, -pm_F - 4]) square([pm_F + pm_Fc, pm_F + 4 + pm_nose]);
    }
    rotate(45) translate([-200 + pm_gr, -200 + pm_gr]) square(200);
}
module pm_bar() {
    // One continuous symmetric V foot; the centre drops at bar height with a 50 degree ramp.
    // No coincident internal faces, duplicated solids, or unsupported starts.
    difference() {
        linear_extrude(height = pm_H) intersection() {
            pm_foot_2d();
            translate([-100, -100]) square([200, 100 + pm_nose]);
        }
        hull() {
            translate([-pm_F, -pm_F - 4, pm_hb]) cube([pm_F + pm_Fc, pm_F + 4 + pm_nose, 0.01]);
            translate([-pm_F, -pm_F - 4, pm_H + 0.01]) cube([pm_F + pm_Fc, pm_F + 4 + pm_nose + 6, 0.01]);
        }
    }
    rotate(45) {
        translate([-pm_wing, pm_gr, 0]) rotate(-90) pm_grip(pm_wing + pm_gr);
        translate([pm_gr, pm_gr, 0]) rotate(180) pm_grip(pm_wing + pm_gr);
    }
    pm_bar_low(pm_nose - 0.5, pm_head0 + 0.5, pm_rack0, pm_nteeth);
    translate([-pm_F, pm_head0, 0]) cube([pm_F + pm_Fc, pm_head, pm_H]);   // tail head: captive
}
// V vertex position (H frame Y) for a post of side s, on the next tooth behind hand-tight
function pm_yv(s) = ceil((sqrt(2) * s - pm_uL + pm_rack0) / pm_p - 1e-6) * pm_p - pm_rack0;
module pm_bar_H(s, locked = false, dy = 0) translate([locked ? -pm_seat : 0, pm_yv(s) + dy, 0]) pm_bar();

// ================================================================================================
// corner block (H frame): tunnel, roof, lips, jaw tongue, lever cheeks. children = the hoop (global)
// ================================================================================================
function pm_xn(z) = pm_Fc + pm_dn - (z - (pm_hb - pm_hc)) / tan(pm_ca);    // near corbel line
function pm_xf(z) = -pm_F - pm_df + (z - (pm_hb - pm_hc)) / tan(pm_ca);    // far corbel line
pm_zb = pm_hb - pm_hc + (pm_Fc + pm_dn + pm_F + pm_df - pm_bridge) * tan(pm_ca) / 2;   // bridge height
function pm_zn(x) = pm_hb - pm_hc + (pm_Fc + pm_dn - x) * tan(pm_ca);
function pm_zf(x) = pm_hb - pm_hc + (x + pm_F + pm_df) * tan(pm_ca);
module pm_roof_2d() polygon([[pm_B + 0.5, pm_zn(pm_B + 0.5)], [pm_xn(pm_zb), pm_zb], [pm_xf(pm_zb), pm_zb],
    [pm_Xf - 0.5, pm_zf(pm_Xf - 0.5)], [pm_Xf - 0.5, pm_H], [pm_B + 0.5, pm_H]]);
module pm_half_roof_2d() polygon([[pm_B + 0.5, pm_zn(pm_B + 0.5)], [pm_xn(pm_H), pm_H], [pm_B + 0.5, pm_H]]);
module pm_lip_near_2d() polygon([[pm_Fc - pm_rc + pm_dn, 0], [pm_B + 0.5, 0],
    [pm_B + 0.5, (pm_B + 0.5 - (pm_Fc - pm_rc + pm_dn)) * tan(pm_ca)]]);
module pm_lip_far_2d() polygon([[-pm_F + pm_rc - pm_df, 0], [pm_Xf - 0.5, 0],
    [pm_Xf - 0.5, (-pm_F + pm_rc - pm_df - (pm_Xf - 0.5)) * tan(pm_ca)]]);
pm_Yw = pm_lw / 2 + pm_g + 1.5;          // near lip keeps clear of the lever window
module pm_tongue_2d() {
    translate([pm_Xf - pm_jt, pm_Yj0 - 1]) square([pm_jt, 4.5 - pm_Yj0 + 1]);
    intersection() {                     // crowned pad: stands pm_jr into the channel
        translate([pm_Xf - 6 + pm_jr, 0]) circle(r = 6, $fn = 96);
        translate([pm_Xf - 0.1, -8]) square([4, 16]);
    }
    polygon([[pm_Xf - pm_jt + 0.01, pm_Yj0 - 0.01], [pm_Xf - pm_jt - 1.5, pm_Yj0 - 0.01],
             [pm_Xf - pm_jt + 0.01, pm_Yj0 + 1.5]]);        // root fillet
}
module pm_corner() {
    difference() {
        union() {
            difference() {
                union() {
                    pm_H_inv() children();
                    translate([-pm_Wf, pm_Ya, 0]) cube([pm_Wf + pm_Wn, pm_Yb - pm_Ya, pm_H]);
                }
                // Original near-wall guide stays fixed; only the rigid far wall moves out by
                // 0.2 mm so the locked bar bears on the compliant pads, never a hard wall.
                translate([pm_Xf - 0.2, -60, -1]) cube([pm_B - pm_Xf, 60 + pm_Yb + 1, pm_H + 2]);
                translate([-40, pm_Yj0, -1]) cube([40 + pm_Xf + 0.01, pm_Yj1 - pm_Yj0, pm_H + 2]);  // jaw room
            }
            pm_yprism(pm_Ya, pm_Yj0) pm_roof_2d();
            pm_yprism(pm_Yj1, pm_Yb) pm_roof_2d();
            pm_yprism(pm_Yj0 - 0.01, pm_Yj1 + 0.01) pm_half_roof_2d();
            pm_yprism(pm_Ya, -pm_Yw) pm_lip_near_2d();
            pm_yprism(pm_Yw, pm_Yb) pm_lip_near_2d();
            pm_yprism(pm_Ya, pm_Yj0) pm_lip_far_2d();
            pm_yprism(pm_Yj1, pm_Yb) pm_lip_far_2d();
        }
        // lever window (library) and the lobe's swing room under the roof
        pip_at_lever(pm_ls, 0, 0, -1) {
            pip_lever_housing_cuts(pm_ls);
            rotate([90, 0, 0]) cylinder(r = pm_rm + pm_fd + 0.6, h = pm_lw + 2 * pm_g, center = true, $fn = 96);
        }
    }
    linear_extrude(height = pm_H) pm_tongue_2d();
    pip_at_lever(pm_ls, 0, 0, -1) pip_lever_housing_adds(pm_ls);
}

// ================================================================================================
// gate: hinge (boss on the gate, C-socket on the left arm) and hook (finger on the stub)
// ================================================================================================
pm_vh = pm_vr * tan(50);                 // V-ridge half height: 50-degree cones
module pm_boss_2d() polygon([[0, 0], [pm_rj, 0], [pm_rj, pm_H / 2 - pm_vh], [pm_rj + pm_vr, pm_H / 2],
                             [pm_rj, pm_H / 2 + pm_vh], [pm_rj, pm_H], [0, pm_H]]);
module pm_boss_rev(grow = 0) rotate_extrude($fn = 96) intersection() {
    offset(delta = grow) pm_boss_2d();
    translate([0, -5]) square([pm_rj + 10, pm_H + 10]);
}
pm_a0 = asin((pm_neck / 2 + pm_g) / (pm_rj + pm_g)) + 2;     // half the neck's angle, with clearance
module pm_socket_open_2d() translate([pm_hx, pm_hy]) polygon(concat([[0, 0]],
    [for (a = [-pm_a0 : 4 : pm_swing + pm_a0 - 0.01]) 45 * [cos(a), sin(a)]],
    [45 * [cos(pm_swing + pm_a0), sin(pm_swing + pm_a0)]]));
// hook finger on the stub's end (xh = the stub's end face); its right face is the bearing face and
// carries the barb at its tip
module pm_finger_2d(xh) {
    x1 = xh + 8; yT = pm_W + pm_Tt;
    polygon([[xh, yT - 0.5], [x1, yT - 0.5], [x1, yT + 6.5], [x1 + pm_barb, yT + 6.5 + pm_barb],
             [x1 + pm_barb, yT + 7.1 + pm_barb], [x1 + pm_barb - 0.6, yT + 7.7 + pm_barb],
             [xh, yT + 7.7 + pm_barb]]);
}
module pm_gate_2d(xh) {
    yT = pm_W + pm_Tt; x0 = pm_hx + pm_rj + pm_g + pm_ring + 1.2; ys = yT + 7.7 + pm_barb + 0.5;
    translate([pm_hx, pm_hy - pm_neck / 2]) square([x0 - pm_hx + 1, pm_neck]);       // neck
    translate([x0, pm_W]) square([xh - pm_g - x0, pm_Tt]);                      // closed gate seat gap
    translate([xh - 14, pm_W]) square([14 - pm_g, pm_Tt]);                      // riser reaches hook seat
    difference() {
        union() {
            translate([xh - 14, pm_W - 0.6]) square([10, ys + 8 - pm_W + 0.6]);       // riser overlaps tie cleanly
            translate([xh - 14, ys]) square([36, 8]);                                 // strap over the finger
            translate([xh + 8, yT + 1.2]) square([14, ys + 8 - yT - 1.2]);            // tab behind it
        }
        offset(delta = pm_hook_g) pm_finger_2d(xh);
    }
    // Catch land is added after the pocket cut, so it cannot be subtracted away.
    translate([xh + 8 + pm_hook_g, yT + 4.0])
        polygon([[0, 0], [3.0, 0], [3.0, 1.2], [0, 1.2]]);
}
module pm_gate(xh = pm_xh) {
    linear_extrude(height = pm_H) pm_gate_2d(xh);
    translate([pm_hx, pm_hy, 0]) pm_boss_rev(0);
}
module pm_gate_at(a, xh = pm_xh) translate([pm_hx, pm_hy, 0]) rotate([0, 0, a]) translate([-pm_hx, -pm_hy, 0]) pm_gate(xh);
// the left arm's top with the socket, in 3D (also the hinge coupon's socket)
module pm_socket_cut() translate([pm_hx, pm_hy, 0]) pm_boss_rev(pm_g);

// ================================================================================================
// frame
// ================================================================================================
module pm_frame_2d() {
    translate([-pm_Ts, -pm_Ts]) square([pm_Ts + pm_W + pm_Tt, pm_Ts - pm_gr]);        // front bar
    translate([-pm_Ts, -pm_Ts]) square([pm_Ts - pm_gr, pm_Ts + pm_hy]);               // left arm
    translate([pm_W, -pm_Ts]) square([pm_Tt, pm_Ts + pm_W + pm_Tt]);                  // right arm
    translate([pm_xh, pm_W]) square([pm_W + pm_Tt - pm_xh, pm_Tt]);                   // back stub
    pm_finger_2d(pm_xh);
    translate([pm_hx, pm_hy]) circle(r = pm_rj + pm_g + pm_ring, $fn = 96);           // socket ring
}
module pm_hoop() {
    difference() {
        linear_extrude(height = pm_H) difference() { pm_frame_2d(); pm_socket_open_2d(); }
        pm_socket_cut();
    }
    translate([0, -pm_gr, 0]) rotate(-90) mirror([1, 0, 0]) pm_grip(pm_W);            // front seat face
    translate([-pm_gr, 0, 0]) pm_grip(pm_W - 12);                                     // left seat face
    // the box saddle (mount_interface.scad): rear face fused into the front bar, floor on the bed
    translate([pm_sx, pm_back_y, sd_tf]) saddle(0);
}
module pm_frame() pm_H_frame() pm_corner() pm_hoop();

// ================================================================================================
// coupon: prove the mechanisms before the big print (lock + short bar; hinge + hook)
// ================================================================================================
module pm_coupon_lock() {
    pm_corner();
    pm_lever_H(0);
    pm_bar_low(-40, 40, -30, 31);
    for (y = [-46, 40]) translate([-pm_F, y, 0]) cube([pm_F + pm_Fc, 6, pm_H]);
}
module pm_coupon_hinge(xh = 45) {
    difference() {
        linear_extrude(height = pm_H) difference() {
            union() {
                translate([-pm_Ts, 170]) square([pm_Ts - pm_gr, pm_hy - 170]);
                translate([pm_hx, pm_hy]) circle(r = pm_rj + pm_g + pm_ring, $fn = 96);
                translate([-pm_Ts, 170]) square([pm_Ts + xh + 22, 10]);
                translate([xh + 10, 170]) square([12, pm_W + pm_Tt - 170]);
                translate([xh, pm_W]) square([22, pm_Tt]);
                pm_finger_2d(xh);
            }
            pm_socket_open_2d();
        }
        pm_socket_cut();
    }
    pm_gate_at(pm_gate, xh);
}

// ================================================================================================
// parts
// ================================================================================================
module pm_post(s) color("BurlyWood", 0.5) translate([0, 0, -20]) cube([s, s, 70]);
module pm_box_ghost() color("LightSteelBlue", 0.6)
    translate([pm_sx - pm_box_w / 2, pm_back_y - 117, sd_tf]) cube([pm_box_w, 117, 50]);
if (part == "frame") pm_frame();
else if (part == "gate") pm_gate_at(pm_gate);
else if (part == "bar") pm_H_frame() pm_bar_H(pm_s_lo);
else if (part == "lever") pm_H_frame() pm_lever_H(pm_phi);
else if (part == "print") {
    pm_frame(); pm_gate(); pm_H_frame() { pm_bar_H(pm_s_lo); pm_lever_H(0); }
} else if (part == "assembly") {
    pm_frame(); pm_gate_at(pm_gate);
    pm_H_frame() { pm_bar_H(pm_s, pm_phi > 45); pm_lever_H(pm_phi, pm_phi > 45); }
    pm_post(pm_s);
    if (pm_box) pm_box_ghost();
} else if (part == "coupon") {
    pm_coupon_lock();
    translate([125, -185, 0]) pm_coupon_hinge();
} else if (part == "lever_closed") pm_H_frame() pm_lever_H(90, true);
else if (part == "closed_probe") intersection() {   // closed lever, 0.3 of its 0.4 mm pin play taken up
    pm_frame();
    pm_H_frame() pip_at_lever(pm_ls, 0, 0, -1) translate([0.3, 0, 0]) rotate([0, 90, 0]) pm_lever();
}
else if (part == "saddle_probe") {
    // in front of the front bar the frame must be exactly the box author's saddle(): empty if so
    difference() {
        intersection() { pm_frame(); translate([-200, -300, -1]) cube([600, 300 - pm_Ts - 0.31, 60]); }
        translate([pm_sx, pm_back_y, sd_tf]) saddle(0);
    }
    difference() {
        translate([pm_sx, pm_back_y, sd_tf]) saddle(0);
        pm_frame();
    }
} else if (part == "lock_probe") intersection() {
    // closed (or open) lever against a rack piece pm_probe_dx beyond fully seated, pushed pm_bar_dy
    pm_lever_H(pm_phi, pm_phi > 45);
    translate([pm_phi > 45 ? -(pm_seat + pm_probe_dx) : 0, pm_bar_dy, 0]) pm_bar_low(-20, 20, -18, 19);
} else assert(false, str("unknown part ", part));
