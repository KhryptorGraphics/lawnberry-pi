// Carrier inset for the computer box: ONE print-in-place job that prints flat and folds up.
// Owner, 2026-11-21: "redesign the carrier inset that the pi5, libre alta, and all other associated
// computer hardware, power converters, etc. ... are supposed to be mounted to inside the computer
// box on a carrier... Make it simple, print in place, and easy to install all the hardware to using
// riser screw mounts.... Take inventory ... and design accordingly. Do not change any other 3d
// model files."
//
// PROTOTYPE - FIT / LOAD / ELECTRICAL VALIDATION REQUIRED. Geometry only.
//
// What it is: four flat plates joined by cone-pin hinges, printed lying on the bed with every
// riser pointing up: the BASE (on the box's four floor bosses), the BACK panel (-Y) hinged to the
// base, and two WINGS (+-X) hinged to the back panel's side edges. Every board is screwed onto
// its risers from above while the carrier lies flat on the bench. Then the wings fold up against
// the back panel, the back panel folds up against the base, and eight M3 screws lock the shape:
// two per wing into blocks on the base, one per wing into a block on the back panel, and two
// through the jack shelf into the posts. Hinges and screws only: no latch, snap, ratchet or strap.
//
// It lives inside the UNCHANGED enclosure body and lid (../enclosure_body.scad, ../enclosure_lid.scad,
// ../antenna_mount.scad) and replaces the control_77603 chassis, tower rack, tower cap, strap bays,
// harness clamp, INA3221 cradle and SMA clip. Kept exactly where control_77603 had them, so the
// lid, the RF cables and the Ethernet patch are untouched: the board stack (same x, y and z),
// the three SMA service jacks (same x, y and land height), the four box-bolt nut collars.
//
// Frame: BODY coordinates, lid closed (z = 0 body floor bottom, +Y toward the camera port).
// Each panel is drawn in its own LOCAL frame (p, q, h): p and q in the panel, h up from its
// OUTER face, which is the print-bed face. See place_back() / place_wing().
include <../enclosure_common.scad>
use <../enclosure_body.scad>
use <../enclosure_lid.scad>
use <../antenna_mount.scad>

part = "print";    // print | folded | pose | body | fit_plate | coupon | probe_*
body = "base";     // part = "body": base | back | wing_p | wing_m   (folded, body coordinates)
a_w = 90;          // part = "pose": wing fold angle, 0 flat .. 90 folded
a_b = 90;          // part = "pose": back panel fold angle, 0 flat .. 90 folded
labels = true;     // embossed names beside every mount
ghosts = false;    // part = "folded" / "pose": show the boards as plain envelopes
hardware = false;  // part = "folded" / "pose" / "in_box": show the boards as pictures of the hardware
$fn = 32;
e = 0.01;

// =====================================================================================
// Box facts (../enclosure_common.scad, ../enclosure_body.scad, ../antenna_mount.scad)
// =====================================================================================
bx = box_inner_l / 2;            // 84.5: +-X inner walls
by = box_inner_w / 2;            // 64: +-Y inner walls
z_seat = tray_bottom_z;          // 14.5: floor-boss tops, the base's underside
ko_gland_top = box_floor + gland_keepout_h;      // 30.5
ko_vent = [[76.5, 18, 20], [84.5, 38, 40]];      // ESTIMATE breather nut on the +X wall
ko_cam_port = [[-15, 56, 85], [15, 64, 135]];    // camera-port mouth in the +Y wall
ko_nuts = [for (x = [-40, 40], z = [40, 90, 140]) [[x - 6, 55, z - 6], [x + 6, 64, z + 6]]];  // ESTIMATE camera-tower M5 nuts
ceiling = 179;                   // nothing printed or mounted above this (lid ribs hang to 180.5)

// =====================================================================================
// Plates
// =====================================================================================
t_b = 3.5;                       // base: the legacy tray thickness under the box bolts (M4 x 35 grip)
t_p = 3.0;                       // panels
z_bt = z_seat + t_b;             // 18: base top
y_bo = -(by - 1.5);              // -62.5: back panel outer face (1.5 off the -Y wall)
y_bi = y_bo + t_p;               // -59.5: back panel inner face
x_wo = bx - 3;                   // 81.5: wing outer faces (3 mm for the lock-screw heads)
x_wi = x_wo - t_p;               // 78.5: wing inner faces
x_be = x_wi - 0.3;               // 78.2: base half-width and lock-block faces: a wing folds down past
                                 // them 0.3 clear, and its lock screws draw it onto the blocks
edge_in = 0.4;                   // a plate's edge stands this far inside any stop face or block face on
                                 // it; those are drawn from the bed instead (two faces in one plane with a
                                 // step between them leave zero-area facets in the mesh)
y_front = 61.5;                  // base front edge
y_wf = 58;                       // wing front edges
z_top = 158.3;                   // +X wing top = jack shelf top (the SMA lands' top, as control_77603)
z_wtop_m = 156;                  // -X wing top
z_btop = 156;                    // back panel top (the lid's antenna stations hang from z 162)
z_wb = 18.5;                     // wing bottom edges: 0.5 above the base top, so a folding wing never
                                 // passes beside the base's edge

// =====================================================================================
// Hinges: cone pins, print-in-place (gap = the repo's PIP clearance; pip_gate.py needs 0.35)
// =====================================================================================
r_k = 5;                         // knuckle radius = hinge-axis height above the bed
gap = 0.4;                       // PIP clearance, normal to every facing surface
g_ax = 0.5;                      // axial gap between knuckle faces
pin_beta = 55;                   // cone half-angle: its flank prints 35 degrees off vertical
pin_r = 3.2;                     // cone base radius
pin_h = pin_r / tan(pin_beta);
d_ax = gap / sin(pin_beta);      // axial shift that leaves `gap` normal to the cone
sock_rim = r_k - (pin_h + d_ax - g_ax) * tan(pin_beta);   // knuckle wall round a socket mouth
hinge_play = gap / cos(pin_beta);                         // radial play the cones allow
kn_nose = r_k * (sqrt(2) - 1);   // 45-degree bed chamfer under each knuckle, past the axis
r_cut = r_k * sqrt(1 + pow(sqrt(2) - 1, 2)) + gap;        // the other part's notch round a knuckle
g1 = (r_k - t_p) + 0.5;          // a moving plate's edge from its axis: 0.5 off the stop face when flat
stop_h = 6.5;                    // stop rib top above the axis
stop_t = 2.5;
// Base <-> back panel: axis along x. Full sets sit between the gland keep-outs; half sets sit
// outboard of the box-bolt nut collars (the only free runs on that edge).
y_ab = y_bo + r_k;               // -57.5
z_ab = z_seat + r_k;             // 19.5
// Back panel <-> wings: vertical axes in the two back corners.
x_aw = x_wo - r_k;               // 76.5
y_aw = y_bo + r_k;               // -57.5
// Sets [centre, stationary-knuckle length, moving-knuckle length, mode] along the axis in BODY
// coordinates. mode 0: stationary | moving | stationary. mode -1 / +1: one stationary knuckle,
// on the low / high side.
sets_b = [[-73.6, 3, 4.5, 1], [-20, 3, 6.8, 0], [20, 3, 6.8, 0], [73.6, 3, 4.5, -1]];
sets_w = [[46, 6, 9, 0], [90, 6, 9, 0], [132, 6, 9, 0]];
function S_segs(sets) = [for (s = sets) each concat(
    s[3] <= 0 ? [[s[0] - s[2] / 2 - g_ax - s[1], s[0] - s[2] / 2 - g_ax, 1]] : [],
    s[3] >= 0 ? [[s[0] + s[2] / 2 + g_ax, s[0] + s[2] / 2 + g_ax + s[1], -1]] : [])];
function M_segs(sets) = [for (s = sets) [s[0] - s[2] / 2, s[0] + s[2] / 2, s[3] <= 0, s[3] >= 0]];
assert(sock_rim >= 1.2, "knuckle wall round the cone socket under 1.2 mm");
for (s = concat(sets_b, sets_w))
    assert(s[2] >= (s[3] == 0 ? 2 : 1) * (pin_h + d_ax) + 1.2, "moving knuckle too short for its sockets");

// =====================================================================================
// Locks: M3 screws, driven from outside through a wing into a block (thread-forming pilot)
// =====================================================================================
m3_pilot = 2.5;                  // DESIGN M3 thread-forming pilot in PETG (TO TRIAL on the coupon)
m3_head_h = 2.5;                 // pan head: must fit the 3 mm between a wing and the box wall
lock_z = 26;                     // wing -> base blocks
lock_y = [-35, 45];
lock_blk = [12, 10];             // block size along the screw, across it (pilot 11 deep: M3 x 10 or x 12)
lock_blk_top = 31;               // under the RJ45 / USB plug room (z 31)
wlock_z = 151;                   // wing -> back panel block
wlock_h = 11;                    // screw axis off the back panel's outer face (y = y_bo + this)
wlock_blk_q = [146, 156];
wlock_blk_h = 16;
assert(bx - x_wo >= m3_head_h + 0.4, "lock-screw heads do not fit between the wing and the box wall");
assert(y_bo + wlock_h - (y_aw + g1) >= 3.4, "wing lock hole too near the wing's hinge edge");

// =====================================================================================
// Board stack and SMA service jacks: POSITIONS KEPT from control_77603/parameters.scad
// (ctw_tx, ctw_ty, ctw_shelf_z + ctw_boss_h, sc_joints, Zc + sc_plate_z[1], gn_land_t)
// =====================================================================================
stk_x0 = -46;                    // board u = 0 edge (microSD end); u runs +X
stk_y0 = -6.6;                   // board v = 0 edge (USB-C / HDMI edge); v runs +Y
stk_z0 = 34;                     // Alta PCB underside
pi_holes = [[3.5, 3.5], [61.5, 3.5], [3.5, 52.5], [61.5, 52.5]];   // 58 x 49, Pi 5 drawing RP-008347
alta_pcb = [85.6, 56.5];         // measured outline (the larger one), bret.dk review
jacks = [[25, 3.2], [33.2, 27.6], [37, 44.5]];   // Pi HaLow, GNSS, Alta HaLow
jack_names = ["PI", "GNSS", "ALTA"];
jack_land_t = 3.0;               // SMA-F D-flat bulkhead: panel 3.175 max (Linx CSH-SGFB note 12)
jack_hole_d = 6.5;               // Linx recommended panel hole
jack_hole_flat = 6.0;            // flat to the opposite arc
shelf_z = [z_top - jack_land_t, z_top];          // 155.3 .. 158.3
// Posts beside the stack: they bound its sway (1.2 mm off the board edges, as the old rack posts)
// and carry the jack shelf's free end. One M3 screw down through the shelf into each post top.
post_x = [[16, 36], [16, 33.5]];  // -Y post; +Y post (between the camera-port mouth, x 15, and the tower nuts, x 34)
post_gap = 1.2;
post_d = [8, 10];                // post depth along y: -Y post (the relays stand 3.7 mm behind it), +Y post
post_y = [[stk_y0 - post_gap - post_d[0], stk_y0 - post_gap],
          [stk_y0 + alta_pcb[1] + post_gap, stk_y0 + alta_pcb[1] + post_gap + post_d[1]]];
post_pilot_depth = 12;
shelf_x0 = 19.5;                 // shelf free edge (the jack plate ran from 15.6; the posts moved +X)
shelf_y = [post_y[0][0], post_y[1][1]];          // -15.8 .. 61.1
// Window in the shelf: the lid's GNSS jumper hangs its U-loop here (control_77603: x 49.5..52.5,
// y 26.1..44.6, down to z 98), so the shelf leaves it open, as the old clip plate did.
shelf_plate_x1 = 42.6;           // old clip plate's +X edge (0.4 off the lid GNSS jack column)
shelf_win_y = [22, 47.5];
shelf_win_fillet = 5;            // 45-degree corners: the printed bridge over the window is 15.5 mm

// =====================================================================================
// Geometry helpers
// =====================================================================================
module box3(a, b) translate(a) cube(b - a);
// 2D (x, y) -> body (y, z), extruded along +x from x0
module along_x(x0, len) translate([x0, 0, 0]) rotate([90, 0, 90]) linear_extrude(len) children();
// Local panel frames -> body. Each is a rotation (no mirror), so labels read correctly.
module place_back() multmatrix([[-1, 0, 0, 0], [0, 0, 1, y_bo], [0, 1, 0, 0], [0, 0, 0, 1]]) children();   // x = -p, y = y_bo + h, z = q
module place_wing(s) {
    if (s > 0) multmatrix([[0, 0, -1, x_wo], [-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]) children();        // x = x_wo - h, y = -p, z = q
    else multmatrix([[0, 0, 1, -x_wo], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]) children();               // x = -x_wo + h, y = p, z = q
}
// Fold transforms (body coordinates): 90 = folded, 0 = flat.
module fold_back(a) translate([0, y_ab, z_ab]) rotate([90 - a, 0, 0]) translate([0, -y_ab, -z_ab]) children();
module fold_wing(s, a) translate([s * x_aw, y_aw, 0]) rotate([0, 0, -s * (90 - a)]) translate([-s * x_aw, -y_aw, 0]) children();

// ---- hinge parts, in an AXIS FRAME: axis along +X at (y 0, z r_k); this part's plate lies toward
// +Y with its bed face at z 0. `flip`: the frame's X runs against the body coordinate.
module kn2d(t) hull() {
    translate([0, r_k]) circle(r = r_k);
    translate([-kn_nose, 0]) square([kn_nose + r_k + 2, e]);
    translate([r_k, 0]) square([2, t]);
}
module S_knuckles(sets, t, flip = false) for (g = S_segs(sets)) {
    x0 = flip ? -g[1] : g[0];
    len = g[1] - g[0];
    dir = flip ? -g[2] : g[2];
    along_x(x0, len) kn2d(t);
    translate([dir > 0 ? x0 + len - e : x0 + e, 0, r_k]) rotate([0, dir > 0 ? 90 : -90, 0])
        cylinder(r1 = pin_r, r2 = 0, h = pin_h + e);
}
module M_knuckles(sets, t, flip = false) difference() {
    for (g = M_segs(sets)) along_x(flip ? -g[1] : g[0], g[1] - g[0]) kn2d(t);
    hs = pin_h + d_ax + 0.5;
    for (g = M_segs(sets)) {
        x0 = flip ? -g[1] : g[0];
        x1 = flip ? -g[0] : g[1];
        if (flip ? g[3] : g[2]) translate([x0 - g_ax - 0.5, 0, r_k]) rotate([0, 90, 0])
            cylinder(r1 = hs * tan(pin_beta), r2 = 0, h = hs);
        if (flip ? g[2] : g[3]) translate([x1 + g_ax + 0.5, 0, r_k]) rotate([0, -90, 0])
            cylinder(r1 = hs * tan(pin_beta), r2 = 0, h = hs);
    }
}
// What this part must leave free round the OTHER part's knuckles (segments `segs`, +-g_ax).
module hinge_notch(segs, flip = false) for (g = segs) {
    x0 = (flip ? -g[1] : g[0]) - g_ax;
    translate([x0, 0, r_k]) rotate([0, 90, 0]) cylinder(r = r_cut, h = g[1] - g[0] + 2 * g_ax, $fn = 48);
}
// Stop rib of the stationary part: its face stands (r_k - t_p) past the axis, where the folded
// panel's inner face lands. Left out over the moving knuckles.
module stop_rib(a0, a1, t, msegs, flip = false) {
    cuts = [for (g = msegs) flip ? [-g[1] - g_ax, -g[0] + g_ax] : [g[0] - g_ax, g[1] + g_ax]];
    difference() {
        translate([a0, -(r_k - t_p), 0]) cube([a1 - a0, stop_t, r_k + stop_h]);     // from the bed
        for (c = cuts) translate([c[0], -r_k, 0]) cube([c[1] - c[0], 2 * r_k, 4 * r_k]);
    }
}
// Axis frames: base<->back in the base (body) and in the back panel's local frame; back<->wing in
// the back panel's local frame and in each wing's local frame.
module af_base() translate([0, y_ab, z_seat]) children();
module af_back() translate([0, z_ab, 0]) children();                      // X = p = -x: flip
module af_back_wing(s) translate([-s * x_aw, 0, 0]) rotate([0, 0, s > 0 ? -90 : 90]) children();   // s > 0: X = -q: flip
module af_wing(s) translate([s > 0 ? -y_aw : y_aw, 0, 0]) rotate([0, 0, s > 0 ? 90 : -90]) children();   // s < 0: X = -q: flip

// =====================================================================================
// BASE (body coordinates)
// =====================================================================================
module base_plate_2d() difference() {
    hull() {
        translate([-(x_be - edge_in), y_bi + edge_in]) square([2 * (x_be - edge_in), 10]);
        for (s = [-1, 1]) translate([s * (x_be - edge_in - 5), y_front - 5]) circle(r = 5);
    }
    for (p = tray_fixings) translate(p) circle(d = tray_fixing_d, $fn = 24);
}
function post_mid(i) = [(post_x[i][0] + post_x[i][1]) / 2, (post_y[i][0] + post_y[i][1]) / 2];
module base_posts() for (i = [0, 1])
    box3([post_x[i][0], post_y[i][0], z_bt - e], [post_x[i][1], post_y[i][1], shelf_z[0]]);
// Blocks standing on a plate's edge are drawn from the plate's underside: a block that started
// 0.01 inside the plate would leave a zero-area sliver in the shared edge face.
module base_lock_blocks() for (s = [-1, 1], y = lock_y)
    translate([s > 0 ? x_be - lock_blk[0] : -x_be, y - lock_blk[1] / 2, z_seat])
        cube([lock_blk[0], lock_blk[1], lock_blk_top - z_seat]);
module base_lock_pilots() for (s = [-1, 1], y = lock_y)
    translate([s * (x_wi + 1), y, lock_z]) rotate([0, -s * 90, 0]) cylinder(d = m3_pilot, h = lock_blk[0] + 0.5, $fn = 20);
module base_post_pilots() for (i = [0, 1])
    translate([post_mid(i)[0], post_mid(i)[1], shelf_z[0] - post_pilot_depth])
        cylinder(d = m3_pilot, h = post_pilot_depth + 1, $fn = 20);
module base_solid() {
    translate([0, 0, z_seat]) linear_extrude(t_b) base_plate_2d();
    af_base() S_knuckles(sets_b, t_b);
    af_base() stop_rib(-(x_wi - 2.5), x_wi - 2.5, t_b, M_segs(sets_b));   // ends 2.5 inside the wings' faces
    base_posts();
    base_lock_blocks();
    base_details_add();
}
module base() difference() {
    base_solid();
    af_base() hinge_notch(M_segs(sets_b));
    base_lock_pilots();
    base_post_pilots();
    base_details_cut();
    for (p = gland_centres) translate([p[0], p[1], z_seat - 1]) cylinder(d = gland_keepout_d, h = ko_gland_top - z_seat + 1, $fn = 64);
}

// =====================================================================================
// BACK PANEL (local: p = -x, q = z, h off the outer face)
// =====================================================================================
back_q0 = z_ab + g1;             // 22: bottom edge when folded
module back_plate_2d() difference() {
    translate([-(x_wi - edge_in), back_q0]) square([2 * (x_wi - edge_in), z_btop - back_q0]);
    // notches over the gland keep-outs: the d 26 keep-out is 7.7 wide where the folded panel
    // passes 10.5 behind each gland centre, and stands to z 30.5
    for (p = gland_centres) hull() {
        translate([-p[0] - 8.5, back_q0 - 1]) square([17, 2]);
        for (d = [-5.5, 5.5]) translate([-p[0] + d, ko_gland_top - 2]) circle(r = 3);
    }
}
module back_wing_stop(s) af_back_wing(s) {
    // rib along the side edge; the axis frame's X runs along -q (s > 0) or +q (s < 0)
    if (s > 0) stop_rib(-(z_btop - 4), -28, t_p, M_segs(sets_w), flip = true);
    else stop_rib(28, z_btop - 4, t_p, M_segs(sets_w));
}
module back_wing_blocks() for (s = [-1, 1])
    translate([s > 0 ? -x_wi : x_wi - lock_blk[0], wlock_blk_q[0], 0])
        cube([lock_blk[0], wlock_blk_q[1] - wlock_blk_q[0], wlock_blk_h]);
module back_wing_pilots() for (s = [-1, 1])
    translate([-s * (x_wi + 1), wlock_z, wlock_h]) rotate([0, s * 90, 0]) cylinder(d = m3_pilot, h = lock_blk[0] + 0.5, $fn = 20);
module back_local() difference() {
    union() {
        linear_extrude(t_p) back_plate_2d();
        af_back() M_knuckles(sets_b, t_p, flip = true);
        for (s = [-1, 1]) {
            af_back_wing(s) S_knuckles(sets_w, t_p, flip = s > 0);
            back_wing_stop(s);
        }
        back_wing_blocks();
        back_details_add();
    }
    af_back() hinge_notch(S_segs(sets_b), flip = true);
    for (s = [-1, 1]) af_back_wing(s) hinge_notch(M_segs(sets_w), flip = s > 0);
    back_wing_pilots();
    back_details_cut();
}

// =====================================================================================
// WINGS (local: q = z, h off the outer face; +X wing p = -y, -X wing p = y)
// =====================================================================================
function wing_top(s) = s > 0 ? z_top - edge_in : z_wtop_m;    // +X: the shelf top stands 0.4 proud
module wing_plate_2d(s) difference() {
    // hinge edge at |p| = -(y_aw + g1), front edge at |p| = y_wf, on opposite sides for the two wings
    if (s > 0) translate([-y_wf, z_wb]) square([y_wf - (y_aw + g1), wing_top(s) - z_wb]);
    else translate([y_aw + g1, z_wb]) square([y_wf - (y_aw + g1), wing_top(s) - z_wb]);
    // lock-screw clearance holes
    for (y = lock_y) translate([s > 0 ? -y : y, lock_z]) circle(d = m3_clear, $fn = 24);
    translate([(s > 0 ? -1 : 1) * (y_bo + wlock_h), wlock_z]) circle(d = m3_clear, $fn = 24);
    // +X wing: window round the breather fitting
    if (s > 0) translate([-(ko_vent[1][1] + 1), z_wb - 1]) square([ko_vent[1][1] - ko_vent[0][1] + 2, ko_vent[1][2] + 3 - z_wb + 1]);
}
// Jack shelf on the +X wing: a wall standing on the wing's inner face in the print pose.
// Profile in the wing's (p, h): p = -y, h = x_wo - x.
module shelf_2d() {
    h0 = 0;                                // from the bed, through the wing plate
    h1 = x_wo - shelf_plate_x1;            // 38.9: where the jack plate starts
    h2 = x_wo - shelf_x0;                  // 62: free edge
    f = shelf_win_fillet;
    over = shelf_y[1] - y_wf;              // the plate runs past the wing's front edge: 45-degree corbel
    difference() {
        polygon([[-y_wf + edge_in, h0], [-shelf_y[0], h0], [-shelf_y[0], h2], [-shelf_y[1], h2],
                 [-shelf_y[1], h1 + 4], [-y_wf + edge_in, h1 + 4 - over - edge_in]]);
        polygon([[-shelf_win_y[0], h0 - 1], [-shelf_win_y[0], h1 - f], [-shelf_win_y[0] - f, h1],
                 [-shelf_win_y[1] + f, h1], [-shelf_win_y[1], h1 - f], [-shelf_win_y[1], h0 - 1]]);
        // M3 clearance for the two post screws (slots along h take up the fold's play)
        for (i = [0, 1]) hull() for (d = [-1, 1])
            translate([-post_mid(i)[1], x_wo - post_mid(i)[0] + d]) circle(d = m3_clear, $fn = 24);
        // SMA-F D-flat bulkhead holes, flat toward the free edge (it prints as the hole's flat roof)
        for (j = jacks) translate([-j[1], x_wo - j[0]]) intersection() {
            circle(d = jack_hole_d, $fn = 48);
            translate([-jack_hole_d, -jack_hole_d]) square([2 * jack_hole_d, jack_hole_d / 2 + jack_hole_flat]);
        }
    }
}
module shelf() translate([0, shelf_z[1], 0]) rotate([90, 0, 0]) linear_extrude(jack_land_t) shelf_2d();
module wing_local(s) difference() {
    union() {
        linear_extrude(t_p) wing_plate_2d(s);
        af_wing(s) M_knuckles(sets_w, t_p, flip = s < 0);
        if (s > 0) shelf();
        wing_details_add(s);
    }
    af_wing(s) hinge_notch(S_segs(sets_w), flip = s < 0);
    wing_details_cut(s);
}

// =====================================================================================
// MOUNTS. Every item is screwed down on risers:
//  - fixed risers where the hole pattern is published (stack, PCA9685, Pololu #2806);
//  - SLOTTED RAILS where it is not on record (relays, converters, INA3221): an M2.5 kit standoff
//    or screw forms its thread in the slot's two walls anywhere along it.
// =====================================================================================
m25_pilot = 2.2;                 // DESIGN M2.5 thread-forming pilot in PETG (TO TRIAL on the coupon)
m2_pilot = 1.7;                  // DESIGN M2 thread-forming pilot (the Pololu's holes are d 2.18)
riser_h = 5;                     // board underside above the panel (header pin tails are 2..3 mm)
riser_od = 6;
riser_m2_od = 4.6;               // the Pololu's holes are 2.8 from two edges
pilot_floor = 1.4;               // plate left under a pilot or a rail slot
stk_riser_h = stk_z0 - z_bt;     // 16: the stack keeps control_77603's height
stk_riser_od = 7;
stk_pilot_depth = 9;             // kit standoff male thread 6 (TO CONFIRM): 4.4 below the Alta's PCB
// Stack envelope from control_77603's spacings (each an ESTIMATE): Alta PCB underside z 34, top
// HaLow board top z 107.6, its card and U.FL to z 119.1, 2.5 spare for a taller stack.
stk_top = stk_z0 + 87.6;         // 121.6
stk_x1 = 42.6;                   // RJ45 / USB shells: 3 past the u = 85 edge (Pi 5 drawing), Alta 85.6 long
// Pad = two long slotted rails (A on the pad's edge, B at v = vb) and a slotted crossbar at the
// corner. An eared brick takes two screws on one long rail. A board with four corner holes takes
// two on rail A and one on the crossbar: THREE screws, the fourth corner hangs free. Boards go on
// kit standoffs screwed into the slots, so their solder tails clear the rails. A brick with no
// holes is tied down through the belt loops under the long rails, not screwed.
rail_w = 7;
rail_h = 5;
rail_slot = 2.1;                 // DESIGN: M2.5 (2.5 major) bites 0.2 into each wall (TO TRIAL on the coupon)
loop_w = 12;                     // belt loop under each long rail: a 12 x 2.2 tunnel for a strap or tie
loop_h = 2.2;
// Published board data.
// PCA9685, Adafruit #815 (clones copy it: TO MEASURE): 62.5 x 25.4, holes 55.9 x 19.05 c-c, d 2.5
// (https://learn.adafruit.com/16-channel-pwm-servo-driver/downloads). An M2.5 screw is a snug
// fit in a 2.5 hole; clones are usually drilled 3.0.
pca_size = [62.5, 25.4];
pca_holes = [[3.3, 3.175], [59.2, 3.175], [3.3, 22.225], [59.2, 22.225]];
// Pololu #2806 (https://www.pololu.com/file/0J2021/pololu-4-channel-rc-servo-multiplexer-dimensions.pdf):
// 24.6 x 24.6 x 1.02, two d 2.18 holes on one edge, 2.8 from it and from each end. The far
// corners rest on two posts that reach 1.2 under them (the pin tails stand further in).
pol_size = [24.6, 24.6];
pol_holes = [[2.8, 2.8], [21.8, 2.8]];
pol_rests = [[-2.8, 23.4], [23.4, 23.4]];        // 4 x 4 posts, lower-left corners
plug_h = 16.5;                   // ESTIMATE servo / Dupont plug top above a PCB
pcb_t = 1.6;
// Pads [name, corner [p, q], rot, Lu, Lv, vb, capacity above the rail tops]. rot 0: rails along
// +p, crossbar along +q. rot 1: rails along +q, crossbar along +p. Capacities are DESIGN
// envelopes, not fits: relay 6 standoff + 26 module (HiLetgo 30 A about 75 x 42 x 26, ESTIMATE);
// converter 26.5 (the old strap bays' depth); INA3221 6 + 11.
back_pads = [];                  // p = -x: the relays have fixed risers (back_boards)
// 5 V 30 A one-channel opto relay module (the HiLetgo pack's board, as sold by several vendors):
// 72 x 40 x 24, four d 3.1 holes on 44.5 x 27.5 (abra-electronics DR-RM-1-5 and matching listings;
// NOT confirmed against the owner's boards: check on the fit plate). The listings do not say where
// the pattern sits on the board: it is ASSUMED centred. Stood upright, long edge vertical.
relay_size = [40, 72];
relay_holes = [[6.25, 13.75], [33.75, 13.75], [6.25, 58.25], [33.75, 58.25]];
relay_h = 24;
// INA3221: Adafruit #6062 (38.354 x 22.86 from its EAGLE file, 10.5 tall). Holes ASSUMED at
// Adafruit's usual 0.1 in from each corner, d 2.5: 33.27 x 17.78. The purple 38.6 x 31.6 module
// has four corner holes with no published spacing: it needs its own numbers here.
ina_size = [38.354, 22.86];
ina_holes = [[2.54, 2.54], [35.814, 2.54], [2.54, 20.32], [35.814, 20.32]];
ina_h = 11;
back_boards = [
    ["K-PI RELAY", [-43, 78], relay_size, relay_holes, [], m25_pilot, riser_od, ["K-PI", "RELAY"], relay_h],
    ["K-ALTA RELAY", [3, 78], relay_size, relay_holes, [], m25_pilot, riser_od, ["K-ALTA", "RELAY"], relay_h],
];
wing_m_boards = [
    ["INA3221", [-4, 72], ina_size, ina_holes, [], m25_pilot, riser_od, ["INA3221", "0X40"], ina_h],
];
wing_m_pads = [                  // -X wing, p = y
    ["USB-C ALTA", [-45, 39.5], 1, 52, 36, 18, 26.5],
    ["STEER CONV L", [-45, 105.5], 0, 41.5, 38, 19, 26.5],
    ["STEER CONV R", [8.5, 105.5], 0, 45, 38, 19, 26.5],
];
wing_p_pads = [                  // +X wing, p = -y
    ["USB-C PI", [17.5, 39.5], 1, 52, 31, 15.5, 26.5],
];
// Fixed boards [name, corner [p, q], size, holes, rest posts, pilot d, riser od, label lines].
wing_p_boards = [
    ["PCA9685 PI", [-54.5, 96], pca_size, pca_holes, [], m25_pilot, riser_od, ["PCA9685 PI", "0X41 STEER"]],
    ["PCA9685 ALTA", [-54.5, 126], pca_size, pca_holes, [], m25_pilot, riser_od, ["PCA9685 ALTA", "THROTTLE"]],
    ["2806 MUX", [21, 112], pol_size, pol_holes, pol_rests, m2_pilot, riser_m2_od, ["2806", "MUX"]],
];
function pads_of(b) = b == "back" ? back_pads : b == "wing_m" ? wing_m_pads : b == "wing_p" ? wing_p_pads : [];
function boards_of(b) = b == "wing_p" ? wing_p_boards : b == "back" ? back_boards : b == "wing_m" ? wing_m_boards : [];
// Cable-tie slot pairs [p, q, along q?] (3 x 9 slots, 14 apart): harness and wiring, not mounts.
tie = [3, 9, 14];
back_ties = [[-20, 46, 1], [-20, 62, 1], [20, 46, 1], [20, 62, 1]];
wing_m_ties = [[45, 34, 1], [45, 60, 1], [45, 86, 1]];
wing_p_ties = [[-30, 86, 0], [0, 86, 0]];
function ties_of(b) = b == "back" ? back_ties : b == "wing_m" ? wing_m_ties : b == "wing_p" ? wing_p_ties : [];
// Keep-outs carried over from control_77603 (body boxes) and two of this design's own.
ko_usbc = [[-42.5, -37, 31], [-27, -7, 74]];     // Pi / Alta USB-C plugs + bend
ko_plugs = [[stk_x1, -8, 31], [x_wi, 50, 90]];   // RJ45 / USB plugs + bend (ran to x 80: the wings stand 1.5 further in)
ko_patch = [[46, -12.4, 37], [x_wi, -5.2, 79]];  // Ethernet patch slack coil
ko_gnss_u = [[49.5, 26.1, 98], [52.5, 44.6, ceiling]];   // lid GNSS jumper's U-loop
ko_gnss_coil = [[39.6, 21.5, 95.2], [45.6, 43.5, 120]];  // GNSS tower lead's spare coil
ko_sd = [[-62, 5, 26], [stk_x0, 38, 67]];        // DESIGN: both microSD cards pull out toward -X
// Box bolts (flipped, as control_77603): M4 x 35 up from under the arm layer into a plain M4 nut
// held in a crush-rib collar on the base, so the box still comes off from below.
nut_af = 7;                      // ISO 4032 M4
nut_h = 3.2;
nut_pocket_d = lid_nut_pocket_d; // 8.5 across corners
collar_d = 11;
collar_h = lid_nut_pocket_depth; // 3.6
nut_crush = 0.2;                 // CALIBRATION: crush-rib bite per rib (raise it if a nut falls out)
nut_rib_w = 1.2;
nut_lead = 1.2;                  // plain hex mouth above the ribs: a nut set in it cannot spin
bolt_tip_max = 6;                // room kept over each seated nut for the bolt's end
label_t = 0.6;
label_font = "Liberation Sans:style=Bold";

module riser(t, h, od) translate([0, 0, t - e]) {
    cylinder(d = od, h = h + e);
    cylinder(d1 = od + 2 * min(2, h / 3), d2 = od, h = min(2, h / 3));     // 45-degree root
}
module pilot(t, h, d, depth) translate([0, 0, t + h - depth]) cylinder(d = d, h = depth + 1, $fn = 16);
module label(pos, lines, size = 4.5, t = t_p, rot = 0, halign = "center") if (labels)
    translate([pos[0], pos[1], t - e]) rotate([0, 0, rot]) linear_extrude(label_t + e)
        for (i = [0 : len(lines) - 1]) translate([0, -i * size * 1.45])
            text(lines[i], size = size, font = label_font, halign = halign, valign = "center", $fn = 8);

// ---- pads (panel-local) ----
// Pad frame: u along the long rails, v along the crossbar. rot 1 swaps them (a mirror: no text inside).
module pad_frame(pd) translate([pd[1][0], pd[1][1], 0]) {
    if (pd[2] == 1) rotate([0, 0, 90]) mirror([0, 1, 0]) children();
    else children();
}
module rail_add(len) translate([-rail_w / 2, -rail_w / 2, t_p - e]) cube([len + rail_w / 2, rail_w, rail_h + e]);
module rail_slot_cut(len) translate([-1, -rail_slot / 2, pilot_floor]) cube([len - 1.5, rail_slot, t_p + rail_h]);
module rail_loop_cut(len) translate([len / 2 - loop_w / 2, -rail_w / 2 - 1, t_p]) cube([loop_w, rail_w + 2, loop_h]);
module pad_add(pd) pad_frame(pd) {
    rail_add(pd[3]);
    if (pd[5] > 0) translate([0, pd[5], 0]) rail_add(pd[3]);
    rotate([0, 0, 90]) rail_add(pd[4]);
}
module pad_cut(pd) pad_frame(pd) {
    rail_slot_cut(pd[3]);
    rotate([0, 0, 90]) rail_slot_cut(pd[4]);
    if (pd[5] > 0) {
        translate([0, pd[5], 0]) rail_slot_cut(pd[3]);
        rail_loop_cut(pd[3]);
        translate([0, pd[5], 0]) rail_loop_cut(pd[3]);
    }
}
module pad_ghost(pd) pad_frame(pd)
    translate([-rail_w / 2, -rail_w / 2, t_p + rail_h]) cube([pd[3] + rail_w / 2, pd[4] + rail_w / 2, pd[6]]);
module pad_label(pd) {
    band = pd[5] > 0 ? pd[5] : 18;                // between rails A and B, or beside a lone rail A
    if (pd[2] == 1) label([pd[1][0] + band / 2, pd[1][1] + pd[3] / 2 + 2], [pd[0]], 4.2, rot = 90);
    else label([pd[1][0] + pd[3] / 2 + 2, pd[1][1] + band / 2], [pd[0]], 4.2);
}
// ---- fixed boards (panel-local) ----
module board_add(bd) translate([bd[1][0], bd[1][1], 0]) {
    for (hh = bd[3]) translate(hh) riser(t_p, riser_h, bd[6]);
    for (r = bd[4]) translate([r[0], r[1], t_p - e]) cube([4, 4, riser_h + e]);
}
module board_cut(bd) translate([bd[1][0], bd[1][1], 0])
    for (hh = bd[3]) translate(hh) pilot(t_p, riser_h, bd[5], riser_h + t_p - pilot_floor);
module board_ghost(bd) translate([bd[1][0], bd[1][1], t_p + riser_h])
    cube([bd[2][0], bd[2][1], pcb_t + (len(bd) > 8 ? bd[8] : plug_h)]);
module board_label(bd) label([bd[1][0] + bd[2][0] / 2, bd[1][1] + bd[2][1] / 2 + (len(bd[7]) - 1) * 2.6],
                             bd[7], bd[2][0] > 40 ? 4.2 : 3.6);
module tie_cut(tq) for (d = [-1, 1])
    translate([tq[0] + (tq[2] ? d * tie[2] / 2 : 0), tq[1] + (tq[2] ? 0 : d * tie[2] / 2), t_p / 2])
        cube(tq[2] ? [tie[0], tie[1], t_p + 2] : [tie[1], tie[0], t_p + 2], center = true);
module panel_mounts_add(b) {
    for (pd = pads_of(b)) { pad_add(pd); pad_label(pd); }
    for (bd = boards_of(b)) { board_add(bd); board_label(bd); }
}
module panel_mounts_cut(b) {
    for (pd = pads_of(b)) pad_cut(pd);
    for (bd = boards_of(b)) board_cut(bd);
    for (tq = ties_of(b)) tie_cut(tq);
}
module panel_ghosts(b) {
    for (pd = pads_of(b)) pad_ghost(pd);
    for (bd = boards_of(b)) board_ghost(bd);
}

// ---- base details (body coordinates) ----
function stk_xy(h) = [stk_x0 + h[0], stk_y0 + h[1]];
base_ribs = [                    // [x0, y0, x1, y1], 4 tall: under the stack's 16 mm risers
    [-56, 58, 56, 61], [-68, -22, 68, -19], [-51.5, -19, -48.5, 58], [48.5, -19, 51.5, 58],
];
post_fin_t = 3;
// Root gussets [length along the base, height up the post]. The posts print 137 mm tall, so each
// is braced in both directions as far as its neighbours allow.
post_fin_x = [[[14, 22], [14, 22]],     // -Y post: toward -x, toward +x (under the patch-cable channel)
              [[14, 40], [14, 15]]];    // +Y post: toward -x, toward +x (under the camera-tower nut at z 34)
post_fin_y = [[24, 57], [11, 11]];      // -Y post: buttress toward -Y, under the relays (z 77);
                                        // +Y post: toward the stack, under the Alta (z 31)
module post_fins() {
    for (i = [0, 1], k = [0, 1]) {
        sx = k == 0 ? -1 : 1;
        f = post_fin_x[i][k];
        translate([k == 0 ? post_x[i][0] : post_x[i][1], post_mid(i)[1] + post_fin_t / 2, z_bt - e])
            rotate([90, 0, 0]) linear_extrude(post_fin_t) polygon([[0, 0], [sx * f[0], 0], [0, f[1]]]);
    }
    for (i = [0, 1]) translate([post_mid(i)[0] - post_fin_t / 2, post_y[i][0], z_bt - e])
        rotate([90, 0, 90]) linear_extrude(post_fin_t) polygon([[0, 0], [-post_fin_y[i][0], 0], [0, post_fin_y[i][1]]]);
}
module nut_collars() for (p = tray_fixings) translate([p[0], p[1], z_bt - e]) cylinder(d = collar_d, h = collar_h + e, $fn = 48);
module nut_pocket_at(p, z0) {                   // z0: the plate's underside
    translate([p[0], p[1], z0 - 1]) cylinder(d = tray_fixing_d, h = t_b + 2, $fn = 24);
    translate([p[0], p[1], z0 + t_b]) difference() {
        cylinder(d = nut_pocket_d, h = collar_h + 1, $fn = 6);
        for (a = [30, 150, 270]) rotate([0, 0, a])
            translate([nut_af / 2 - nut_crush, -nut_rib_w / 2, -1])
                cube([nut_pocket_d * cos(30) / 2 - nut_af / 2 + nut_crush + 1, nut_rib_w, collar_h - nut_lead + 1]);
    }
}
module nut_pockets() for (p = tray_fixings) nut_pocket_at(p, z_seat);
module base_details_add() {
    for (h = pi_holes) translate(stk_xy(h)) riser(z_bt, stk_riser_h, stk_riser_od);
    for (r = base_ribs) box3([r[0], r[1], z_bt - e], [r[2], r[3], z_bt + 4]);
    post_fins();
    nut_collars();
    translate([0, 0, z_bt - t_b]) {
        label([-13.5, 26], ["ALTA + PI 5 STACK", "M2.5 KIT STANDOFFS"], 5, t = t_b);
        label([-13.5, 6], ["RJ45 / USB END >>"], 4.2, t = t_b);
    }
}
module base_details_cut() {
    for (h = pi_holes) translate(stk_xy(h)) pilot(z_bt, stk_riser_h, m25_pilot, stk_pilot_depth);
    nut_pockets();
}
module back_details_add() {
    panel_mounts_add("back");
    // top edge flange between the two wing-lock blocks
    box3([-(x_wi - lock_blk[0] - 2.5), z_btop - 3, t_p - e], [x_wi - lock_blk[0] - 2.5, z_btop - 0.5, t_p + rail_h]);
    label([0, 70], ["HARNESS TIES"], 4.2);
}
module back_details_cut() { panel_mounts_cut("back"); }
module wing_details_add(s) {
    b = s > 0 ? "wing_p" : "wing_m";
    panel_mounts_add(b);
    // front edge flange (above the lock holes), and the -X wing's top edge flange
    box3([s > 0 ? -y_wf + 0.5 : y_wf - 3, 34, t_p - e], [s > 0 ? -y_wf + 3 : y_wf - 0.5, s > 0 ? shelf_z[0] + e : wing_top(s) - 0.5, t_p + rail_h]);
    if (s < 0) box3([-44, z_wtop_m - 3, t_p - e], [y_wf - 0.5, z_wtop_m - 0.5, t_p + rail_h]);
}
module wing_details_cut(s) {
    panel_mounts_cut(s > 0 ? "wing_p" : "wing_m");
    // jack names engraved in the shelf's top face (read from above)
    if (s > 0 && labels) multmatrix([[0, -1, 0, 0], [0, 0, 1, 0], [-1, 0, 0, x_wo], [0, 0, 0, 1]])
        for (n = [["PI", [36, -8]], ["GNSS", [26.5, 16.5]], ["ALTA", [27, 37]]])
            translate([n[1][0], n[1][1], z_top - 0.5]) linear_extrude(1)
                text(n[0], size = 4, font = label_font, halign = "center", valign = "center", $fn = 8);
}

// ---- ghosts: what each body carries (design envelopes), body coordinates, folded ----
stk_ports_top = 81;              // Pi 5 USB stack top (PCB top z 64.8 + 16, ESTIMATE)
module ghost_base() {
    box3([stk_x0, stk_y0, stk_z0], [stk_x1, stk_y0 + alta_pcb[1], stk_ports_top]);
    box3([stk_x0, stk_y0, stk_ports_top - e], [stk_x0 + alta_pcb[0], stk_y0 + alta_pcb[1], stk_top]);
}
module ghost_of(b) {
    if (b == "base") ghost_base();
    else if (b == "back") place_back() panel_ghosts("back");
    else if (b == "wing_p") place_wing(1) panel_ghosts("wing_p");
    else if (b == "wing_m") place_wing(-1) panel_ghosts("wing_m");
}
module all_ghosts(aw = 90, ab = 90) {
    ghost_of("base");
    fold_back(ab) ghost_of("back");
    for (s = [-1, 1]) fold_back(ab) fold_wing(s, aw) ghost_of(s > 0 ? "wing_p" : "wing_m");
}
module keepouts() {
    for (p = gland_centres) translate([p[0], p[1], box_floor]) cylinder(d = gland_keepout_d, h = gland_keepout_h, $fn = 64);
    box3(ko_vent[0], ko_vent[1]);
    box3(ko_cam_port[0], ko_cam_port[1]);
    for (k = ko_nuts) box3(k[0], k[1]);
    for (k = [ko_usbc, ko_plugs, ko_patch, ko_gnss_u, ko_gnss_coil, ko_sd]) box3(k[0], k[1]);
}
module lid_space() {
    enclosure_lid_closed();
    antenna_lid_keepout();
    box3([-bx, -by, ceiling], [bx, by, box_top]);
}
module bolt_columns() for (p = tray_fixings)
    translate([p[0], p[1], z_bt + 0.05]) cylinder(d = 6, h = nut_h + bolt_tip_max, $fn = 24);

// =====================================================================================
// Assembly
// =====================================================================================
module back_body() place_back() back_local();
module wing_body(s) place_wing(s) wing_local(s);
module carrier(aw = 90, ab = 90) {
    base();
    fold_back(ab) back_body();
    for (s = [-1, 1]) fold_back(ab) fold_wing(s, aw) wing_body(s);
}
print_x = 2 * (x_aw + y_wf - y_aw);
print_y = y_front - (y_ab - (z_top - z_ab));
print_z = shelf_z[0] - z_seat;
echo(str("PRINT pose ", print_x, " x ", print_y, " x ", print_z, " mm; hinge radial play ",
         hinge_play, "; socket rim ", sock_rim));
echo(str("AXES y_ab=", y_ab, " z_ab=", z_ab, " x_aw=", x_aw, " y_aw=", y_aw));   // probe_carrier.py reads this
assert(print_x <= 400 && print_y <= 400 && print_z <= 490, "print pose exceeds the printer");

// =====================================================================================
// Probes (probe_carrier.py): each is an intersection that must be empty, or a contact that must not be
// =====================================================================================
function n_items(b) = len(pads_of(b)) + len(boards_of(b));
module item_ghost(b, i) {
    if (i < len(pads_of(b))) pad_ghost(pads_of(b)[i]);
    else board_ghost(boards_of(b)[i - len(pads_of(b))]);
}
module place_of(b) {
    if (b == "back") place_back() children();
    else if (b == "wing_p") place_wing(1) children();
    else place_wing(-1) children();
}
module bodies_overlap() {
    intersection() { base(); back_body(); }
    for (s = [-1, 1]) {
        intersection() { base(); wing_body(s); }
        intersection() { back_body(); wing_body(s); }
    }
    intersection() { wing_body(1); wing_body(-1); }
}
module ghost_pairs_overlap() {
    names = ["base", "back", "wing_p", "wing_m"];
    for (i = [0 : 3], j = [0 : 3]) if (i < j) intersection() { ghost_of(names[i]); ghost_of(names[j]); }
    for (b = ["back", "wing_p", "wing_m"]) for (i = [0 : n_items(b) - 1], j = [0 : n_items(b) - 1])
        if (i < j) place_of(b) intersection() { item_ghost(b, i); item_ghost(b, j); }
}

// =====================================================================================
// Test prints
// =====================================================================================
// Coupon (2 bodies): one hinge set with its stop and a lock block, a board riser, an M2 riser, a
// stack riser, a slotted rail with its belt loop and a nut collar. Print it first: free the hinge,
// fold the flap onto the stop, drive the M3 lock screw, and try each pilot with its screw.
sets_c = [[10, 6, 9, 0]];
module coupon() {
    sy = -(r_k - t_p);
    difference() {
        union() {
            translate([-22, sy + edge_in, 0]) cube([64, 46 - sy - edge_in, t_b]);
            S_knuckles(sets_c, t_b);
            stop_rib(-22, 42, t_b, M_segs(sets_c));
            translate([28, sy, 0]) cube([10, 10, r_k + 14]);
            translate([-12, 14, 0]) riser(t_b, riser_h, riser_od);
            translate([-12, 26, 0]) riser(t_b, riser_h, riser_m2_od);
            translate([-12, 38, 0]) riser(t_b, stk_riser_h, stk_riser_od);
            translate([4, 20, t_b - t_p]) rail_add(30);
            translate([24, 36, t_b - e]) cylinder(d = collar_d, h = collar_h + e, $fn = 48);
        }
        hinge_notch(M_segs(sets_c));
        translate([33, sy - 1, r_k + 9]) rotate([-90, 0, 0]) cylinder(d = m3_pilot, h = 10, $fn = 20);
        translate([-12, 14, 0]) pilot(t_b, riser_h, m25_pilot, riser_h + t_b - pilot_floor);
        translate([-12, 26, 0]) pilot(t_b, riser_h, m2_pilot, riser_h + t_b - pilot_floor);
        translate([-12, 38, 0]) pilot(t_b, stk_riser_h, m25_pilot, stk_pilot_depth);
        translate([4, 20, t_b - t_p]) { rail_slot_cut(30); rail_loop_cut(30); }
        nut_pocket_at([24, 36], 0);
    }
    rotate([0, 0, 180]) difference() {
        union() {
            translate([-42, g1, 0]) cube([64, 32, t_p]);
            M_knuckles(sets_c, t_p, flip = true);
        }
        hinge_notch(S_segs(sets_c), flip = true);
        translate([-33, 9, -1]) cylinder(d = m3_clear, h = t_p + 2, $fn = 24);
    }
}
// Fit plate: lay each board on its outline and look through its holes before printing the carrier.
fp_t = 1.2;
fp_items = [                     // [corner, outline, holes, hole d, name]
    [[4, 4], alta_pcb, pi_holes, 2.75, "PI 5 / ALTA  58 x 49"],
    [[4, 66], pca_size, pca_holes, 2.75, "PCA9685"],
    [[72, 66], pol_size, pol_holes, 2.2, "2806"],
    [[106, 4], relay_size, relay_holes, 2.75, "RELAY"],
    [[106, 80], ina_size, ina_holes, 2.75, "INA3221"],
];
module fit_plate() difference() {
    union() {
        cube([150, 108, fp_t]);
        for (it = fp_items) translate([it[0][0], it[0][1], fp_t - e]) linear_extrude(0.6 + e) difference() {
            square(it[1]);
            translate([0.8, 0.8]) square(it[1] - [1.6, 1.6]);
        }
        for (it = fp_items) translate([it[0][0] + it[1][0] / 2, it[0][1] + it[1][1] / 2, fp_t - e])
            linear_extrude(0.6 + e) text(it[4], size = it[1][0] > 40 ? 4 : 3, font = label_font, halign = "center", valign = "center", $fn = 8);
    }
    for (it = fp_items, h = it[2]) translate([it[0][0] + h[0], it[0][1] + h[1], -1]) cylinder(d = it[3], h = fp_t + 3, $fn = 20);
}

// ---- pictures of the hardware (previews only: colours and rough shapes, not dimensional data) ----
c_pcb = [0.05, 0.42, 0.18]; c_blue = [0.1, 0.25, 0.7]; c_metal = [0.75, 0.75, 0.78]; c_gold = [0.85, 0.65, 0.2];
c_blk = [0.1, 0.1, 0.12]; c_yel = [0.95, 0.8, 0.1]; c_red = [0.75, 0.1, 0.1]; c_purple = [0.4, 0.15, 0.55];
module hw_board(sz, c, z0 = 0) color(c) translate([0, 0, z0]) cube([sz[0], sz[1], pcb_t]);
module hw_stack() translate([stk_x0, stk_y0, 0]) {
    lv = [[stk_z0, alta_pcb, c_blk, "alta"], [stk_z0 + 12.6, [65, 56], c_blue, "hat"], [stk_z0 + 29.2, [85, 56], c_pcb, "pi"],
          [stk_z0 + 46.8, [65, 56.5], c_pcb, "ai"], [stk_z0 + 59.4, [65, 30.5], c_blue, "gps"], [stk_z0 + 72, [85, 56], c_blk, "halow"]];
    for (l = lv) translate([0, l[3] == "gps" ? 25.5 : 0, 0]) hw_board(l[1], l[2], l[0]);
    for (h = pi_holes) color(c_gold) translate([h[0], h[1], stk_z0]) cylinder(d = 4.5, h = 73.6, $fn = 6);
    for (z = [stk_z0, stk_z0 + 29.2]) {           // RJ45 + two USB stacks, USB-C, 40-pin header
        color(c_metal) translate([66, 2.2, z + pcb_t]) cube([21.6, 16, 13.5]);
        for (v = [22.5, 40.5]) color(c_metal) translate([70, v, z + pcb_t]) cube([17.6, 13.2, 15.5]);
        color(c_metal) translate([6.7, -1, z + pcb_t]) cube([9, 7.5, 3.2]);
        color(c_blk) translate([7, 50, z + pcb_t]) cube([50.8, 5.1, 8.5]);
    }
    color(c_metal) translate([8, 10, stk_z0 + pcb_t]) cube([30, 30, 9]);                 // Alta heatsink
    color(c_metal) translate([1, 6.5, stk_z0 + 29.2 + pcb_t]) cube([63.5, 42.5, 13.7]);  // Active Cooler
    color(c_blk) translate([24, 20, stk_z0 + 46.8 + pcb_t]) cube([17, 17, 2]);           // Hailo
    for (z = [stk_z0 + 12.6, stk_z0 + 72]) color(c_metal) translate([10, 13, z + pcb_t + 5.2]) cube([50.95, 30, 3.75]);   // HaLow cards
}
module hw_relay() {
    hw_board(relay_size, c_blue);
    color(c_blue) translate([6, 20, pcb_t]) cube([28, 32, 20]);
    color([0.1, 0.5, 0.2]) translate([5, 1, pcb_t]) cube([30, 10, 12]);
    color(c_blk) translate([12, 62, pcb_t]) cube([16, 6, 8.5]);
}
module hw_pca() {
    hw_board(pca_size, c_blue);
    for (k = [0 : 3]) translate([9.5 + k * 12.4, 1.2, pcb_t]) {
        color(c_yel) cube([10.2, 2.54, 8.5]); color(c_red) translate([0, 2.54, 0]) cube([10.2, 2.54, 8.5]);
        color(c_blk) translate([0, 5.08, 0]) cube([10.2, 2.54, 8.5]);
    }
    color([0.1, 0.3, 0.8]) translate([26, 16, pcb_t]) cube([10.5, 8, 10]);
    color(c_blk) translate([24, 9.5, pcb_t]) cube([10, 5, 1.5]);
}
module hw_pololu() {
    hw_board(pol_size, c_pcb);
    for (y = [7, 17.5]) color(c_blk) translate([2, y, 1.02]) cube([20.6, 5, 8.5]);
}
module hw_ina() {
    hw_board(ina_size, c_blk);
    for (k = [0 : 2]) color([0.1, 0.3, 0.8]) translate([4 + k * 10.5, 13.5, pcb_t]) cube([10, 8, 9]);
    color(c_blk) translate([9, 1, pcb_t]) cube([20.3, 2.54, 8.5]);
}
module hw_brick(pd) pad_frame(pd) translate([0, -2, t_p + rail_h]) {     // ASSUMED look: an eared potted converter
    w = min(pd[4], 32); l = pd[3] - 8;
    color(c_blk) translate([4, 0, 0]) cube([l, w, 20]);
    color(c_metal) translate([-2, w / 2 - 6, 0]) cube([l + 12, 12, 2]);
    color(c_red) translate([l + 4, w / 2 - 4, 8]) rotate([0, 90, 0]) cylinder(d = 3, h = 12, $fn = 12);
    color(c_blk) translate([l + 4, w / 2 + 4, 8]) rotate([0, 90, 0]) cylinder(d = 3, h = 12, $fn = 12);
}
module hw_panel(b) {
    for (pd = pads_of(b)) hw_brick(pd);
    for (bd = boards_of(b)) translate([bd[1][0], bd[1][1], t_p + riser_h]) {
        if (bd[2] == relay_size) hw_relay();
        else if (bd[2] == pca_size) hw_pca();
        else if (bd[2] == pol_size) hw_pololu();
        else hw_ina();
        for (hh = bd[3]) color(c_metal) translate([hh[0], hh[1], pcb_t]) cylinder(d = 4.5, h = 1.7, $fn = 16);
    }
}
module hw_jacks() for (j = jacks) translate([j[0], j[1], 0]) {
    color(c_gold) translate([0, 0, shelf_z[0] - 3.4]) cylinder(d = 9.2, h = 3.4, $fn = 6);
    color(c_gold) translate([0, 0, shelf_z[1]]) { cylinder(d = 9.2, h = 2.3, $fn = 6); cylinder(d = 6.35, h = 8.4, $fn = 24); }
}
module all_hardware(aw, ab) {
    hw_stack();
    fold_back(ab) place_back() hw_panel("back");
    for (s = [-1, 1]) fold_back(ab) fold_wing(s, aw) place_wing(s) hw_panel(s > 0 ? "wing_p" : "wing_m");
    if (aw == 90 && ab == 90) hw_jacks();
}
module loaded(aw, ab) {
    color([0.82, 0.84, 0.86]) carrier(aw, ab);
    if (hardware) all_hardware(aw, ab);
    else if (ghosts) color("seagreen", 0.75) all_ghosts(aw, ab);
}
if (part == "print") translate([0, 0, -z_seat]) carrier(0, 0);
else if (part == "folded") loaded(90, 90);
else if (part == "pose") translate([0, 0, -z_seat]) loaded(a_w, a_b);
else if (part == "in_box") {
    loaded(90, 90);
    color("lightgray", 0.3) enclosure_body();
}
else if (part == "body") {
    if (body == "base") base();
    else if (body == "back") back_body();
    else if (body == "wing_p") wing_body(1);
    else if (body == "wing_m") wing_body(-1);
}
else if (part == "ghost") ghost_of(body);
else if (part == "coupon") coupon();
else if (part == "fit_plate") fit_plate();
else if (part == "probe_box_clear") intersection() { carrier(); enclosure_body(); }
else if (part == "probe_lid_clear") intersection() { union() { carrier(); all_ghosts(); } lid_space(); }
else if (part == "probe_keepouts_clear") intersection() { union() { carrier(); all_ghosts(); } keepouts(); }
else if (part == "probe_bolts_clear") intersection() { union() { carrier(); all_ghosts(); } bolt_columns(); }
else if (part == "probe_bodies_clear") bodies_overlap();
else if (part == "probe_boards_clear") intersection() { carrier(); all_ghosts(); }
else if (part == "probe_board_pairs_clear") ghost_pairs_overlap();
else if (part == "probe_stop_back") intersection() { base(); translate([0, 0.1, 0]) back_body(); }
else if (part == "probe_stop_wing_p") intersection() { back_body(); translate([-0.1, 0, 0]) wing_body(1); }
else if (part == "probe_stop_wing_m") intersection() { back_body(); translate([0.1, 0, 0]) wing_body(-1); }
else if (part == "probe_shelf_on_posts") intersection() { base(); translate([0, 0, -0.1]) wing_body(1); }
else if (part == "probe_seats_on_bosses") intersection() { translate([0, 0, -0.1]) base(); enclosure_body(); }
else if (part == "probe_seated_base") intersection() { base(); translate([0, 0, -0.1]) ghost_of("base"); }
else if (part == "probe_seated_back") intersection() { back_body(); translate([0, -0.1, 0]) ghost_of("back"); }
else if (part == "probe_seated_wing_p") intersection() { wing_body(1); translate([0.1, 0, 0]) ghost_of("wing_p"); }
else if (part == "probe_seated_wing_m") intersection() { wing_body(-1); translate([-0.1, 0, 0]) ghost_of("wing_m"); }
