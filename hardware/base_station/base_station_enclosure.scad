// Porch base-station enclosure. Since 2026-12-15: Orange Pi 4 Pro + HaLow HAT + Intel 5300 WiFi
// card underneath, and Raspberry Pi Zero 2 W + LC29H(BS) RTK HAT + HaLow HAT (see "boards").
// Until then: Orange Pi + RTK HAT + M.2 HaLow card, and the Zero + HaLow HAT. Owner request
// 2026-11-09: a full, print-in-place, weatherproof enclosure; two ports for the two HaLow
// antennas; a weatherproof port for the RTK antenna cable; "mounted on my porch".
//
// Frame (closed box): x left-right (0 = centre), y front -> back (0 = base front face, +y toward the
// wall), z up (0 = base bottom = print bed). mm. PETG, 0.4 mm nozzle, 0.2 mm layers, no supports.
//
// ONE print-in-place job: base and lid lie side by side, the lid flipped 180 deg about the hinge
// axis, joined by two cone-pin hinges on the FRONT edge. Front because a side hinge puts two 196 mm
// shells end to end (past the 400 mm bed) and a back hinge cannot open against the wall. The lid
// opens forward and hangs. Two window-strap clips on the side walls near the back hold it down on a
// 3 mm SPONGE cord in the rim groove; the 13.5 mm skirt is the rain shield.
// Revised 2026-11-23 after the first print (owner: the lid "catches" on the base edge and "wants to
// pop back open"; "make the closing clips ... more robust"; mount on a square post with "no screws,
// bolts, or tools"): the skirt cavity is now the volume the base sweeps as the lid closes (see
// "lid"), the clips are straps in pure tension (see "clips"), and the keyholes are replaced by a
// hanger that drops onto a self-latching saddle (mount_interface.scad, mount_saddle.scad).
// Ports: the RTK antenna lead's SMA-female D-flat bulkhead jack (the owner's 2026-11-02 GNSS-port
// pattern in ../mounts/antenna_mount.scad) and a hole for a stock M16 x 1.5 cable gland (power; not
// printed) in the floor, facing down. The two HaLow jacks point UP from the tops of two antenna
// towers on the end walls, so the antennas stand vertical (owner, 2026-11-09).
// Mount: a hanger plate on the back that drops onto the post mount's saddle (no tools).
// 2026-11-25: 0.8 mm cone/axial gaps, larger seal groove, and 0.7 mm latch underlap after fused hinges.
//
// 2026-12-15 (owner): the full-size box is 3 in longer (x), 4 in deeper front to back (y) and 2.5 x
// as deep inside; the Zero stands against the left wall and both boards keep cable room on every
// side; a power box for the two power bricks hangs under the flat-floor base.
//
// 2026-12-21 (owner): the round-pole base carries the pole clamp's front jaw (see "round-pole
// jaw"); every antenna post stands on the print bed; the rear posts stand at the back wall's ends
// and, on the round-pole base, in its middle, and the lid has no antenna port.
//
// 2026-12-21, later (owner): the power box is 4 in wide and holds a three-outlet cord end with
// both bricks plugged straight into it.
//
// part = "print_round" | "print_no_risers" | "print" | "closed" | "open" | "section" | "fit_plate_no_pad"
//        | "power_box_print" | "cord_keeper_print" | "mast_print" | "mast_assembly"
//        | "base" | "lid" | "ghosts" | probe_*
part = "print";
open_deg = 110;              // "open" view
mast_lid_test_angle = 0;    // probe_mast_lid_clear: sampled lid angle in degrees
post_probe_base = 0;        // probe_post*: 0 the standard base (and the coupon), 1 the flat-floor
                            // base with the hanger, 2 the round-pole base
post_shaft_gap = 0.2;       // probe_post_shafts_open: the probe stops this far under each panel
// probe_dock_vs_base: what of the dock's tube half, moved how (box frame; see the probe below)
dock_rail = true;
dock_finger = true;
dock_shift = [0, 0, 0];
dock_deg = 0;               // latch finger turned down about its root
dock_sweep = 0;             // pieces dragged this far forward: an insertion or release path
dock_flat_floor = false;    // probe the lower dock on the no-risers base
dock_lip_side = 1;          // -1 for the left lip, +1 for the right
mast_bolt_test_joint = -1;  // -1 checks all three structural tube joints
mast_bolt_test_shift = 0;   // axial offset of the clearance gauge (negative control)
mast_joint_test_gap = 0.05; // slight seam gap for the fit check; larger for unbolted pull-off
coupon = false;              // true: the 77 x 79 test box (hinge, clips, seal, lid relief, hanger)
relief = true;               // false: the as-printed constant skirt gap (probe self-test only)
clip_flex = 0;               // probe only: straps moved this far outward, as when they ride the pegs
include <mount_interface.scad>
use <round_post_mount.scad>   // the round-pole front jaw (round_jaw below)

$fn = 64;

// ---- print process ---------------------------------------------------------------------------
gap = 0.8;                   // knuckle-to-front-wall clearance; sets the hinge axis (was the PIP gap)
flank = 50;                  // overhang faces near the other body: 50 deg from horizontal (> 45)
print_volume = [400, 400, 490];   // ../mounts/hardware_77603_catalog.py USABLE_VOLUME_MM

// ---- box -------------------------------------------------------------------------------------
Li = coupon ? 70 : 190 + 3 * 25.4;   // interior, x (owner 2026-12-15: 3 in longer)
Di = coupon ? 72 : 110 + 4 * 25.4;   // interior, y (4 in more; coupon: one antenna post beside a latch)
// Strengthened 2026-11-13 (owner: "strengthen the base station enclosure, especially the hinges"):
// walls 3 -> 3.5, floor 3 -> 3.5, lid plate 3 -> 4, skirt 3 -> 3.5, lid ribs 5 x 2 -> 6 x 2.5, latch
// tab 1.8 -> 2.2, and the hinge below. The base is 3 mm taller (rim 43 -> 46) so the skirt still
// covers the seam by ~10 mm where it is notched round the larger hinge knuckles.
t_w = 3.5;                   // walls
t_f = 3.5;                   // floor
r_o = 6;                     // base outer corner radius
// 2026-12-15 (owner): 2.5 x as deep inside. The rim, hinge, clips, posts and lid keep their
// 2026-11 shapes relative to the rim; only the walls and the posts' shafts grow.
Hb0 = 46;                    // rim height the lid interface was designed at
deep = coupon ? 1 : 2.5;     // interior depth, as a multiple of that box's 42.5 mm
Hb = t_f + deep * (Hb0 - t_f);   // base rim top (closed frame)
rim_dz = Hb - Hb0;           // every lid-interface height sits this much higher than designed
rim_w = 7.2;                 // 3.5 mm wall + 3.7 mm inward flange; keeps 1.2 mm groove lips
groove_w = 4.8;              // cord groove, centred in the rim (1.2 mm lips)
groove_d = 2.0;
cord_d = 4.0;                 // 4 mm sponge silicone/EPDM cord; solid cord needs ~10x the latch force
proud = cord_d - groove_d;   // cord above the rim before the lid lands
flange_t = groove_d + 1.6;   // rim flange under the groove floor

// ---- lid -------------------------------------------------------------------------------------
t_l = 4;                     // lid plate
// Skirt clearance = hinge radial play + 0.3 mm print tolerance. The BACK gets more: see "lid relief".
c_s = 1.7;                   // 1.396 mm hinge play + 0.3 mm print margin
t_s = 2.8;                   // keeps so = c_s + t_s at 4.5 mm; front/side envelope unchanged
t_s_min = 2.5;               // back skirt wall at its thinnest (its bottom edge)
ch_s = 0.8;                  // 45 deg lead-in chamfer on the skirt's inner bottom edge
so = c_s + t_s;              // skirt outer offset from the base outer face (front and sides)
rib_h = 6;                   // lid stiffening ribs (hang into the base)
rib_t = 2.5;
rib_y0 = 16;                 // front rib edge: clears the rim's swing arc (asserted below)

// ---- hinge: three base | lid | base knuckle sets on the front edge, one assembled pin ----------
// Strengthened 2026-11-13: knuckle radius 5 -> 7, knuckles 12/14 -> 16/18 mm, three sets, and each
// lid knuckle tied straight to the lid plate by a solid leaf instead of hanging off the skirt.
// 2026-11-27 (owner): the lid carried an antenna hood (gone since 2026-12-21), so it prints top-up
// on supports, apart from the base. The cone pins are gone: one printed pin runs through all
// nine knuckles (the sets are 10.4 mm apart, too close to insert a pin per set).
r_k = 7.2;                   // knuckle radius
y_a = -(r_k + gap);          // axis in front of the base front face
z_a = (Hb0 + t_l) / 2 + rim_dz;   // axis height (kept from the print-in-place layout, below the rim)
z_sb = z_a + r_k + 0.5;      // skirt bottom: just above the knuckles
drop = Hb - z_sb;            // skirt depth below the seam
kb_len = 16;                 // base knuckle length
kl_len = 18;                 // lid knuckle length
g_ax = 0.8;                  // axial gap between knuckle faces
td = r_k / sin(90 - flank);  // teardrop tip distance (flank 50 deg)
R_n = td + 0.6;              // lid notch radius over the base knuckles
// Each lid knuckle is the hull of the knuckle and a leaf of the lid plate reaching forward to
// lk_leaf_y0. Opened past level, the leaves' top corners land on the base front wall: that is the
// open stop (~190 deg), so the open lid rests on three solid leaves rather than on the pin.
// On the 2026-12-15 box the lid's hood landed on the base front wall first, at about 183 deg; with
// no hood (2026-12-21) the open lid rests on the leaves again (probe_swing.py: 188 deg).
lk_leaf_y0 = 2 * y_a + 4;
notch_cover = Hb - (z_a + sqrt(pow(R_n, 2) - pow(-so - y_a, 2)));   // skirt left over the seam where notched
// Radial play the lid's clearances (skirt, ribs, clips, rear posts) are sized for: the 2026-11-25
// cone hinge's. The pin hinge's play (hp_bore - hp_d) must stay inside it (asserted).
hinge_play = 0.8 / cos(55);

// ---- clips: a window strap on the lid over a peg on the base ----------------------------------
// The first print's clips were 26 mm tabs with a 0.8 mm lip on their INNER face: the gasket load
// acted 2.3 mm off the tab's centre line, bent the tab outward and peeled the lip off its catch.
// A strap on each side of the lid snaps over a base peg. The bearing crossbar below the window
// takes the lift load; the beveled toe lets the strap ride the peg on closing.
// The lid prints top-up on supports. The base peg grows from a 50 deg corbel and ends in a
// 2 mm flat keel. Its flanks run ALONG the wall so they cannot cam the strap outward under load.
// 2026-11-27 (owner, option A): about 1.5x hold. 2.8 mm straps from raised roots (a longer spring
// keeps the release strain down), a taller peg, and the side antenna posts 0.65 mm further out.
st_w = 25;                   // keeps the front edge 1.8 mm radially clear of the post gussets
st_t = 2.8;                  // thickness normal to the side wall
st_gap = 0.7;                // lower strap offset; preserves the existing base catch interface
cl_win = 10.8;               // 1.9 mm fore-aft each side of the peg; a shorter crossbar span
trough_w = 5.8;              // 1.9 mm fore-aft clearance each side of the 2 mm keel
peg_w = 7;                   // peg width, y: narrower shortens the crossbar span; the land restores its root
keel_w = 2.0;                // peg's flat keel: wider than the fragile 1.2 mm printed strip
peg_zb = 12.5 + rim_dz;      // keel height
peg_land = 8.3;              // vertical land at the peg tip: the tallest root the window allows
peg_ramp = 60;               // peg top: lead-in ramp, degrees from horizontal
latch_play = 0.7;            // 0.7 mm window underlap: more positive clip engagement
st_z0 = 1.0 + rim_dz;        // toe height (1 mm above the 2026-11 box's bed)
st_tab_bevel = 2.2;          // rises to z = 3.2; leaves an 8.6 mm full-thickness crossbar
st_tab_flat = 0.6;           // printable toe land
st_rib_t = 3.35;             // inward rib thickness on each outer rail
st_rib_y0 = 9.2;             // nearest rib edge to the window centre, |y|
// The strap occupies the old outer edge of the lid. Its running clearance is a recess behind
// it, outside the seal. Keep the long spring and reinforce its upper span and return.
st_flush_xi = so - 0.1;      // solid strap overlaps the old side edge, x = so
st_relief = 0.65;            // clearance behind and at the ends of the strap
st_recess_x = st_flush_xi - st_relief;
st_root_z = Hb + 32;
st_cap_t = 6.4;              // raised return bridge thickness
st_anchor_in = so - 23;      // broader foot on top of the lid
st_anchor_out = st_recess_x;
st_fit = 0.3;                // print allowance for lateral engagement and release
pad_z0 = 5 + rim_dz;         // the pad's corbel starts here: finger room behind the tab below it
st_xi = so + st_gap;         // strap inner face, outboard of the base outer face
st_blend_z = z_sb - (st_xi - st_flush_xi); // 45 deg transition from the unchanged catch section
st_xo = st_xi + st_t;        // strap outer face
pad_x = st_xi - 0.5;         // pad face, 0.5 mm inside the strap
peg_x = st_xo + 0.2;         // the peg pokes through the strap
peg_cant = peg_x - pad_x;    // peg length beyond the pad
st_edge = peg_zb - latch_play;        // window bearing edge (lid seated on the rim)
bar_h = st_edge - st_z0 - st_tab_bevel;  // credit only the full-thickness section below the window
flank_rise = (cl_win - trough_w) / 2 * tan(flank);
hop_rise = (peg_w - keel_w) / 2 * tan(flank);
peg_zt = peg_zb + peg_land + peg_cant * tan(peg_ramp);
win_zt = peg_zt + 1.2;       // window top
pad_w = peg_w + 2;           // 1 mm of pad each side of the peg; the rail ribs pass beside it
pad_z1 = win_zt + 2;
st_rib_z0 = st_edge - st_rib_t - 2;      // lower chamfer ends 2 mm below the bearing edge
st_rib_z1 = win_zt + st_rib_t / 2;       // taper only above the window so neither rail necks down
// Cantilever loaded at the window bearing edge, the last part to clear the peg. Bound the
// deflection force using the stiffness of a solid strap with both ribs through their tapered end.
st_L = st_root_z - st_edge;
st_defl = peg_x - st_xi;      // nominal release travel at the bearing edge
st_release = st_defl + g_ax + st_fit;
st_Lw = win_zt - st_edge;    // the part of the strap that is two rails only
rail_w = (st_w - cl_win) / 2;
st_rib_w = st_w / 2 - st_rib_y0;
st_ra = rail_w * st_t;       // one rail's strap area ...
st_rb = st_rib_w * st_rib_t; // ... and its rib's
st_rxc = (st_ra * st_t / 2 - st_rb * st_rib_t / 2) / (st_ra + st_rb);   // rail centroid from the inner face
st_I1 = st_w * pow(st_t, 3) / 12;
st_I2 = 2 * (rail_w * pow(st_t, 3) / 12 + st_ra * pow(st_t / 2 - st_rxc, 2)
    + st_rib_w * pow(st_rib_t, 3) / 12 + st_rb * pow(st_rib_t / 2 + st_rxc, 2));
st_Lb = st_rib_z1 - st_edge;
st_Imax = st_I2 + cl_win * (pow(st_t, 3) / 12 + st_t * pow(st_t / 2 - st_rxc, 2));
st_high_t = st_xo - st_flush_xi;
st_Ihi = st_w * pow(st_high_t, 3) / 12;
st_Lh = st_blend_z - st_edge; // count the blend as full thickness to bound release force
st_k = 3 * mi_E / ((pow(st_L, 3) - pow(st_Lh, 3)) / st_Ihi
                  + (pow(st_Lh, 3) - pow(st_Lb, 3)) / st_I1 + pow(st_Lb, 3) / st_Imax);
st_strain = st_k * st_release / mi_E * max(st_L * st_high_t / (2 * st_Ihi),
    (z_sb - st_edge) * st_t / (2 * st_I1), st_Lw * max(st_t - st_rxc, st_rib_t + st_rxc) / st_I2);
// Lid and base limits stay separate: an unchanged peg can govern after the lid is strengthened.
ret_strap = st_w * st_t * mi_s_il;
ret_rails = 2 * (st_ra + st_rb) * mi_s_il;
ret_bar = mi_s_in * st_t * pow(bar_h, 2) / 6 * 8 / cl_win;  // fixed-ended beam, centre load
st_foot_w = st_anchor_out - st_anchor_in;
st_foot_arm = st_xo - (st_anchor_in + st_anchor_out) / 2;
ret_root = min(mi_s_in * st_w * pow(st_cap_t, 2) / (6 * (st_xo - st_anchor_out)),
               mi_t_il * st_w * st_cap_t,
               mi_s_il * st_w * st_foot_w / (1 + 6 * st_foot_arm / st_foot_w));
ret_lid = min(ret_strap, ret_rails, ret_bar, ret_root);
ret_peg = mi_t_il * ((keel_w + peg_w) / 2 * hop_rise + peg_w * (peg_zt - peg_zb - hop_rise));
retention = min(ret_lid, ret_peg);
// Peel: the keel bears on the full strap thickness; worst case its pressure is triangular, i.e. the
// load sits st_t / 6 outboard of the strap's centre line, and further outboard of the ribbed
// rails' centroid. Outward movement of the window edge under 40 N:
st_ecc = st_t / 6;
st_ecc_r = st_t / 2 + st_ecc - st_rxc;
st_ecc_hi = st_ecc + (st_high_t - st_t) / 2;
st_peel = 40 / mi_E * (st_ecc_hi * (pow(st_L, 2) - pow(z_sb - st_edge, 2)) / (2 * st_Ihi)
    + st_ecc * (pow(z_sb - st_edge, 2) - pow(st_Lw, 2)) / (2 * st_I1)
    + st_ecc_r * pow(st_Lw, 2) / (2 * st_I2));

// ---- SMA-F D-flat bulkhead (../mounts/antenna_mount.scad gn_* data) ---------------------------
sma_hole_d = 6.5;
sma_flat = 6.0;              // flat to the opposite arc
sma_panel_max = 3.175;
sma_hex_d = 9.3;             // body hex 8 AF corners 9.24
sma_hex_t = 3.4;
sma_shrink_d = 4.3;
sma_shrink_len = 22;
sma_thread = 11.4;           // body hex face -> jack face
sma_land = 2.5;              // panel under the jack: a 0.5 mm O-ring seat counterbored inside
sma_seat_d = 12;
sma_stack = 0.7 + 0.5 + 1.8; // squeezed 1 mm O-ring + lock washer + panel nut
sma_plug_need = 5.54;        // thread the antenna plug's coupling nut needs past the jack face
// The power entry is now a pass-through from the power box (see "power box"): an M25 knockout,
// which a moulded USB-C or micro-USB plug passes. Seal it round the two leads (duct-seal putty), or
// fit an M25 gland with a split insert on the standard base's 3.5 mm floor.
gland_hole_d = 25.2;
gland_keep_d = 36;           // M25 locknut corners (32 AF), or the putty round the two leads

// ---- boards: interior (x, y) from the interior front-left corner, z above the floor top -------
// Owner 2026-12-15: the Zero against the left wall (seen from the front), the Orange Pi moved so
// the cables plugged into it have room, and both boards clear on every side a cable needs.
// The stacks (owner 2026-12-15): the Zero carries the RTK HAT with a HaLow HAT on top; the Orange
// Pi a HaLow HAT on its header and an Intel 5300 (three antennas) underneath. The Orange Pi's own
// WiFi keeps its small antenna, loose inside the box.
// Orange Pi 4 Pro, 89 x 56. Board frame = the maker's top view (user manual 1.6): x along the long
// edge from the end with the buttons and the underside SD slot (the RJ45/USB block is at x = 89),
// y from the edge with the USB-C power port and HDMI (the 40-pin header runs along y = 56).
// ASSUMED until measured (README "Measure before printing"): the Raspberry Pi HAT hole pattern
// 58 x 49, 3.5 mm in from the button end; USB-C at x = 15 and HDMI at x = 32 (the manual's photo).
// Turned 90 deg in the box: the RJ45/USB block faces the back wall, USB-C and HDMI face the right
// wall, the header and its HaLow HAT face the Zero, the SD slot and buttons face the front.
opi_xy = [150, 42];          // the turned board's front-left corner
opi_size = [89, 56, 1.6];
opi_h = 17;                  // the boards' 2026-11 height: the Intel 5300 and its plugs clear the floor
opi_holes = [[3.5, 3.5], [61.5, 3.5], [3.5, 52.5], [61.5, 52.5]];
function opi_pt(p) = [opi_xy[0] + opi_size[1] - p[1], opi_xy[1] + p[0]];   // board -> interior
opi_usbc_x = 15;             // USB-C power port centre along the board edge (ASSUMED, photo)
opi_hdmi_x = 32;
// Room kept free for plugs, their cables and fingers, measured out from each port face:
usb_reach = 70;              // RJ45 and USB-A: plug, boot and the cable's bend
usbc_reach = 57;             // USB-C power: a 23 mm overmold, then the bend
hdmi_reach = 50;
sd_reach = 15;               // SD cards and the Orange Pi's buttons: fingers
zero_reach = 60;             // the Zero's micro-USB and mini-HDMI edge, behind the board
// Pi Zero 2 W 65 x 30 (holes 58 x 23) under the LC29H(BS) RTK pHAT 65 x 30.5 and, on top, a
// full-size HaLow HAT 65 x 56.5 (58 x 49): the HaLow HAT's two back holes overhang the Zero and
// stand on tall floor posts. Header to the front, the power, USB and mini-HDMI ports along the
// back edge under the HATs, the camera end 7 mm off the left wall.
zero_xy = [7, 110];
zero_h = 4;
zero_pcb = 1.0;
stack = 11;                  // board-to-board on the 40-pin header (M2.5 x 11 standoffs)
rtk_pcb = 1.6;
zero_holes = [[3.5, 3.5], [61.5, 3.5], [3.5, 26.5], [61.5, 26.5]];
hat_post_h = zero_h + zero_pcb + stack + rtk_pcb + stack;   // the HaLow HAT, over the RTK HAT
hat_holes = [[3.5, 52.5], [61.5, 52.5]];
opi_posts = coupon ? [] : [for (h = opi_holes) concat(opi_pt(h), opi_h)];
zero_posts = coupon ? [] : [for (h = zero_holes) [zero_xy[0] + h[0], zero_xy[1] + h[1], zero_h]];
hat_posts = coupon ? [] : [for (h = hat_holes) [zero_xy[0] + h[0], zero_xy[1] + h[1], hat_post_h]];
standoffs = concat(opi_posts, zero_posts, hat_posts);
so_d = 6;
pilot_d = 2.2;               // M2.5 self-tapping, or a brass M2.5 standoff's male thread
function pilot_depth(h) = min(h + t_f - 1.5, 9);
// Over the mast dock channel a pilot stops 2.2 mm above the channel roof.
function over_dock(p) = !coupon && ib(p)[0] > mast_dock_pad_x0_mm && ib(p)[0] < mast_dock_pad_x1_mm
    && ib(p)[1] < mast_dock_pad_y1_mm;
function pilot_depth_at(p) = over_dock(p) ? min(pilot_depth(p[2]), t_f + p[2] - mast_dock_pilot_floor_mm)
                                          : pilot_depth(p[2]);

// Floor ports (interior x, y): the RTK antenna jack and the power pass-through. The HaLow and WiFi
// jacks are in the antenna posts (below), pointing up.
port_rtk = [Li / 2 - 45, 100];   // the Zero's RTK HAT -> its kit's SMA-F pigtail; box (-45, 103.5):
                                 // the mast root stays under it, the power box clears its tool well
port_power = [134, 75];      // between the boards, over the power box (box frame (0.9, 78.5))
sma_ports = coupon ? [] : [port_rtk];
// U.FL sockets the pigtails start from (interior x, y, z above the floor top), all ASSUMED: the
// HaLow cards' 45 mm from their HAT's header edge, 8 mm over the HAT's underside.
ufl_intel = concat(opi_pt([25, 30]), opi_h - 6);   // the Intel 5300's three, under the Orange Pi
ufl_opi_halow = concat(opi_pt([55, 56 - 45]), opi_h + opi_size[2] + stack + 8);
ufl_lc29h = [zero_xy[0] + 55, zero_xy[1] + 20, zero_h + zero_pcb + stack + rtk_pcb + 1];
ufl_zero_halow = [zero_xy[0] + 55, zero_xy[1] + 45, hat_post_h + 8];

// ---- derived ----------------------------------------------------------------------------------
Lo = Li + 2 * t_w;
Do = Di + 2 * t_w;
function enclosure_depth_mm() = Do; // outside wall to outside wall, excluding projections
hinge_x = coupon ? [0] : [-62, 0, 62];
set_half = kb_len + g_ax + kl_len / 2;   // half a knuckle set, along x
// ---- lid relief: the back skirt must clear the base's top back edge over the whole closing arc -
// The lid turns about the FRONT edge, so the base's top back edge (radius R_bk from the hinge axis)
// passes THROUGH the place where a constant-gap skirt's bottom edge sits (the first print: 0.55 mm
// of interference on the box, 0.74 on the shallower coupon). The skirt cavity is therefore cut as
// the volume the base outline (+ c_s) sweeps in the lid's frame while the lid opens sw_deg, which
// is where the edge drops below the skirt. At lid-frame height dz above the axis the cavity's back
// face is then at sqrt(R_bk^2 - dz^2) from the axis: a function of Do, not a constant.
R_bk = norm([Do + c_s - y_a, Hb - z_a]);
relief_top = sqrt(pow(R_bk, 2) - pow(Hb - z_a, 2)) + y_a - Do;     // gap to the back wall, skirt top
relief_bot = sqrt(pow(R_bk, 2) - pow(z_sb - z_a, 2)) + y_a - Do;   // ... at the skirt's bottom edge
so_b = relief ? relief_bot + t_s_min : so;   // back skirt outer offset: wall t_s_min at the bottom
sw_deg = atan2(Hb - z_a, Do + c_s - y_a) - asin((z_sb - z_a - 2) / R_bk);
sw_n = 8;                    // hull-chain steps (chord error under 0.01 mm)
cord_len = 2 * (Lo - rim_w + Do - rim_w) - (8 - 2 * PI) * (r_o - rim_w / 2);
function ib(p) = [-Li / 2 + p[0], t_w + p[1]];     // interior -> base frame
include <base_station_mast.scad>

// Move the whole mating profile down far enough for the original 4 mm roof to fit
// below the interior floor plane. The rail and the latch on the mast do not change.
function mast_box_dock_z(flat_floor) = flat_floor && !coupon ? t_f - mast_dock_pad_top_mm : 0;

// ---- HaLow antenna posts ----------------------------------------------------------------------
// Owner 2026-11-09: HaLow antennas "on the side with weather protection", in "an aperture to allow
// the antenna base to fit within them snugly". Owner 2026-11-13: "completely rainproof and no water
// that goes down into them will end up inside the enclosure".
// Two end-wall posts plus three rear-wall posts on the full-size enclosure, each standing on the
// base's print bed.
// Each sits outside the lid skirt. The antenna base sits in a snug bore in the
// post top; its SMA jack points up through a 2.5 mm panel at the bore floor, held by its nut (and an
// O-ring) there; a weep hole drains the bore floor out through the outer wall.
// The post below the panel is NOT part of the box: it is a shaft open at the bottom, so water that
// gets past the jack falls straight out. The pigtail reaches the box through a slot that climbs
// 45 deg from the shaft to the box, starting above the end of the jack's heat-shrink, so the cable
// hangs in a drip loop below the slot and the slot itself rises 13 mm: water cannot run up it.
// The slot is in the dry zone; seal the cable in it with RTV for insects and damp air only.
// With the box mounted floor-down (as designed), no water path into the box exists.
tw_gap = 1.9;                // retains at least 0.7 mm clip clearance at full axial play
tw_wall = 3;
tw_cav = 14;                 // shaft: jack hex 9.3 and heat-shrink; the jack goes in from below
tw_ch = 1.5;                 // 45 deg chamfer round the top
// The owner selected the second hole from the diagonal notch on the 13.6–15.0 mm gauge.
ant_base_d = 13.4;           // modeled antenna envelope: selected 13.8 mm bore less ant_fit
ant_fit = 0.4;               // diametral: snug, and the antenna still turns to screw on
ant_bore_d = ant_base_d + ant_fit;
ant_bore_depth = 15;         // bore floor to post top: the jack thread + ~7 mm of antenna base
tw_drain_d = 2.5;            // weep hole from the bore floor out through the outer wall
tw_y = coupon ? 27 : 66.1;  // 1.9 mm forward for a 0.35 mm clip/antenna margin at full hinge play
tw_sides = coupon ? [-1] : [-1, 1];
tw_gus = 6;                  // root gussets on the post's front and back faces, over the bridge
tw_x0 = Lo / 2 + so + tw_gap;             // post inner face, |x|
tw_out = tw_x0 + 2 * tw_wall + tw_cav;    // post outer face, |x|
tw_jx = tw_x0 + tw_wall + tw_cav / 2;     // jack centre, |x|
tw_w = tw_cav / 2 + tw_wall;              // post half-width, y
tw_neck_z = z_sb - 2.5;                   // bridge block top, under the lid skirt
// Every post and its bridge start on the print bed (owner 2026-12-21: on the flat-floor bases they
// started at z = 0, 11.5 mm above it, and left flat overhangs).
posts_to_bed = true;         // false: as before (negative control for probe_posts_on_bed)
function post_z0(flat_floor) = posts_to_bed ? mast_box_dock_z(flat_floor) : 0;
// Cable slot (stadium section cab_h x cab_w, axis climbing cab_slope toward the box). The chain
// below sets the post height: slot exit 2 mm under the bridge top -> slot mouth -> heat-shrink end
// under the mouth -> jack panel -> bore -> post top.
cab_h = 4.5;                 // across the slot, in the slope plane: the U.FL plug passes (MEASURE)
cab_w = 6.5;                 // along y
cab_slope = 44;              // keeps the heat-shrink end above 7 mm with the posts 0.65 mm further out
cab_x_shaft = tw_x0 + tw_wall + 0.5;      // slot end in the shaft, |x|
cab_x_box = Lo / 2 - t_w - 0.5;           // slot end in the box, |x|
cab_run = cab_x_shaft - cab_x_box;
cab_rise = cab_run * tan(cab_slope);
cab_vhalf = (cab_h / 2) / cos(cab_slope); // slot half-height measured vertically
cab_z_box = tw_neck_z - 2 - cab_vhalf;    // slot centre at the box end
cab_z_shaft = cab_z_box - cab_rise;       // slot centre at the shaft end (the mouth)
tw_hs_bot = cab_z_shaft - cab_vhalf - 1.5;   // jack heat-shrink end: under the mouth = drip loop
tw_panel_z = tw_hs_bot + sma_shrink_len + sma_hex_t + 0.5 + sma_land;   // panel top = bore floor
tw_top = tw_panel_z + ant_bore_depth;     // post top
// Rear posts. Owner 2026-12-21: "move those antenna mounts further towards the edges and put one
// in the middle as well so that antenna mount on the cover is no longer necessary". One at each
// end of the back wall's straight run; the round-pole base's third stands in the middle, in its
// jaw. On the hanger's bases the square post's saddle keeps the middle free (its installation
// path; on 2026-11-27 that sent the third post to the lid), so their third stands just right of it.
rear_post_inner_x = sd_w / 2 + 1 + tw_gus; // the post's root gussets clear the saddle by >= 1 mm
rear_post_outer_x = Lo / 2 - r_o;
rear_post_end_x = rear_post_outer_x - tw_w;
rear_posts_round = coupon ? [] : [-rear_post_end_x, 0, rear_post_end_x];
rear_posts_hanger = coupon ? [] : [-rear_post_end_x, rear_post_inner_x + tw_w, rear_post_end_x];
function rear_posts(on_pole) = on_pole ? rear_posts_round : rear_posts_hanger;
// The bridge wings stay off the corner radius and, on the hanger's bases, out of the saddle's span.
function rear_post_trim(x, on_pole) = on_pole ? [-rear_post_outer_x, rear_post_outer_x]
    : x < 0 ? [-rear_post_outer_x, -rear_post_inner_x] : [rear_post_inner_x, rear_post_outer_x];
rear_post_offset = max(0, so_b + hinge_play + 0.5 - (tw_x0 - Lo / 2));
rear_post_cable_slope = atan2(cab_rise, cab_run + rear_post_offset);
rear_jack_y = Do + tw_jx - Lo / 2 + rear_post_offset;   // the rear posts' jack centre, box frame
for (x = rear_posts_hanger)
    assert(abs(x) - tw_w >= rear_post_inner_x && abs(x) + tw_w <= rear_post_outer_x,
           "rear antenna post outside clear rear-wall span");
for (x = rear_posts_round)
    assert(abs(x) + tw_w <= rear_post_outer_x, "rear antenna post on the corner radius");
for (l = [rear_posts_round, rear_posts_hanger]) for (i = [1:1:len(l) - 1])
    assert(l[i] - l[i - 1] > 2 * tw_w, "rear antenna post shafts overlap");
jack_above = sma_thread - 0.5 - sma_land; // jack thread above the panel (O-ring, nut, antenna nut)
// Clips sit midway between the antenna post's bridge block and the back corner radius.
clip_y = (tw_y + tw_w + tw_gus + Do - r_o) / 2;

// Pigtail routes (the list `links` follows): [U.FL, slot end inside the box, cable length, kind];
// interior x, y and z above the floor top. Every route adds the jack's rigid hex and heat-shrink;
// a post route adds the slot and the drip loop.
function route(a, b, kind) = abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2])
    + sma_hex_t + sma_shrink_len
    + (kind == "post" ? cab_run / cos(cab_slope) + (cab_z_shaft - tw_hs_bot) + 10
       : kind == "rear" ? (cab_run + rear_post_offset) / cos(rear_post_cable_slope)
                          + (cab_z_shaft - tw_hs_bot) + 10 : 0);

// Antennas (owner 2026-12-15): the two HaLow antennas on the end-wall posts, the Intel 5300's three
// on the rear posts (until 2026-12-21 one of them on a lid port). Their 4 in (HaLow) and 8 in
// (WiFi) cables do not reach the slots, 50 mm above the radios in the deeper box; the owner buys
// 300 and 500 mm pigtails. Every rear post of both layouts is routed.
pig_halow_len = 300;
pig_wifi_len = 500;
rear_post_xs = concat(rear_posts_round,
    [for (x = rear_posts_hanger) if (min([for (r = rear_posts_round) abs(r - x)]) > 0.01) x]);
links = coupon ? [] : [
    [ufl_opi_halow, [Li / 2 + cab_x_box, tw_y - t_w, cab_z_box - t_f], pig_halow_len, "post"],
    [ufl_zero_halow, [Li / 2 - cab_x_box, tw_y - t_w, cab_z_box - t_f], pig_halow_len, "post"],
    for (x = rear_post_xs) [ufl_intel, [Li / 2 + x, Di - 0.5, cab_z_box - t_f], pig_wifi_len, "rear"],
    [ufl_lc29h, [port_rtk[0], port_rtk[1], sma_hex_t + sma_shrink_len], 170, "floor"]];

// ---- hinge pin --------------------------------------------------------------------------------
// One printed pin through every knuckle, head at the -x end, split barbed tip past the +x end.
// It prints lying on a 0.5 mm D-flat; the slot splits it into two side-by-side prongs.
hp_d = 5;                    // pin
hp_bore = 5.6;               // knuckle bores: 0.3 mm radial each, teardrop roof up
hp_flat = 0.5;
hp_head_d = 10;
hp_head_t = 2.5;
hp_ax = 0.3;                 // axial clearance at the head and at the barb
hp_slot = 1.8;
hp_slot_len = 14;
hp_barb = 1.0;               // radial, over the pin
hp_barb_len = 3;             // lead-in ramp to the tip
hp_x0 = base_segs(hinge_x[0])[0][0];                  // first knuckle's outer face
hp_x1 = base_segs(hinge_x[len(hinge_x) - 1])[1][1];   // last knuckle's outer face
hp_len = hp_x1 - hp_x0 + 2 * hp_ax + hp_head_t + hp_barb_len;
hp_prong_t = (hp_d - hp_slot) / 2;
hp_defl = (hp_d + 2 * hp_barb - hp_bore) / 2;         // each prong, through a bore
hp_strain = 1.5 * hp_prong_t * hp_defl / pow(hp_slot_len, 2);
lid_low = min(st_z0, z_a - r_k);   // lowest lid point: the top-up print pose stands on it

// ---- checks -----------------------------------------------------------------------------------
assert(sma_land <= sma_panel_max && sma_land < t_f, "SMA jack panel too thick");
assert(sma_thread - sma_land - sma_stack >= sma_plug_need, "antenna plug nut short of thread");
assert(hp_bore - hp_d <= hinge_play, "pin hinge play exceeds the clearance allowance");
assert(z_sb < Hb - 6 && drop >= 12, "skirt too shallow for a rain shield");
assert(proud > hinge_play + 0.3,
       "cord must stand proud by more than the hinge play + 0.3 at the hinge edge");
assert(proud - latch_play >= 0.6, "too little cord squeeze left at the latches");
assert(r_k - hp_bore / 2 * sqrt(2) >= 2.5, "knuckle wall over the pin bore's teardrop under 2.5 mm");
assert(hp_strain <= 0.012 && hp_defl <= hp_slot / 2 - 0.1, "pin prongs overstrained or close up");
assert(hp_slot_len - hp_ax - hp_barb_len < kb_len - 1, "pin slot runs out of the last knuckle");
for (x = hinge_x) assert(abs(x) + set_half <= Lo / 2 - r_o, "hinge set runs onto the corner radius");
assert(notch_cover >= 9.5, "skirt covers the seam by under 9.5 mm where notched round the knuckles");
// Sponge cord gives up volume as it squeezes, so the solid O-ring fill rule (<= ~85 %) is not the
// limit here; its sideways bulge is (Poisson 0.3, conservative for closed-cell foam).
squeeze = proud / cord_d;    // worst case: lid pressed shut on the rim
assert(cord_d * (1 + 0.3 * squeeze) < groove_w, "squeezed cord bulges wider than the groove");
// lid relief and clearances
assert(c_s >= hinge_play + 0.3, "skirt clearance must exceed the hinge's radial play + 0.3");
assert(!relief || (so_b - relief_bot >= t_s_min - 1e-6 && so_b - relief_top >= t_s),
       "back skirt wall too thin");
assert(tw_gap >= g_ax + 0.4, "antenna post gap under the hinge's axial play + 0.4");
// clips (each number is echoed below)
assert(st_strain <= 0.006, "clip root over 0.6 % strain at design release travel");
assert(st_blend_z > st_rib_z1 && st_recess_x - c_s - ch_s >= 1.2,
       "clip relief weakens the rain skirt or intersects its keeper ribs");
assert(ret_lid >= 700 && retention >= 700, "clip below the 700 N model target (about 1.5x the 484 N clip)");
assert(st_peel < 0.25 * st_defl, "clip edge moves over 25 % of its engagement under 40 N");
assert(peg_x >= st_xo && st_xi - pad_x >= 0.4, "peg must reach through the clip, clear of the pad");
assert(st_defl - g_ax - st_fit - st_peel >= 0.5, "clip loses bearing overlap under play and gasket load");
assert(st_xi - st_rib_t >= g_ax + 1 && pad_w >= peg_w + 2 && st_rib_z1 < z_sb
       && st_rib_y0 > cl_win / 2 && st_rib_w > 0,
       "clip rail ribs: too near the base wall, pad, window or skirt");
assert(st_tab_flat >= 0.4 && st_tab_bevel >= st_t - st_tab_flat && bar_h > 0,
       "clip toe overhang or missing bearing crossbar");
// Rotation preserves hinge radius. The peg lies inside the pad's y/z bounds; each rib must
// stay outside that entire radial band, even with the hinge displaced. Inboard of the rib (less the
// axial play) the pad's 50 deg corbel is higher than pad_z0.
st_rib_dz = max(abs(st_rib_z0 - z_a), abs(st_rib_z1 - z_a));
pad_dz = max(abs(pad_z0 + max(0, st_xi - st_rib_t - g_ax) * tan(flank) - z_a), abs(pad_z1 - z_a));
assert(clip_y - pad_w / 2 - y_a - norm([clip_y - st_rib_y0 - y_a, st_rib_dz]) >= hinge_play + 0.3
       && clip_y + st_rib_y0 - y_a - norm([clip_y + pad_w / 2 - y_a, pad_dz]) >= hinge_play + 0.3,
       "clip ribs sweep into the pad or peg");
// fore-aft fit: with the lid seated the keel sits on the trough flat with this much room each way;
// it must cover the hinge play, print tolerance and the arc's fore-aft travel over latch_play
// (higher up the strap rides OUTSIDE the peg: probe_swing with clip_flex shows that)
assert((trough_w - keel_w) / 2 >= hinge_play + 0.3 + latch_play * (z_a - peg_zb) / (clip_y - y_a)
       && (cl_win - peg_w) / 2 >= (trough_w - keel_w) / 2, "peg binds fore-aft in the strap window");
assert(win_zt <= z_sb - 4 && st_z0 >= 0.8, "strap window / tab outside the room it has");
assert(pad_z1 <= tw_neck_z, "clip pad must stay under the lid skirt");
// clear of the antenna posts (their bridge blocks and gussets) and of the back corner radius;
// swinging open, the strap must pass outside the post's top and inside the antenna itself
assert(clip_y - st_w / 2 >= tw_y + tw_w + tw_gus + 1 && clip_y + st_w / 2 <= Do - r_o - 1,
       "clip on an antenna post or on the corner radius");
assert(clip_y - st_w / 2 - y_a > hinge_play + 0.3 + max(norm([tw_y + tw_w + tw_gus - y_a, tw_neck_z - z_a]),
       norm([tw_y + tw_w - y_a, tw_top - z_a])), "open lid's strap would sweep the antenna post");
assert(tw_jx - ant_base_d / 2 - (Lo / 2 + st_xo) >= g_ax + 0.7 - 1e-6,
       "open lid's strap would brush the antenna (axial play + 0.7)");
// hanger: on the flat of the back wall, under the lid skirt
assert(hg_w / 2 <= Lo / 2 - r_o && hg_h <= z_sb - 6, "hanger off the back wall's flat or too tall");
assert(norm([rib_y0 - y_a, Hb - rib_h - z_a]) > norm([rim_w - y_a, Hb - z_a]) + 0.5,
       "lid ribs would sweep into the rim when opening");
// rainproof chain: the slot climbs further than its own height, so no level path runs from the
// shaft into the box; its mouth is above the heat-shrink end (drip loop); 2 mm of solid above it
assert(cab_rise >= 2 * cab_vhalf + 2, "cable slot does not climb clear of its own height");
assert(cab_z_shaft - cab_vhalf > tw_hs_bot, "cable slot mouth below the jack's heat-shrink end");
assert(cab_z_box + cab_vhalf <= tw_neck_z - 2, "under 2 mm of solid over the cable slot");
assert(tw_hs_bot >= 7, "jack heat-shrink end too near the shaft bottom for a drip loop");
assert(tw_y - tw_w - tw_gus > r_o, "antenna post on the corner radius");
assert(sma_hex_d + 2 < tw_cav, "jack hex does not fit the tower");
assert(ant_bore_d >= 12.4, "bore too small for the jack's washer and an 8 mm deep socket (OD <= 12)");
assert((tw_cav + 2 * tw_wall - ant_bore_d) / 2 >= 2.5, "post wall round the antenna bore under 2.5 mm");
assert(ant_bore_depth >= jack_above + 5, "antenna base sits less than 5 mm inside the post");
assert(tw_ch < (tw_cav + 2 * tw_wall - ant_bore_d) / 2 - 1, "top chamfer eats the bore's rim");
if (!coupon) {
    for (l = links) assert(route(l[0], l[1], l[3]) <= l[2] - 20, str("pigtail too short: ", l));
    for (p = sma_ports) for (s = standoffs)
        assert(norm([p[0] - s[0], p[1] - s[1]]) > sma_hex_d / 2 + so_d / 2 + 1, "jack on a standoff");
    for (p = concat(sma_ports, [port_power])) assert(
        p[0] > 6 && p[0] < Li - 6 && p[1] > 6 && p[1] < Di - 6, "port too close to a wall");
    assert(norm([port_power[0] - port_rtk[0], port_power[1] - port_rtk[1]]) > gland_keep_d / 2 + 7);
}
// The lid's top: the clip straps' raised returns, above the plate (the anchor foot is 1 mm over it).
lid_print_z = max(Hb + t_l + 1, st_root_z + 1 + st_cap_t) - lid_low;
assert(max(Hb, tw_top) <= print_volume[2] && lid_print_z <= print_volume[2]
       && hp_len <= print_volume[0] && Lo + 2 * so <= print_volume[0], "a print exceeds the printer");
// mount_interface.scad sizes the latch for an outward 100 N push at z = 50; this box's lid top:
latch_top = max(0, tip_dead + 100 * (Hb + t_l)) / latch_lever;
if (!coupon) echo(str("MOUNT outward 100 N at this lid top (z=", Hb + t_l, "): latch ", round(latch_top),
                      " N of ", round(uplift_cap), ", margin ", round(uplift_cap / latch_top * 100) / 100,
                      " (the interface's rule is 3, checked at z = 50)"));
echo(str("BOX outer ", Lo, " x ", Do, " x ", Hb + t_l, "; lid ", Lo + 2 * so, " x ", Do + 2 * so,
         "; with towers ", 2 * tw_out, " wide; lid prints top-up on supports, ", lid_print_z,
         " mm tall; hinge pin ", hp_len, " mm; HaLow antennas (end-wall posts) ", 2 * tw_jx,
         " mm apart"));
// Box-frame y where probe_base_station.py hangs the hardware it weighs (BOX_HARDWARE): the board
// stacks' centres (the Zero's 65 x 30 board), the antenna jacks on the end-wall and rear posts,
// the front ends of the Intel 5300's rear routes (its U.FL sockets) and of the RTK route (the floor
// jack), the cord hole, and mid-floor.
if (!coupon) echo(str("LOADPOINTS opi=", ib([0, opi_xy[1] + opi_size[0] / 2])[1],
                      " zero=", ib([0, zero_xy[1] + 15])[1], " halow=", tw_y, " rear=", rear_jack_y,
                      " intel=", ib(ufl_intel)[1], " rtk=", ib(port_rtk)[1],
                      " cord=", pb_cord_c[1], " floor=", ib([0, Di / 2])[1]));
if (!coupon) echo(str("REAR POSTS round-pole base x=", rear_posts_round, "; hanger's bases x=",
                      rear_posts_hanger, "; jacks ", rear_jack_y - Do, " behind the back wall"));
echo(str("ANTENNA POST bore ", ant_bore_d, " x ", ant_bore_depth, " deep for a ", ant_base_d,
         " mm base; base inside the post ", ant_bore_depth - jack_above, " mm; post top ", tw_top,
         "; open shaft below the panel; cable slot climbs ", round(cab_rise * 10) / 10,
         " mm from z=", round(cab_z_shaft * 10) / 10, " to ", round(cab_z_box * 10) / 10,
         "; heat-shrink end z=", round(tw_hs_bot * 10) / 10));
echo(str("HINGE axis y=", y_a, " z=", z_a, "; skirt drop ", drop, "; radial play=", hinge_play,
         "; ", len(hinge_x), " sets; pin ", hp_d, " in ", hp_bore, " bores, barb strain ",
         round(hp_strain * 10000) / 100, " %; skirt over the seam ",
         drop, " (", round(notch_cover * 10) / 10, " where notched); cord proud ", proud, " (",
         round(100 * (proud - latch_play) / cord_d), "% squeeze at the latches, >= ",
         round(100 * (proud - hinge_play) / cord_d), "% at the hinge edge, ",
         round(100 * squeeze), "% pressed shut); cord length ", round(cord_len), " mm"));
echo(str("RELIEF skirt gap to the back wall ", round(relief_top * 100) / 100, " at the top, ",
         round(relief_bot * 100) / 100, " at the bottom edge (front and sides ", c_s,
         "); back skirt wall ", round((so_b - relief_top) * 100) / 100, " .. ",
         round((so_b - relief_bot) * 100) / 100, "; swept ", round(sw_deg * 10) / 10, " deg"));
echo(str("CLIP strap ", st_w, " x ", st_t, ", flush upper span ", st_high_t, ", rail ribs ",
         st_rib_t, ", free length ", st_L, "; release ", st_defl, " nominal / ", st_release,
         " with allowances (root strain ",
         round(st_strain * 10000) / 100, " %); nominal push ", round(st_k * st_defl * 10) / 10,
         " N; lid ", round(ret_lid), " N (strap ", round(ret_strap), ", rails ", round(ret_rails),
         ", crossbar ", round(ret_bar), ", anchor ", round(ret_root), "); peg root ", round(ret_peg),
         " N; assembled ", round(retention), " N; edge moves ", round(st_peel * 100) / 100,
         " mm under 40 N; keel overhang ", peg_cant, "; SMA thread left for the antenna nut ",
         sma_thread - sma_land - sma_stack, " of ", sma_plug_need, " mm"));
// probe_swing.py / probe_base_station.py: the clip zone (straps flex there) and the knuckle zone
echo(str("LATCHZONE x=", Lo / 2 + so, " y=", clip_y, " w=", st_w));
echo(str("KNUCKLEZONE half=", set_half, " r=", R_n, " n=", len(hinge_x), " x0=", hinge_x[0],
         " hs=", len(hinge_x) > 1 ? hinge_x[1] - hinge_x[0] : 0,
         " rimz=", Hb, " lo=", Lo / 2 + c_s, " d0=", -c_s, " d1=", Do + c_s));
if (!coupon) for (l = links) echo(str("PIGTAIL route ", round(route(l[0], l[1], l[3])), " of ", l[2], " mm"));

// ---- helpers ----------------------------------------------------------------------------------
module rbox(x0, y0, x1, y1, r, z0, z1) {
    rr = max(min(r, (x1 - x0) / 2 - 0.01, (y1 - y0) / 2 - 0.01), 0.01);
    hull() for (x = [x0 + rr, x1 - rr], y = [y0 + rr, y1 - rr])
        translate([x, y, z0]) cylinder(r = rr, h = z1 - z0);
}
// 2D children in the (y, z) plane, extruded along +x from x0
module along_x(x0, len) multmatrix([[0, 0, 1, x0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    linear_extrude(len) children();
// 2D children in the (x, z) plane, extruded along +y from y0
module along_y(y0, len) translate([0, y0 + len, 0]) rotate([90, 0, 0]) linear_extrude(len) children();
module swing(a) translate([0, y_a, z_a]) rotate([a, 0, 0]) translate([0, -y_a, -z_a]) children();
function base_segs(xc) = [[xc - kl_len / 2 - g_ax - kb_len, xc - kl_len / 2 - g_ax],
                          [xc + kl_len / 2 + g_ax, xc + kl_len / 2 + g_ax + kb_len]];

// ---- base -------------------------------------------------------------------------------------
module rim_flange() {
    e = rim_w - t_w;
    zb = Hb - flange_t;
    difference() {
        rbox(-Lo / 2 + t_w - 0.01, t_w - 0.01, Lo / 2 - t_w + 0.01, Do - t_w + 0.01, r_o - t_w,
             zb - e, Hb);
        hull() {   // 45 deg corbel under the flange
            rbox(-Lo / 2 + t_w, t_w, Lo / 2 - t_w, Do - t_w, r_o - t_w, zb - e - 0.01, zb - e);
            rbox(-Lo / 2 + rim_w, rim_w, Lo / 2 - rim_w, Do - rim_w, 0.5, zb, zb + 0.01);
        }
        rbox(-Lo / 2 + rim_w, rim_w, Lo / 2 - rim_w, Do - rim_w, 0.5, zb, Hb + 1);
    }
}
module cord_groove() {
    a = (rim_w - groove_w) / 2;
    difference() {
        rbox(-Lo / 2 + a, a, Lo / 2 - a, Do - a, r_o - a, Hb - groove_d, Hb + 1);
        rbox(-Lo / 2 + a + groove_w, a + groove_w, Lo / 2 - a - groove_w, Do - a - groove_w,
             max(r_o - a - groove_w, 0.3), Hb - groove_d - 1, Hb + 2);
    }
}
module base_knuckle_2d() hull() {
    translate([y_a, z_a]) circle(r = r_k);
    translate([y_a, z_a - td]) square(0.02, center = true);
    translate([0.6, z_a + r_k - 0.01]) square(0.02, center = true);
    translate([0.6, z_a - td - (0.6 - y_a) * tan(flank)]) square(0.02, center = true);
}
module base_hinge(xc) {
    s = base_segs(xc);
    for (k = s) difference() {
        along_x(k[0], k[1] - k[0]) base_knuckle_2d();
        along_x(k[0] - 1, k[1] - k[0] + 2) hinge_bore_2d();
    }
}
// Clip, base half: a pad on the side wall (50 deg corbel underneath, finger room below it) and the
// peg on the pad face. Peg = (V-keeled section along x) cut by (tip land + lead-in ramp profile).
module clip_pad(s) mirror([s < 0 ? 1 : 0, 0, 0]) {
    X = Lo / 2;
    along_y(clip_y - pad_w / 2, pad_w) polygon([[X - 0.5, pad_z0 - 0.5 * tan(flank)],
        [X + pad_x, pad_z0 + pad_x * tan(flank)], [X + pad_x, pad_z1 - 1], [X + pad_x - 1, pad_z1],
        [X - 0.5, pad_z1]]);
    intersection() {
        along_x(X + pad_x - 0.5, peg_cant + 0.5) polygon([[clip_y - keel_w / 2, peg_zb],
            [clip_y + keel_w / 2, peg_zb], [clip_y + peg_w / 2, peg_zb + hop_rise],
            [clip_y + peg_w / 2, peg_zt], [clip_y - peg_w / 2, peg_zt],
            [clip_y - peg_w / 2, peg_zb + hop_rise]]);
        along_y(clip_y - peg_w, 2 * peg_w) polygon([[X + pad_x - 0.5, peg_zb - 1],
            [X + peg_x, peg_zb - 1], [X + peg_x, peg_zb + peg_land], [X + pad_x, peg_zt],
            [X + pad_x - 0.5, peg_zt]]);
    }
}
// Mount, box half: floor-tied rear wall backing, hanger plate and latch lug. plate = false: the
// backing alone (the round-pole base: its jaw replaces the plate; the fit plates are notched round
// the backing).
module hanger(plate = true) {
    v1 = Do + hg_off + hg_t;
    tie_cap_t = 2;
    if (plate) translate([-hg_w / 2, Do + hg_off, 0]) cube([hg_w, hg_t, hg_h + tie_cap_t]);
    // Spread the web roots into the box floor. Keep the floor gland's
    // locknut and tool envelope clear without changing the outer wall.
    backer_extra = 5;
    backer_w = hg_w + 8;
    difference() {
        translate([-backer_w / 2, Do - t_w - backer_extra, 0])
            cube([backer_w, t_w - 0.2 + backer_extra, hg_h + tie_cap_t]);
        if (!coupon)
            at_i(port_power, t_f - 0.02)
                cylinder(d = gland_keep_d, h = hg_h + tie_cap_t, $fn = 48);
    }
    // Tie the webs together above the 20 mm tongue tips. Opposing 45°
    // ramps grow off the rear wall and plate to close the pocket without supports.
    if (plate) along_x(-hg_w / 2, hg_w) {
        polygon([[Do - 0.3, hg_h - hg_off / 2 - 0.2],
                 [Do, hg_h - hg_off / 2 - 0.2],
                 [Do + hg_off / 2 + 0.2, hg_h], [Do - 0.3, hg_h]]);
        polygon([[Do + hg_off, hg_h - hg_off / 2 - 0.2],
                 [Do + hg_off + 0.3, hg_h - hg_off / 2 - 0.2],
                 [Do + hg_off + 0.3, hg_h], [Do + hg_off / 2 - 0.2, hg_h]]);
    }
    if (plate) translate([-hg_w / 2, Do - 0.3, hg_h - 0.05])
        cube([hg_w, hg_off + 0.6, tie_cap_t + 0.05]);
    if (plate) for (x = [-hg_w / 2, -hg_web / 2, hg_w / 2 - hg_web])
        translate([x, Do - 0.5, 0]) cube([hg_web, hg_off + 0.51, hg_h]);
    if (plate) along_x(-lug_w / 2, lug_w) polygon([[v1 - 0.01, 0], [v1 + lug_p, lug_p * tan(lug_lead)],
        [v1 + lug_p, lug_h], [v1 - 0.01, lug_h]]);
}
module rear_post_pose(x) {
    translate([x + tw_y, Do - Lo / 2 + rear_post_offset, 0])
        rotate([0, 0, 90]) children();
}
// z0: the print bed, where the post and its bridge block start (post_z0).
module tower_solid(s, rear_offset = 0, z0 = 0) mirror([s < 0 ? 1 : 0, 0, 0]) {
    translate([tw_x0, tw_y - tw_w, z0]) cube([tw_out - tw_x0, 2 * tw_w, tw_top - tw_ch - z0]);
    hull() {   // chamfered top: rain runs off
        translate([tw_x0, tw_y - tw_w, tw_top - tw_ch - 0.01]) cube([tw_out - tw_x0, 2 * tw_w, 0.01]);
        translate([tw_x0 + tw_ch, tw_y - tw_w + tw_ch, tw_top - 0.01])
            cube([tw_out - tw_x0 - 2 * tw_ch, 2 * tw_w - 2 * tw_ch, 0.01]);
    }
    // bridge block to the end wall, from the bed to under the lid skirt, wider than the post
    translate([Lo / 2 - 0.5 - rear_offset, tw_y - tw_w - tw_gus, z0])
        cube([tw_out - Lo / 2 + 0.5 + rear_offset, 2 * (tw_w + tw_gus), tw_neck_z - z0]);
    // 45 deg root gussets on the post's front and back faces, standing on the bridge
    for (m = [0, 1]) translate([0, 2 * tw_y * m, 0]) mirror([0, m, 0])   // reflect about y = tw_y
        multmatrix([[0, 0, 1, tw_x0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]])   // (y, z) 2D, along x
            linear_extrude(tw_out - tw_x0) polygon([[tw_y + tw_w - 0.01, tw_neck_z - 0.01],
                [tw_y + tw_w + tw_gus, tw_neck_z - 0.01], [tw_y + tw_w - 0.01, tw_neck_z + tw_gus]]);
}
module tower_void(s, rear_offset = 0, z0 = 0) mirror([s < 0 ? 1 : 0, 0, 0]) {
    c = tw_cav / 2;
    // drained shaft, open at the bottom (the bed): the jack goes in from below, water falls out
    translate([tw_x0 + tw_wall, tw_y - c, z0 - 1])
        cube([tw_cav, tw_cav, tw_panel_z - sma_land + 1 - z0]);
    translate([tw_jx, tw_y, tw_panel_z - sma_land - 1]) linear_extrude(sma_land + 2) sma_hole_2d();
    translate([tw_jx, tw_y, tw_panel_z]) cylinder(d = ant_bore_d, h = ant_bore_depth + 1, $fn = 96);
    translate([tw_jx, tw_y, tw_panel_z + tw_drain_d / 2]) rotate([0, 90, 0])   // weep, outward
        cylinder(d = tw_drain_d, h = tw_out - tw_jx + 1, $fn = 24);
    // Keep the same vertical rise at rear posts while reaching the rear wall.
    slope = rear_offset > 0 ? rear_post_cable_slope : cab_slope;
    // Lead-in past both faces, along the axis: the ends lie in air, so e moves no surface of the
    // part. 1.6, not 1.5: on the 2026-12-15 box, 1.5 left a zero-area facet on each end wall.
    e = 1.6;
    hull() for (yo = [-1, 1] * (cab_w - cab_h) / 2, end = [0, 1])
        translate(end == 0
            ? [cab_x_shaft + e * cos(slope), tw_y + yo, cab_z_shaft - e * sin(slope)]
            : [cab_x_box - rear_offset - e * cos(slope), tw_y + yo, cab_z_box + e * sin(slope)])
            sphere(d = cab_h, $fn = 24);
}
module sma_hole_2d() intersection() {
    circle(d = sma_hole_d, $fn = 48);
    translate([-sma_hole_d, -sma_hole_d]) square([sma_hole_d + sma_flat - sma_hole_d / 2, 2 * sma_hole_d]);
}
// Bring the main box underside down to the dock's bearing plane. Recess the
// saddle and port fittings to their original Z=0 seats; neither needs new hardware.
// saddle = false: no saddle seats (the round-pole base, whose jaw stands where they were).
module box_flush_underside(saddle = true) if (!coupon) {
    z0 = mast_box_dock_z(true);
    difference() {
        rbox(-Lo / 2, 0, Lo / 2, Do, r_o, z0, 0.05);
        translate([0, 0, z0]) mast_box_dock_cuts();
        if (saddle) translate([0, Do, 0]) {
            sd_box(-sd_w / 2 - sd_c, sd_w / 2 + sd_c, sd_front - sd_c, 1, z0 - 1, 0);
            for (a = sd_arms)
                sd_box(a[0] - sd_c, a[1] + sd_c, -sd_arm_len - sd_c, sd_front, z0 - 1, 0);
        }
        // Tool wells leave only the original panel thickness around each through hole.
        for (p = sma_ports) at_i(p, z0 - 1) cylinder(d = sma_seat_d + 2, h = 1 - z0);
        // The power pass-through opens straight into the power box: no gland, no well.
        at_i(port_power, z0 - 1) cylinder(d = gland_hole_d, h = 1 - z0);
        translate([0, 0, z0]) pb_slots();
    }
}

// ---- round-pole jaw (owner 2026-12-21) --------------------------------------------------------
// "redesign the basestation box so those are no two pieces that fit together, but one side of
// the pole connection and the basestation box all prints as a single peice. The connection must
// be very very strong." The front jaw had broken where the saddle the box hung on met the collar
// on two thin strips of floor. round_post_mount.scad's front jaw now grows out of the flat-floor
// base's back wall, from the slab's underside (the print bed) to just under the lid's back skirt,
// and spans the wall between the end posts, merging into their bridges over their full depth: one
// block along the wall, on the bed. The middle rear post stands in it, its shaft open through it
// to the bed. Its rear jaw and keys close it round the pole. The slab keeps no saddle seats.
round_pole_in = 7.60;        // the pole's outside circumference, in (ROUND_POST_MOUNT.md)
rj_c = 1.5;                  // under the lid's back skirt
rj_notch = true;             // false: no cut under the skirt (negative control for the lid probe)
function rj_face(s) = coupon ? 0 : min([for (x = rear_posts_round) if (s * x > 0)
    abs(x) - tw_w - tw_gus]);                           // an end post's bridge face, |x|, side s
rj_span = [-rj_face(-1) - 0.5, rj_face(1) + 0.5];        // 0.5 mm into each end post's bridge
rj_depth = tw_out - Lo / 2 + rear_post_offset;           // the bridges' back face (v)
rj_back = 2 * rear_post_outer_x;   // the jaw and the end posts' bridges along the wall, trimmed
rj_key = round_key_path(round_pole_in);
function rj_z0() = mast_box_dock_z(true);                // the jaw's foot: the slab's underside
module round_jaw(c) difference() {
    translate([0, Do, rj_z0()]) front_jaw(c, rj_span, rj_depth);
    // The back skirt reaches down to z_sb, so_b behind the wall; behind that, a 45 deg ramp up.
    if (rj_notch) along_x(rj_span[0] - 1, rj_span[1] - rj_span[0] + 2)
        polygon([[Do - 1, z_sb - rj_c], [Do + so_b + rj_c, z_sb - rj_c],
                 [Do + so_b + rj_c + 200, z_sb - rj_c + 200], [Do - 1, z_sb - rj_c + 200]]);
}
// An antenna on each rear post's jack, 20 mm across and 250 mm tall (clamp clearance probe).
module rear_antennas()
    for (x = rear_posts_round) translate([x, rear_jack_y, tw_top]) cylinder(d = 20, h = 250);
// The box's inside, floor included, 0.01 mm in from the walls' inner faces: the rear posts' cable
// slots cut those faces at different x on the two bases, and a region ending on them leaves
// zero-volume edges that the probe would read as a difference.
module rj_inside() rbox(-Li / 2 + 0.01, t_w + 0.01, Li / 2 - 0.01, t_w + Di - 0.01, r_o - t_w - 0.01,
                        0, Hb + 1);
// Strength, calculated: mount_interface.scad's PETG, dead load and case (a), 100 N down at the
// box centre, as a moment about the back wall. The block where it leaves the wall, as a plain
// rectangle under the skirt cut; and on the box side only the slab and floor in line with the
// block and the end posts' bridges: no walls and no backing, though they carry part of it too.
rj_M = mi_W * mi_box_v + mi_mast_N * mi_mast_v + 100 * mi_box_v;   // N mm
rj_w = rj_span[1] - rj_span[0];
rj_block = rj_M / (rj_w * pow(z_sb - rj_c - rj_z0(), 2) / 6);       // MPa
rj_slab = rj_M / (rj_back * pow(t_f - rj_z0(), 2) / 6);
if (!coupon) {
    echo(str("ROUND JAW ", round_pole_in, " in pole: ", rj_w, " mm wide at the back wall, ",
             rj_back, " with the end posts' bridges; z ", rj_z0(), " to ",
             rj_z0() + round_collar_h(), " (", z_sb - rj_c, " under the lid skirt); design load ",
             round(rj_M / 100) / 10, " N m at the wall with 100 N on the box: block ",
             round(rj_block * 100) / 100, " MPa, slab and floor in line with it and the bridges ",
             round(rj_slab * 10) / 10, " MPa of ", mi_s_in, " (x", floor(mi_s_in / rj_slab * 10) / 10,
             ")"));
    echo(str("ROUNDJAW in=", round_pole_in, " pole_v=", pole_axis_y(round_pole_in)));
    assert(rj_slab <= mi_s_in / 3, "the slab in line with the round-pole jaw: margin under 3");
    assert(rj_z0() + round_collar_h() < Hb, "the round-pole jaw must stay under the rim");
}

// pole_in > 0: the flat-floor base with the round-pole front jaw for a pole of that circumference
// (in) instead of the hanger plate; jaw = false leaves the jaw off (probes).
module base(flat_floor = false, pole_in = 0, jaw = true) {
    board_posts = flat_floor ? [] : standoffs;
    on_pole = pole_in > 0;
    rear = rear_posts(on_pole);
    z0 = post_z0(flat_floor);   // the print bed, where every antenna post stands
    assert(!on_pole || flat_floor, "the round-pole jaw stands on the flat-floor base's slab");
    difference() {
        union() {
            difference() {
                rbox(-Lo / 2, 0, Lo / 2, Do, r_o, 0, Hb);
                rbox(-Li / 2, t_w, Li / 2, t_w + Di, r_o - t_w, t_f, Hb + 1);
            }
            rim_flange();
            for (x = hinge_x) base_hinge(x);
            for (s = [-1, 1]) clip_pad(s);
            for (s = tw_sides) tower_solid(s, 0, z0);
            for (x = rear) intersection() {
                rear_post_pose(x) tower_solid(1, rear_post_offset, z0);
                // Trim only the bridge wings; leave the full post and shaft.
                t = rear_post_trim(x, on_pole);
                translate([t[0], Do - 1, z0 - 1])
                    cube([t[1] - t[0], tw_out - Lo / 2 + rear_post_offset + 2, tw_top + 2 - z0]);
            }
            hanger(plate = !on_pole);
            if (flat_floor) box_flush_underside(saddle = !on_pole);
            else mast_box_dock_pad();
            if (on_pole && jaw) round_jaw(pole_in);
            for (p = board_posts)
                translate([ib(p)[0], ib(p)[1], t_f - 0.01]) cylinder(d = so_d, h = p[2] + 0.01, $fn = 32);
        }
        cord_groove();
        for (s = tw_sides) tower_void(s, 0, z0);
        for (x = rear) rear_post_pose(x) tower_void(1, rear_post_offset, z0);
        for (p = board_posts) translate([ib(p)[0], ib(p)[1], t_f + p[2] - pilot_depth_at(p)])
            cylinder(d = pilot_d, h = pilot_depth_at(p) + 1, $fn = 24);
        if (!flat_floor) mast_box_dock_cuts();
        for (p = sma_ports) translate([ib(p)[0], ib(p)[1], -1]) linear_extrude(t_f + 2) sma_hole_2d();
        for (p = sma_ports) translate([ib(p)[0], ib(p)[1], sma_land]) cylinder(d = sma_seat_d, h = t_f, $fn = 48);
        if (!coupon)
            translate([ib(port_power)[0], ib(port_power)[1], -1]) cylinder(d = gland_hole_d, h = t_f + 2);
    }
}

// ---- lid (closed frame) -----------------------------------------------------------------------
module lid_knuckle_2d() hull() {
    translate([y_a, z_a]) circle(r = r_k);
    translate([lk_leaf_y0, Hb]) square([-c_s - lk_leaf_y0, t_l]);   // leaf of the lid plate
}
module lid_ribs() {
    x0 = -Lo / 2 + rim_w + 1;
    x1 = Lo / 2 - rim_w - 1;
    y1 = Do - rim_w - max(1, hinge_play + 0.3); // back rib clears the rim flange through hinge play
    assert(Do - rim_w - y1 >= hinge_play + 0.3 - 1e-6,
           "rear lid rib must clear the back rim flange through hinge play");
    z0 = Hb - rib_h;
    difference() {
        translate([x0, rib_y0, z0]) cube([x1 - x0, y1 - rib_y0, rib_h + 0.01]);
        translate([x0 + rib_t, rib_y0 + rib_t, z0 - 1]) cube([x1 - x0 - 2 * rib_t, y1 - rib_y0 - 2 * rib_t, rib_h + 2]);
    }
    for (x = [-Lo / 6, Lo / 6]) translate([x - rib_t / 2, rib_y0, z0]) cube([rib_t, y1 - rib_y0, rib_h + 0.01]);
    translate([x0, (rib_y0 + y1) / 2 - rib_t / 2, z0]) cube([x1 - x0, rib_t, rib_h + 0.01]);
}
// The fixed foot grows from the lid edge. The thick spring occupies that edge over the skirt;
// only the spring moves in the clip_flex clearance probe.
module clip_strap(s) mirror([s < 0 ? 1 : 0, 0, 0]) {
    X = Lo / 2;
    y0 = clip_y - st_w / 2;
    top = Hb + t_l;
    along_y(y0, st_w) polygon([
        [X + st_anchor_in, top - 0.3], [X + st_anchor_out, top - 0.3],
        [X + st_anchor_out, st_root_z + 1], [X + st_flush_xi - 0.25, st_root_z + 1],
        [X + st_flush_xi, st_root_z], [X + st_xo, st_root_z],
        [X + st_xo, st_root_z + 1 + st_cap_t], [X + st_anchor_in + 5, st_root_z + 1 + st_cap_t],
        [X + st_anchor_in, top + 1]]);
    translate([clip_flex, 0, 0]) {
        difference() {
            along_y(y0, st_w) polygon([[X + st_xi, st_z0], [X + st_xo, st_z0],
                [X + st_xo, st_root_z + 0.01], [X + st_flush_xi, st_root_z + 0.01],
                [X + st_flush_xi, z_sb], [X + st_xi, st_blend_z]]);
            // Window bearing edge: a flat between two self-supporting slopes.
            along_x(X + st_xi - 1, st_t + 2) polygon([[clip_y - trough_w / 2, st_edge],
                [clip_y + trough_w / 2, st_edge], [clip_y + cl_win / 2, st_edge + flank_rise],
                [clip_y + cl_win / 2, win_zt], [clip_y - cl_win / 2, win_zt],
                [clip_y - cl_win / 2, st_edge + flank_rise]]);
            // Taper the inside of the free end so it clears the peg before the strap is relaxed.
            along_y(y0 - 1, st_w + 2) polygon([
                [X + st_xi - 0.1, st_z0 - 1], [X + st_xo - st_tab_flat, st_z0 - 1],
                [X + st_xo - st_tab_flat, st_z0], [X + st_xi, st_z0 + st_tab_bevel],
                [X + st_xi - 0.1, st_z0 + st_tab_bevel]]);
        }
        for (yy = [y0, clip_y + st_rib_y0])
            along_y(yy, st_rib_w) polygon([[X + st_xi + 0.01, st_rib_z0],
                [X + st_xi - st_rib_t, st_rib_z0 + st_rib_t],
                [X + st_xi - st_rib_t, win_zt], [X + st_xi + 0.01, st_rib_z1]]);
    }
}
// The base outline grown by c, as a prism over the skirt's height and below it
module base_env(c, z0, z1) rbox(-Lo / 2 - c, -c, Lo / 2 + c, Do + c, r_o + c, z0, z1);
// Skirt cavity (see "lid relief"): the base envelope swept about the hinge axis in the lid's frame,
// plus a 45 deg lead-in chamfer round the bottom edge (at the back the relief itself is the lead-in).
module skirt_cavity() {
    base_env(c_s, z_sb - 1, Hb + 0.02);
    if (relief) for (i = [0 : sw_n - 1]) hull() for (a = [i, i + 1] * sw_deg / sw_n)
        swing(-a) base_env(c_s, z_sb - 4, Hb + 0.02);
    hull() {
        base_env(c_s, z_sb + ch_s, z_sb + ch_s + 0.01);
        base_env(c_s + ch_s, z_sb - 0.01, z_sb);
    }
}
module lid_outline(z0, z1) rbox(-Lo / 2 - so, -so, Lo / 2 + so, Do + so_b, r_o + so, z0, z1);
module lid() {
    difference() {
        union() {
            difference() {
                union() {
                    lid_outline(Hb, Hb + t_l);
                    difference() {
                        lid_outline(z_sb, Hb + 0.01);
                        skirt_cavity();
                    }
                }
                for (s = [-1, 1]) mirror([s < 0 ? 1 : 0, 0, 0])
                    translate([Lo / 2 + st_recess_x, clip_y - st_w / 2 - st_relief, z_sb - 0.01])
                        cube([so - st_recess_x + 1, st_w + 2 * st_relief, drop + t_l + 0.02]);
            }
            lid_ribs();
            for (xc = hinge_x) along_x(xc - kl_len / 2, kl_len) lid_knuckle_2d();
            for (s = [-1, 1]) clip_strap(s);
        }
        for (xc = hinge_x) {
            s = base_segs(xc);
            along_x(xc - kl_len / 2 - 1, kl_len + 2) hinge_bore_2d();
            // clear the base knuckles over their whole swing
            for (k = s) translate([k[0] - g_ax, y_a, z_a]) rotate([0, 90, 0])
                cylinder(r = R_n, h = k[1] - k[0] + 2 * g_ax - 0.01);
        }
    }
}

// Pin bore in the (y, z) plane, teardrop roof up: base and lid both print in their installed pose.
module hinge_bore_2d() translate([y_a, z_a]) hull() {
    circle(d = hp_bore, $fn = 48);
    translate([0, hp_bore / 2 * sqrt(2)]) square(0.02, center = true);
}

// Hinge pin, installed frame shifted to the axis: x as installed, (y, z) about the axis.
module hinge_pin() intersection() {
    difference() {
        union() {
            translate([hp_x0 - hp_ax - hp_head_t, 0, 0]) rotate([0, 90, 0])
                cylinder(d = hp_head_d, h = hp_head_t + 0.01, $fn = 48);
            translate([hp_x0 - hp_ax, 0, 0]) rotate([0, 90, 0])
                cylinder(d = hp_d, h = hp_x1 - hp_x0 + 2 * hp_ax + 0.01, $fn = 48);
            translate([hp_x1 + hp_ax, 0, 0]) rotate([0, 90, 0])   // barb: catch face, then lead-in
                cylinder(d1 = hp_d + 2 * hp_barb, d2 = hp_d - 0.6, h = hp_barb_len, $fn = 48);
        }
        translate([hp_x1 + hp_ax + hp_barb_len - hp_slot_len, -hp_slot / 2, -hp_d])
            cube([hp_slot_len + 1, hp_slot, 2 * hp_d]);
    }
    translate([hp_x0 - hp_head_t - 5, -hp_head_d, -(hp_d / 2 - hp_flat)])   // the D-flat
        cube([hp_len + 10, 2 * hp_head_d, hp_head_d]);
}
module hinge_pin_installed(dx = 0) translate([dx, y_a, z_a]) hinge_pin();

// ---- ghosts: what goes inside, for the clearance probes and the renders ----------------------
module at_i(p, z) translate([ib(p)[0], ib(p)[1], z]) children();
// The Orange Pi's board frame (see "boards") turned into the box; z from the board's underside.
module at_opi(zb) translate([ib(opi_xy)[0] + opi_size[1], ib(opi_xy)[1], zb]) rotate([0, 0, 90])
    children();
opi_zb = t_f + opi_h + 0.02;
zero_zb = t_f + zero_h + 0.02;
module ghost_opi() at_opi(opi_zb) {
    zt = opi_size[2];
    cube(opi_size);                                                       // PCB
    translate([68, 2, zt]) cube([23.5, 52, 16]);                          // RJ45 + USB-A block
    translate([0, 0, zt + stack]) cube([65, 56, 1.6]);                    // HaLow HAT (ASSUMED)
    translate([7, 6, zt + stack + 1.6]) cube([51, 30, 5.7]);              // mini-PCIe card + socket
    translate([55, 11, zt + stack + 7.3]) cylinder(d = 4, h = 2.5);       // its U.FL plug
    translate([14, 13, -8]) cube([51, 30, 7.5]);    // Intel 5300 on an M.2 adapter (ASSUMED)
    for (y = [22, 30, 38]) translate([25, y, -8 - 2.5]) cylinder(d = 6, h = 2.6);   // its plugs
}
// Plugs, their cables and fingers (owner 2026-12-15): the room each port needs, from its face.
module opi_keepout() at_opi(opi_zb) {
    zt = opi_size[2];
    translate([91.6, 2, zt - 1]) cube([usb_reach, 52, 16 + 7]);                       // RJ45, USB-A
    translate([opi_usbc_x - 8, -usbc_reach, zt - 1]) cube([16, usbc_reach - 0.1, 11]); // USB-C power
    translate([opi_hdmi_x - 12, -hdmi_reach, zt - 1]) cube([24, hdmi_reach - 0.1, 13]);
    translate([-sd_reach, 0, -4]) cube([sd_reach - 0.1, opi_size[1], 8]);             // SD, buttons
}
// lift: the Zero and its HAT stand fp_t higher on the no-pad fit plate.
module ghost_zero(lift = 0) at_i(zero_xy, zero_zb + lift) {
    hr = zero_pcb + stack;                                                // RTK HAT underside
    ht = hr + rtk_pcb + stack;                                            // HaLow HAT underside
    cube([65, 30, zero_pcb]);
    translate([0, 0, hr]) cube([65, 30.5, rtk_pcb + 2.4]);               // LC29H(BS) pHAT
    translate([55, 20, hr + rtk_pcb]) cylinder(d = 4, h = 2.5);           // its IPEX plug
    translate([0, 0, ht]) cube([65, 56.5, 1.6]);                          // HaLow HAT
    translate([7, 20, ht + 1.6]) cube([51, 30, 5.7]);                     // mini-PCIe card + socket
    translate([55, 45, ht + 7.3]) cylinder(d = 4, h = 2.5);               // its U.FL plug
}
// Behind the Zero: its micro-USB power, USB and mini-HDMI leads, under the HAT and on between the
// HAT's two back posts; at its right end the SD card.
module zero_keepout(lift = 0) at_i(zero_xy, zero_zb + lift) {
    translate([7, 30.1, zero_pcb - 0.5]) cube([51, zero_reach, 9.5]);
    translate([65.1, 0, -2]) cube([sd_reach, 30, 5]);
}
module keepouts(zero_lift = 0) if (!coupon) { opi_keepout(); zero_keepout(zero_lift); }
// rear: the base's rear posts (rear_posts(on_pole)).
module ghost_ports(rear = rear_posts_hanger) {
    for (p = sma_ports) at_i(p, t_f + 0.02) {
        cylinder(d = sma_hex_d, h = sma_hex_t);
        cylinder(d = sma_shrink_d, h = sma_hex_t + sma_shrink_len);
    }
    at_i(port_power, t_f + 0.02) cylinder(d = gland_keep_d, h = 6);   // M25 locknut or putty
    for (p = concat([for (s = tw_sides) [s * tw_jx, tw_y, tw_panel_z]],
                    [for (x = rear) [x, rear_jack_y, tw_panel_z]]))
        translate(p) ghost_post_jack();
}
// One post's jack, nut and antenna base, with the panel top at the origin.
module ghost_post_jack() {
    translate([0, 0, -sma_land - 0.5 - 0.02]) mirror([0, 0, 1]) {
        cylinder(d = sma_hex_d, h = sma_hex_t);                     // jack hex under the panel
        cylinder(d = sma_shrink_d, h = sma_hex_t + sma_shrink_len); // pigtail heat-shrink
    }
    translate([0, 0, 0.02]) cylinder(d = 10.2, h = 2.5);            // O-ring + panel nut
    translate([0, 0, 2.6]) cylinder(d = ant_base_d, h = ant_bore_depth + 20);  // antenna base
}
module ghosts(zero_lift = 0, rear = rear_posts_hanger) if (!coupon) {
    ghost_opi(); ghost_zero(zero_lift); ghost_ports(rear);
}
// ---- antenna post probes' base and footprints (see the post gates under "parts") --------------
module post_probe_base() {
    if (post_probe_base == 0) base();
    else if (post_probe_base == 1) base(true);
    else base(true, round_pole_in);
}
// Each post's and bridge's footprint, inset 0.05 mm, z to z + h, less its shaft.
module post_footprints(z, h) {
    on_pole = post_probe_base == 2;
    module one(rear_offset) difference() {
        translate([Lo / 2 + 0.05 - rear_offset, tw_y - tw_w - tw_gus + 0.05, z])
            cube([tw_out - Lo / 2 + rear_offset - 0.1, 2 * (tw_w + tw_gus) - 0.1, h]);
        translate([tw_x0 + tw_wall - 0.05, tw_y - tw_cav / 2 - 0.05, z - 1])
            cube([tw_cav + 0.1, tw_cav + 0.1, h + 2]);
    }
    for (s = tw_sides) mirror([s < 0 ? 1 : 0, 0, 0]) one(0);
    for (x = rear_posts(on_pole)) intersection() {
        rear_post_pose(x) one(rear_post_offset);
        t = rear_post_trim(x, on_pole);
        translate([t[0] + 0.05, Do, z - 1]) cube([t[1] - t[0] - 0.1, 100, h + 2]);
    }
}

// ---- no-pad fit plate: the boards' plate inside the flat-floor base ---------------------------
// Owner 2026-12-21: the boards stand on this insert ("the insert has the risers"); the base with
// the board posts in its floor is no longer printed, and its whole-floor fit plate is gone.
fp_t = 1.6;
// Owner 2026-12-13: it must fit inside the box. The old fit plate was the whole interior floor, but
// the rim flange's opening is 7.4 mm smaller each way and the hanger's backing stands 5 mm in from
// the back wall. This plate drops straight in through the opening with fp_c all round and is notched
// round the backing; pushed back against it, the notch centres the plate. Standoffs, pilots and
// port centres keep their box coordinates. The port holes uncover the floor's jack seat and the
// gland's keep-out, so the jack and gland still seat on the box floor.
// Owner 2026-12-15: the Orange Pi's posts are fp_t shorter, so it sits at its standard-base height.
// The Zero and its HAT keep their posts and stand fp_t higher (the Zero has ~2 mm under it).
fp_c = 0.5;                  // drop-in clearance to the rim opening and to the backing
fp_shift = [0, 0];           // probe only: the seated plate moved this far in x, y
fp_posts = concat([for (p = opi_posts) [p[0], p[1], p[2] - fp_t]], zero_posts, hat_posts);
module fit_plate_no_pad_2d() difference() {
    r = r_o - t_w;
    x1 = Lo / 2 - rim_w - fp_c - r;
    hull() for (x = [-x1, x1], y = [rim_w + fp_c + r, Do - rim_w - fp_c - r])
        translate([x, y]) circle(r = r);
    // the backing's footprint inside the box, taken from the hanger itself
    offset(delta = fp_c) hull() projection()
        intersection() { hanger(); translate([-Li / 2, t_w, t_f]) cube([Li, Di, 1]); }
}
module fit_plate_no_pad() difference() {
    union() {
        linear_extrude(fp_t) fit_plate_no_pad_2d();
        translate([0, 0, fp_t - 0.01]) linear_extrude(2.01) difference() {   // 2 mm edge lip
            fit_plate_no_pad_2d();
            offset(delta = -2) fit_plate_no_pad_2d();
        }
        for (p = fp_posts) translate([ib(p)[0], ib(p)[1], fp_t - 0.01]) cylinder(d = so_d, h = p[2] + 0.01, $fn = 32);
    }
    for (p = fp_posts) translate([ib(p)[0], ib(p)[1], fp_t + p[2] - 8]) cylinder(d = pilot_d, h = 9, $fn = 24);
    for (p = sma_ports) at_i(p, -1) cylinder(d = sma_seat_d + 2 * fp_c, h = fp_t + 4, $fn = 48);
    at_i(port_power, -1) cylinder(d = gland_keep_d + 2 * fp_c, h = fp_t + 4);
}

// ---- power box (owner 2026-12-15): the two power bricks, under the flat-floor base -------------
// "an enclosure under the basestation box that is large enough to hold the power bricks for the
// orangepi and pizero with a hole large enough for a 3 pronged extension cord end to pass through"
// An open-topped box hangs from two dovetail rails in slots in the flat-floor base's underside slab:
// in front of the saddle arms, right of the RTK jack and clear of the mast. It slides in from the
// front. Near the front each slot narrows (the gate): the rails ride over it pb_drop higher, then
// drop into the wider seat behind it. Seated, the box hangs on the seat's flanks and the gate stops
// it sliding out; lift it pb_drop and pull to take it off. The rails (on the box) and the slots (in
// the slab, printed floor-down) have 50 deg flanks, so neither needs supports.
// The extension cord's socket end comes up through the floor hole. The cord keeper, a slotted
// washer slipped round the cord inside, stops it pulling back out. The bricks' leads go up into the
// main box through the power pass-through (port_power), sealed round them with putty.
// 2026-12-21 (owner): 4 in wide (was 150 mm); the slot by the end wall moved in with its rail.
pb_x = [-26, -26 + 4 * 25.4];   // outer x: 7 mm right of the RTK jack's tool well, 4 in wide
pb_t = 3;                    // walls and floor
pb_in_h = 130;               // inside: the socket end on the keeper, the Orange Pi's brick on top
pb_rail_w = 6;               // dovetail root, on the side walls' tops
pb_rail_h = 6;
pb_fa = 40;                  // flanks 40 deg from vertical: 50 deg overhangs
pb_drop = 1.2;               // the gate's hold: lift the box this much to pass it
pb_rim = pb_drop + 0.3;      // seated rim gap under the slab: 0.3 mm left riding over the gate
pb_ramp = 6;                 // lead-in at the slot mouth, up onto the gate
pb_gate = 10;
pb_play = 0.5;               // seated: to the gate's back face, and to the slot's closed end
// The slots are cut for a pb_rail_h rail, but the box's rails stop pb_box_trim short of it and its
// front and back walls' tops pb_box_trim under the rails' roots, so it has pb_spare of lift to
// spare over the gate (was 0.3 mm). The rails hang on wedge flanks: a tight print (rails fat,
// slots narrow, squish in the slot mouths on the bed) hangs the box 1.19 times the interference
// per side higher, out of that spare.
pb_box_trim = 1;
pb_y0 = pb_ramp + pb_gate + pb_play;   // outer y: the box front, just behind the gate
pb_y1 = pb_y0 + 110;         // ... and its back, clear of the saddle arm seats
pb_z1 = mast_box_dock_z(true) - pb_rim;   // rim (box frame), seated
pb_z0 = pb_z1 - pb_in_h - pb_t;           // underside
pb_tan = tan(pb_fa);
pb_rw0 = pb_rail_w / 2;
pb_sw0 = pb_rw0 + pb_rim * pb_tan;        // slot seat half-width at the slab's underside
pb_gate_dw = pb_drop * pb_tan;            // the gate is this much narrower each side
pb_roof = pb_rail_h - pb_rim + pb_drop + 0.5;   // slot height: 0.5 mm over the lifted rail
pb_sw1 = pb_sw0 + pb_roof * pb_tan;       // slot half-width at its roof
// Lifted past the gate, what meets the slab first: the walls' tops or the rails' tops (the roof).
pb_spare = min(pb_rim, pb_roof + pb_rim - pb_rail_h) + pb_box_trim - pb_drop;
pb_rail_xc = [pb_x[0] + pb_t / 2, pb_x[1] - pb_t / 2];
pb_cord_d = 72;              // floor hole: passes a 57 x 38 mm socket-end section (three-outlet end)
pb_cord_c = [(pb_x[0] + pb_x[1]) / 2, (pb_y0 + pb_y1) / 2];
pb_keep_od = pb_cord_d + 20;   // 10 mm flange; it goes in from the top, so it clears the walls
pb_keep_id = 12;             // round a cord up to 12/3 SJTW (10.9 mm)
pb_keep_slot = 11;           // slipped on sideways; the socket end cannot follow it out
pb_keep_t = 3;
// Contents for the size gate. ASSUMED until measured (README "Measure before printing").
// Owner 2026-12-21: the cord ends in three outlets and both bricks plug straight into it.
pb_cord_end = [38, 57, 70];          // three-outlet grounded socket end (x across, z up)
pb_brick_opi = [48, 65, 32];         // 5 V 3 A USB-C brick body, on the end's end outlet (z: off it)
pb_brick_zero = [27, 45.1, 45.1];    // Raspberry Pi 12.5 W micro-USB supply, on a side outlet (x: off it)
pb_lift = 0;                 // probes: the box lifted ...
pb_dy = 0;                   // ... and moved along y from seated
pb_keep_dx = 0;              // probe: the keeper moved sideways in its hole
pb_pole = 0;                 // probes: 0, the flat-floor base with the hanger; else the round-pole
                             // base for a pole of this outside circumference (in)
module pb_slot_2d(dw = 0) {
    w0 = pb_sw0 - dw;
    w1 = pb_sw1 - dw;
    polygon([[-(w0 - pb_tan), -1], [w0 - pb_tan, -1], [w1, pb_roof], [-w1, pb_roof]]);
}
// Both slots, z from the slab's underside: lead-in ramp, gate, then the seat to the closed end.
module pb_slots() for (xc = pb_rail_xc) translate([xc, 0, 0]) {
    hull() {
        along_y(-1, 1.01) pb_slot_2d();
        along_y(pb_ramp, 0.01) pb_slot_2d(pb_gate_dw);
    }
    along_y(pb_ramp, pb_gate + 0.01) pb_slot_2d(pb_gate_dw);
    along_y(pb_ramp + pb_gate, pb_y1 + pb_play - pb_ramp - pb_gate) pb_slot_2d();
}
module pb_rail_2d() {
    h = pb_rail_h - pb_box_trim;   // the box's rail; the slots are cut for pb_rail_h
    polygon([[-pb_rw0, 0], [pb_rw0, 0], [pb_rw0 + h * pb_tan, h], [-(pb_rw0 + h * pb_tan), h]]);
    c = (pb_rw0 - pb_t / 2) / pb_tan;   // 50 deg corbel from the wall out to the rail root
    polygon([[-pb_t / 2, -c - 0.01], [pb_t / 2, -c - 0.01], [pb_rw0, 0.01], [-pb_rw0, 0.01]]);
}
module power_box_rail(i, lift = 0, dy = 0)
    translate([pb_rail_xc[i], dy, pb_z1 + lift]) along_y(pb_y0, pb_y1 - pb_y0) pb_rail_2d();
module power_box_body() difference() {
    rbox(pb_x[0], pb_y0, pb_x[1], pb_y1, 0.5, pb_z0, pb_z1);
    rbox(pb_x[0] + pb_t, pb_y0 + pb_t, pb_x[1] - pb_t, pb_y1 - pb_t, 1, pb_z0 + pb_t, pb_z1 + 1);
    translate([pb_cord_c[0], pb_cord_c[1], pb_z0 - 1]) cylinder(d = pb_cord_d, h = pb_t + 2, $fn = 96);
    // the front and back walls' tops, between the side walls: pb_box_trim under the rails' roots
    translate([pb_x[0] + pb_t, pb_y0 - 1, pb_z1 - pb_box_trim])
        cube([pb_x[1] - pb_x[0] - 2 * pb_t, pb_y1 - pb_y0 + 2, pb_box_trim + 1]);
}
module power_box(lift = 0, dy = 0) {
    translate([0, dy, lift]) power_box_body();
    for (i = [0, 1]) power_box_rail(i, lift, dy);
}
// Flange on the floor round the hole, spigot in it; installed frame, flange underside at z = 0.
module cord_keeper() difference() {
    union() {
        cylinder(d = pb_keep_od, h = pb_keep_t, $fn = 96);
        translate([0, 0, -pb_t]) cylinder(d = pb_cord_d - 1, h = pb_t + 0.01, $fn = 96);
    }
    translate([0, 0, -pb_t - 1]) cylinder(d = pb_keep_id, h = pb_t + pb_keep_t + 2, $fn = 48);
    translate([0, -pb_keep_slot / 2, -pb_t - 1]) cube([pb_keep_od, pb_keep_slot, pb_t + pb_keep_t + 2]);
}
module cord_keeper_installed(dx = 0)
    translate([pb_cord_c[0] + dx, pb_cord_c[1], pb_z0 + pb_t]) cord_keeper();
// The socket end stands on the keeper, the Orange Pi's brick on its end outlet (on top) and the
// Zero's on the outlet on its +x side, level with the end's middle.
module power_contents() {
    c = pb_cord_c;
    z = pb_z0 + pb_t + pb_keep_t + 0.05;
    translate([c[0] - pb_cord_end[0] / 2, c[1] - pb_cord_end[1] / 2, z]) cube(pb_cord_end);
    translate([c[0] - pb_brick_opi[0] / 2, c[1] - pb_brick_opi[1] / 2, z + pb_cord_end[2]])
        cube(pb_brick_opi);
    translate([c[0] + pb_cord_end[0] / 2, c[1] - pb_brick_zero[1] / 2,
               z + (pb_cord_end[2] - pb_brick_zero[2]) / 2]) cube(pb_brick_zero);
}
// The base the power box gates run on (pb_pole).
module pb_probe_base() if (pb_pole > 0) base(true, pb_pole); else base(true);
if (!coupon) {
    assert(pb_y1 + pb_play <= Do - sd_arm_len - sd_c - 3, "power box slots run into the saddle arm seats");
    assert(pb_rail_xc[1] + pb_sw1 <= Lo / 2 - 4, "power box slot too near the end wall");
    assert(pb_rail_xc[0] - pb_sw1 >= ib(port_rtk)[0] + (sma_seat_d + 2) / 2 + 3,
           "power box slot on the RTK jack's tool well");
    assert(t_f - mast_box_dock_z(true) - pb_roof >= 4, "under 4 mm of slab over the power box slots");
    assert(ib(port_power)[0] - gland_hole_d / 2 - (pb_rail_xc[0] + pb_sw1) >= 2
           && ib(port_power)[0] + gland_hole_d / 2 <= pb_x[1] - pb_t - 1
           && ib(port_power)[1] - gland_hole_d / 2 >= pb_y0 + pb_t + 1
           && ib(port_power)[1] + gland_hole_d / 2 <= pb_y1 - pb_t - 1,
           "power pass-through outside the power box or on a slot");
    assert(pb_cord_d < pb_x[1] - pb_x[0] - 2 * pb_t - 10
           && pb_keep_od < min(pb_x[1] - pb_x[0], pb_y1 - pb_y0) - 2 * pb_t - 2,
           "cord hole or keeper too big for the power box floor");
    assert(pb_cord_d > norm([pb_cord_end[0], pb_cord_end[1]]) + 2,
           "the socket end's section does not pass the floor hole");
    assert(pb_spare >= 1, "under 1 mm of lift to spare over the power box gate");
    echo(str("POWER BOX outer ", pb_x[1] - pb_x[0], " x ", pb_y1 - pb_y0, " x ",
             pb_z1 + pb_rail_h - pb_box_trim - pb_z0, " (inside ", pb_x[1] - pb_x[0] - 2 * pb_t,
             " x ", pb_y1 - pb_y0 - 2 * pb_t, " x ", pb_in_h, "), hangs from z=", pb_z1, " to ",
             pb_z0, "; cord hole ", pb_cord_d, "; gate lift ", pb_drop, ", ", pb_spare,
             " to spare; slot ", 2 * pb_sw0, " .. ", round(2 * pb_sw1 * 10) / 10, " wide, ",
             pb_roof, " deep"));
    echo(str("POWERBOX drop=", pb_drop, " spare=", pb_spare));
}

// ---- bore gauge: fixed sizes so an already printed gauge keeps its calibration and hole order.
gauge_d = [for (k = [0:7]) 13.6 + 0.2 * k];
module bore_gauge() difference() {
    cube([8 * 18, 20, 12]);
    for (k = [0:7]) translate([9 + 18 * k, 10, -1]) cylinder(d = gauge_d[k], h = 14, $fn = 96);
    translate([0, 0, -1]) linear_extrude(14) polygon([[-1, -1], [6, -1], [-1, 6]]);
}
if (part == "bore_gauge") echo(str("GAUGE bores ", gauge_d));

// ---- mount interface stub: the hanger with a strip of the back wall and floor -----------------
mount_shift = [0, 0, 0.01];
mount_leaf = true;           // false: the saddle without its spring leaf (probes)
stub_lug = true;             // false: no lug (insertion probe: the rest must clear the whole saddle)
module hanger_stub() {
    w = hg_w + 12;
    difference() {
        union() {
            translate([-w / 2, Do - t_w, 0]) cube([w, t_w, hg_h + 6]);
            translate([-w / 2, Do - 24, 0]) cube([w, 24, t_f]);
            hanger();
        }
        if (!stub_lug) translate([-lug_w, Do + hg_off + hg_t, -1]) cube([2 * lug_w, lug_p + 1, lug_h + 2]);
    }
}

// Installed external envelope for the saddle, ports and lid clearance probes.
module mast_mounted_envelope(flat_floor) {
    translate([0, 0, mast_box_dock_z(flat_floor)]) mast_assembly();
    if (flat_floor) { box_flush_underside(); power_box(); }
}

// ---- parts ------------------------------------------------------------------------------------
// The base (floor down: print_round; print_no_risers, with the hanger, for the square post's
// saddle), the lid (top-up, on supports) and the hinge pin (on its flat). "print" is the coupon's
// base, and on the full-size box the probes' reference base with the board posts in its floor.
if (part == "print") base();
else if (part == "print_no_risers")
    translate([0, 0, -mast_box_dock_z(true)]) base(flat_floor = true);
// The round-pole base (owner 2026-12-21): the flat-floor base and the front jaw in one print.
else if (part == "print_round") translate([0, 0, -rj_z0()]) base(true, round_pole_in);
else if (part == "round_jaw") translate([0, 0, -rj_z0()]) round_jaw(round_pole_in);   // its share
else if (part == "lid_print") translate([0, 0, -lid_low]) lid();
else if (part == "pins_print") translate([0, 0, hp_d / 2 - hp_flat]) hinge_pin();
// The power box prints floor down, rails up; the cord keeper flange down.
else if (part == "power_box_print") translate([0, 0, -pb_z0]) power_box();
else if (part == "cord_keeper_print") translate([0, 0, pb_keep_t]) rotate([180, 0, 0]) cord_keeper();
// the round-pole base from above: the no-pad plate, the boards and (red) their cable room
else if (part == "layout") {
    color("white") base(true, round_pole_in); color("tan") translate([0, 0, t_f]) fit_plate_no_pad();
    color("green") ghosts(fp_t, rear_posts_round); color("red", 0.4) keepouts(fp_t);
}
else if (part == "power_box_view") {   // the round-pole base with its plate, boards and power box
    color("white") base(true, round_pole_in); color("lightblue", 0.5) lid(); color("tan") translate([0, 0, t_f]) fit_plate_no_pad();
    color("green") ghosts(fp_t, rear_posts_round); color("orange") power_box();
    color("gold") cord_keeper_installed();
    color("darkgreen") power_contents();
}
else if (part == "base") base();
else if (part == "lid") lid();
else if (part == "closed") { color("white") base(); color("lightblue", 0.6) lid(); color("green") ghosts();
    color("orange") hinge_pin_installed(); }
else if (part == "open") { color("white") base(); color("lightblue") swing(open_deg) lid(); color("green") ghosts();
    color("orange") hinge_pin_installed(); }
else if (part == "section") intersection() {
    union() { color("white") base(); color("lightblue") lid(); color("green") ghosts(); }
    translate([hinge_x[len(hinge_x) - 1], -50, -10]) cube([200, 300, Hb + 80]);
}
else if (part == "tower_section") intersection() {   // cut through the right tower and its tunnel
    union() { color("white") base(); color("lightblue") lid(); color("green") ghosts(); }
    translate([0, tw_y, -10]) cube([300, 300, Hb + 80]);
}
else if (part == "mast_print") mast_print();
// the mast alone as installed, back wall outer face at y = 0 (the mount's dead-load cross-check)
else if (part == "mast_installed") translate([0, -Do, 0]) mast_assembly();
else if (part == "mast_assembly") {
    color("white") base();
    color("lightblue") lid();
    color("orange") mast_assembly();
}
else if (part == "probe_mast_saddle_clear") intersection() {
    mast_mounted_envelope(dock_flat_floor);
    // The recessed saddle seats intentionally touch the arms at Z=0.
    translate([0, 0, dock_flat_floor ? -0.01 : 0]) saddle(Do);
}
else if (part == "probe_flush_saddle_arm_seats") difference() {
    translate([0, Do, 0]) for (a = sd_arms)
        sd_box(a[0], a[1], -sd_arm_len, sd_front, 0.01, 0.1);
    base(flat_floor = true);
}
else if (part == "probe_mast_ports_clear")
    intersection() { mast_mounted_envelope(dock_flat_floor); ghost_ports(); }
else if (part == "probe_mast_lid_clear")
    intersection() { mast_mounted_envelope(dock_flat_floor); swing(mast_lid_test_angle) lid(); }
// ---- box-to-mast dock gates (box frame) ----------------------------------------------------------
// The dock's tube half against the base: seated, moved by dock_shift, with the latch turned down
// dock_deg about its root, and dragged dock_sweep forward (insertion and release paths).
else if (part == "probe_dock_vs_base") intersection() {
    base(flat_floor = dock_flat_floor);
    translate(dock_shift + [0, 0, mast_box_dock_z(dock_flat_floor)]) {
        if (dock_rail) mast_dock_rail(dock_sweep);
        if (dock_finger) mast_latch_finger(dock_deg, dock_sweep);
    }
}
// Prove each lip can catch the wider rail head, not just a side wall or the latch.
else if (part == "probe_dock_lip_hold") intersection() {
    z0 = mast_box_dock_z(dock_flat_floor);
    base(flat_floor = dock_flat_floor);
    translate([0, 0, z0 - 1]) mast_dock_rail();
    translate([mast_dock_x_mm, mast_dock_y0_mm + 2, z0])
        scale([dock_lip_side, 1, 1])
            translate([mast_dock_neck_clear_hw_mm + 0.05, 0, 0])
                cube([mast_dock_hook_mm, mast_dock_len_mm - 5, mast_dock_lip_t]);
}
// The seated tube bears on the receiver. Check the whole mast on either side of that shared face.
else if (part == "probe_underfloor_mast_vs_base") intersection() {
    base(flat_floor = true);
    translate(dock_shift + [0, 0, mast_box_dock_z(true)]) mast_assembly();
}
// The crown needs a continuous 4 mm roof over its clear length, up to the flat floor.
else if (part == "probe_underfloor_dock_roof") difference() {
    t = mast_dock_void_top_mm;
    x0 = mast_dock_x_mm - mast_dock_void_hw_mm + 0.1;
    x1 = mast_dock_x_mm + mast_dock_void_hw_mm - 0.1;
    translate([x0, 0.1, mast_box_dock_z(true) + t + 0.01])
        cube([x1 - x0, mast_dock_end_y_mm - 0.2, mast_dock_roof_t_mm - 0.02]);
    base(flat_floor = true);
}
// Nothing of the dock inside any knuckle set's span or on the pin's path; the old lugs were.
else if (part == "probe_dock_knuckle_clear")
    intersection() { mast_dock_installed(); mast_dock_hinge_keepout(); }
else if (part == "probe_dock_knuckle_old_lugs")
    intersection() { mast_old_box_lugs(); mast_dock_hinge_keepout(); }
// Nothing of the dock (finger pressed or at rest) in the lid at mast_lid_test_angle, sampled over
// the whole 0-184 deg swing the hinge allows without the mast.
else if (part == "probe_dock_lid_clear") intersection() {
    union() { mast_dock_installed(); mast_latch_finger_swept(mast_latch_full_deg); }
    swing(mast_lid_test_angle) lid();
}
// The channel keeps 2 mm of solid between itself and the air inside the box.
else if (part == "probe_dock_roof_sealed") intersection() {
    translate([0, 0, 2]) mast_box_dock_cuts();
    difference() { rbox(-Li / 2, t_w, Li / 2, t_w + Di, r_o - t_w, t_f, Hb); base(); mast_box_dock_cuts(); }
}
// Latch finger: its free span clears the tube through its full press, its root is bonded, the
// rabbet keeps 1.8 mm under its floor over the lumen, and the rabbet floor drains to the -x face.
else if (part == "probe_dock_finger_free") intersection() {
    mast_latch_finger_swept(mast_latch_full_deg);
    mast_place(0) mast_lower_tube_piece(false);
}
else if (part == "probe_dock_finger_rooted")
    intersection() { mast_latch_root(); mast_place(0) mast_lower_tube_piece(false); }
else if (part == "probe_dock_pocket_floor") difference() {
    for (s = [[mast_latch_rabbet_y0_mm, 0, mast_latch_floor_tab_mm],
              [0, mast_latch_root_y_mm, mast_latch_floor_box_mm]])
        translate([mast_tube_x_mm - mast_tube_bore_mm / 2 + 0.05, s[0] + 0.05, s[2] - 1.9])
            cube([mast_latch_xi_mm - 0.05 - (mast_tube_x_mm - mast_tube_bore_mm / 2 + 0.05),
                  s[1] - s[0] - 0.1, 1.8]);
    mast_place(0) mast_lower_tube_piece();
}
else if (part == "probe_dock_pocket_drains") intersection() {
    mast_place(0) mast_lower_tube_piece();
    for (s = [[mast_latch_rabbet_y0_mm, 0, mast_latch_floor_tab_mm],
              [0, mast_latch_root_y_mm, mast_latch_floor_box_mm]])
        translate([mast_latch_x0_mm - 1, s[0] + 0.05, s[2] + 0.05])
            cube([mast_latch_xi_mm - 0.2 - (mast_latch_x0_mm - 1), s[1] - s[0] - 0.1, 0.45]);
}
// exports for the swept-lid gate in probe_base_station.py (box frame)
else if (part == "dock_installed") mast_dock_installed();
else if (part == "dock_lid_stop") mast_stop_horn();
else if (part == "probe_mast_joint_bolts") intersection() {
    mast_assembly();
    union() for (joint = [0:2])
        if (mast_bolt_test_joint < 0 || joint == mast_bolt_test_joint)
            mast_joint_probe_pose(joint) mast_joint_across_x(mast_bolt_test_shift)
                circle(d = mast_joint_hole_d_mm - 0.2, $fn = 64);
}
else if (part == "probe_mast_joint_cable_clear") intersection() {
    mast_assembly();
    union() for (joint = [0:2])
        mast_joint_probe_pose(joint)
            translate([0, -5, 0])
                cylinder(d = mast_cable_connector_d_mm, h = 2 * mast_joint_bolt_inset_mm,
                         center = true);
}
// The socket skins must be continuous on both faces over the former release window spans.
else if (part == "probe_mast_joint_windows_closed") difference() {
    union() for (joint = [0:2], side = [-1, 1])
        mast_joint_probe_pose(joint) mast_mirror_y(side)
            translate([-2.9, mast_tube_bore_mm / 2 + 0.1, -7])
                cube([5.8, mast_tube_wall_mm - 0.2, 14]);
    mast_assembly();
}
else if (part == "probe_mast_joint_drains_clear") intersection() {
    mast_assembly();
    union() {
        mast_place(0) mast_horizontal_drain(mast_segment_len_mm, mast_joint_drain_d_mm - 0.2);
        mast_place(1) mast_horizontal_drain(mast_extension_body_len_mm, mast_joint_drain_d_mm - 0.2);
    }
}
// All three spigots seat without interference and pull free with the bolts removed.
else if (part == "probe_mast_joints_seated_clear") union() {
    intersection() {
        translate([0, 0, mast_segment_len_mm + mast_joint_test_gap])
            mast_horizontal_extension_piece();
        mast_lower_tube_piece();
    }
    intersection() {
        translate([0, 0, mast_extension_body_len_mm + mast_joint_test_gap]) mast_elbow90();
        mast_horizontal_extension_piece();
    }
    intersection() {
        mast_place(3) mast_elbow90();
        translate([0, 0, mast_joint_test_gap]) mast_place(2) mast_riser_piece();
    }
}
// The elbow stays inside the riser footprint for 1.5 mm below its outlet seat face (elbow frame).
else if (part == "probe_mast_riser_drip_seat") intersection() {
    mast_elbow90();
    translate([0, mast_elbow_shoulder[1] - 1.5, mast_elbow_shoulder[2]]) difference() {
        translate([-40, 0, -40]) cube([80, 1.55, 80]);
        translate([-mast_tube_w_mm / 2 + 0.05, -1, -mast_tube_w_mm / 2 + 0.05])
            cube([mast_tube_w_mm - 0.1, 4, mast_tube_w_mm - 0.1]);
    }
}
// Hat gates, riser frame: the plate covers the whole riser from above; the skirt and duct keep
// >= 2 mm off the riser walls; the plate is the seat; the tabs catch after a 0.2 mm lift and
// need their deflection to pass the bumps; the largest duct-sized cable clears every part.
else if (part == "probe_mast_hat_sky_closed") difference() {
    translate([-mast_tube_w_mm / 2, -mast_tube_w_mm / 2, 0]) cube([mast_tube_w_mm, mast_tube_w_mm, 1]);
    linear_extrude(height = 3, center = true) projection() mast_top_hat();
}
else if (part == "probe_mast_hat_skirt_gap") intersection() {
    mast_top_hat();
    difference() {
        translate([-mast_tube_w_mm / 2 - 2, -mast_tube_w_mm / 2 - 2, mast_segment_len_mm - 40])
            cube([mast_tube_w_mm + 4, mast_tube_w_mm + 4, 40 - 0.01]);
        translate([-mast_tube_bore_mm / 2, -mast_tube_bore_mm / 2, mast_segment_len_mm - 41])
            cube([mast_tube_bore_mm, mast_tube_bore_mm, 42]);
    }
}
else if (part == "probe_mast_hat_seated_clear")
    intersection() { mast_top_hat(); translate([0, 0, -0.05]) mast_riser_piece(); }
else if (part == "probe_mast_hat_seated_contact")
    intersection() { mast_top_hat(); translate([0, 0, 0.1]) mast_riser_piece(); }
else if (part == "probe_mast_hat_hold")
    intersection() { translate([0, 0, 0.5]) mast_top_hat(); mast_riser_piece(); }
else if (part == "probe_mast_hat_insert_clear") intersection() {
    for (s = [-1, 1]) hull() {
        mast_hat_tab_bar(s, mast_hat_tab_defl_mm);
        mast_hat_tab_bar(s, mast_hat_tab_defl_mm, 12);
    }
    mast_riser_piece();
}
else if (part == "probe_mast_hat_insert_needs_flex") intersection() {
    for (s = [-1, 1]) hull() { mast_hat_tab_bar(s); mast_hat_tab_bar(s, 0, 12); }
    mast_riser_piece();
}
else if (part == "probe_mast_hat_cable_path")
    intersection() { mast_hat_cable_envelope(); union() { mast_riser_piece(); mast_top_hat(); } }
// views: the hat and riser top cut at y = 0
else if (part == "mast_hat_section") intersection() {
    union() { color("orange") mast_riser_piece(); color("lightblue") mast_top_hat(); }
    translate([-60, 0, mast_segment_len_mm - 50]) cube([120, 60, 70]);
}
// the box's front-left corner with the mast docked, from front-left-below; the same cut through
// the rail 30 mm behind the front face, seen from the front
else if (part == "mast_dock_view") intersection() {
    union() { color("white") base(); color("lightblue") lid(); color("orange") mast_place(0) mast_lower_tube_piece(); }
    translate([-112, -60, -55]) cube([80, 110, 110]);
}
else if (part == "mast_dock_section") intersection() {
    union() { color("white") base(); color("lightblue") lid(); color("orange") mast_place(0) mast_lower_tube_piece(); }
    translate([-112, 30, -55]) cube([80, 60, 110]);
}
else if (part == "ghosts") ghosts();
else if (part == "fit_plate_no_pad") fit_plate_no_pad();
else if (part == "bore_gauge") bore_gauge();
// probes: an empty result is the pass for *_clear; a solid is the pass for *_contact / *_latch
else if (part == "probe_closed_clear") intersection() { base(); translate([0, 0, 0.01]) lid(); }
else if (part == "probe_closed_contact") intersection() { base(); translate([0, 0, -0.1]) lid(); }
else if (part == "probe_latch") intersection() { base(); translate([0, 0, latch_play + 0.05]) lid(); }
// At rest the tab occupies the side-edge plane. Its separate relief gauge detects a fused spring.
else if (part == "probe_clip_edge_gap") difference() {
    union() for (s = [-1, 1]) mirror([s < 0 ? 1 : 0, 0, 0])
        translate([Lo / 2 + so - 0.04, clip_y - st_w / 2 + 0.1, z_sb + 0.1])
            cube([0.08, st_w - 0.2, drop + t_l - 0.2]);
    lid();
}
else if (part == "probe_clip_relief_open") intersection() {
    lid();
    union() for (s = [-1, 1]) mirror([s < 0 ? 1 : 0, 0, 0])
        translate([Lo / 2 + st_recess_x + 0.05, clip_y - st_w / 2 + 0.1, z_sb + 0.1])
            cube([st_relief - 0.1, st_w - 0.2, drop + t_l - 0.2]);
}
// views of the 2026-11-23 changes
else if (part == "back_section") intersection() {     // side cut through the relieved back skirt
    union() { color("white") base(); color("lightblue") lid(); color("orange") saddle(Do); }
    translate([2, Do - 30, -20]) cube([300, 80, Hb + 80]);   // just off the centre web: through the lug
}
else if (part == "clip_section") intersection() {     // cut across a clip, seen from the back
    union() { color("white") base(); color("lightblue") lid(); }
    translate([0, -50, -10]) cube([300, 50 + clip_y, Hb + 80]);
}
else if (part == "mounted") { color("white") base(); color("lightblue") lid(); color("orange") saddle(Do); }
else if (part == "round_mounted") {   // the round-pole base on its pole
    color("white") base(true, round_pole_in); color("lightblue") lid();
    translate([0, Do, rj_z0()]) {
        color("SteelBlue") jaw(round_pole_in, false);
        color("Orange") placed_keys(round_pole_in);
        color("gray", 0.5) translate([0, pole_axis_y(round_pole_in), -120])
            cylinder(r = round_pole_radius(round_pole_in), h = 380, $fn = 96);
    }
}
// Round-pole base probes. The lid closes on its rim clear of the jaw (it opens clear of it too:
// probe_lid_swing_back_clear); the rear jaw, both keys' paths from fully above the jaws down to
// seated, and the pole miss the box, the lid and the rear posts' antennas; inside, the box is the
// flat-floor base's.
else if (part == "probe_round_closed_clear") intersection() {
    base(true, round_pole_in); translate([0, 0, 0.01]) lid();
}
else if (part == "probe_round_closed_contact") intersection() {
    base(true, round_pole_in); translate([0, 0, -0.1]) lid();
}
else if (part == "probe_round_clamp_clear") intersection() {
    translate([0, Do, rj_z0()]) {
        jaw(round_pole_in, false);
        for (s = [-1, 1]) scale([s, 1, 1]) translate([rj_key[0][0], rj_key[1][0], rj_key[2][0]])
            cube([rj_key[0][1] - rj_key[0][0], rj_key[1][1] - rj_key[1][0], rj_key[2][1] - rj_key[2][0]]);
        translate([0, pole_axis_y(round_pole_in), -300])
            cylinder(r = round_pole_radius(round_pole_in), h = 800, $fn = 96);
    }
    union() { base(true, round_pole_in, jaw = false); lid(); rear_antennas(); }
}
else if (part == "probe_round_inside_added") difference() {
    intersection() { base(true, round_pole_in); rj_inside(); }
    base(true);
}
else if (part == "probe_round_inside_removed") difference() {
    intersection() { base(true); rj_inside(); }
    base(true, round_pole_in);
}
// mount interface (probe_base_station.py): the hanger on a stub of the back wall and floor
else if (part == "hanger_stub") hanger_stub();
else if (part == "probe_mount") intersection() {      // mount_shift: the box moved off its seat
    translate(mount_shift) hanger_stub();
    saddle(Do, leaf = mount_leaf);
}
else if (part == "saddle_at_box") saddle(Do);
else if (part == "saddle_noleaf_at_box") saddle(Do, leaf = false);
else if (part == "probe_ghosts_clear") intersection() { ghosts(); union() { base(); lid(); } }
else if (part == "probe_ghost_pairs_clear") union() {
    intersection() { ghost_opi(); ghost_zero(); }
    intersection() { ghost_opi(); ghost_ports(); }
    intersection() { ghost_zero(); ghost_ports(); }
}
// Cable and finger room (owner 2026-12-15): clear of the box, the lid, the ports and the other board.
else if (part == "probe_keepouts_clear") union() {
    intersection() { keepouts(); union() { base(); lid(); ghost_ports(); } }
    intersection() { opi_keepout(); union() { ghost_zero(); zero_keepout(); } }
    intersection() { zero_keepout(); ghost_opi(); }
}
// The same on the flat-floor base, the boards on the no-pad plate (the Zero and HAT fp_t higher).
else if (part == "probe_plate_ghosts_clear") union() {
    intersection() {
        union() { ghosts(fp_t); keepouts(fp_t); }
        union() { base(true); lid(); translate([0, 0, t_f + 0.01]) fit_plate_no_pad(); }
    }
    intersection() { ghost_opi(); ghost_zero(fp_t); }
    intersection() { opi_keepout(); union() { ghost_zero(fp_t); zero_keepout(fp_t); } }
    intersection() { zero_keepout(fp_t); ghost_opi(); }
}
// ---- power box gates (flat-floor base with the hanger, or the round-pole base: pb_pole; box frame)
// Seated (pb_lift 0.05: clear; -0.05: it bears on the seat flanks), pulled forward (the gate holds
// it) or pushed back (the slots' closed ends stop it).
else if (part == "probe_power_box") intersection() { pb_probe_base(); power_box(pb_lift, pb_dy); }
// The whole slide from seated to clear of the box front, lifted pb_lift: each rail, and the body.
else if (part == "probe_power_box_path") intersection() {
    pb_probe_base();
    union() {
        for (i = [0, 1]) hull() for (dy = [0, -pb_y1 - 1]) power_box_rail(i, pb_lift, dy);
        hull() for (dy = [0, -pb_y1 - 1]) translate([0, dy, pb_lift]) power_box_body();
    }
}
else if (part == "probe_power_box_mast_clear")
    intersection() { power_box(); translate([0, 0, mast_box_dock_z(true)]) mast_assembly(); }
else if (part == "probe_power_contents_clear") intersection() {
    power_contents();
    union() { power_box(); translate([0, 0, 0.01]) cord_keeper_installed(); pb_probe_base(); }
}
// The keeper in its hole: clear; moved 1 mm sideways its spigot bears on the hole's edge.
else if (part == "probe_cord_keeper")
    intersection() { power_box(); translate([0, 0, 0.01]) cord_keeper_installed(pb_keep_dx); }
// The no-pad plate in the flat-floor base, seated beside the fitted floor jack and gland (moved by
// fp_shift for the registration contacts); and its whole footprint swept from the floor to above
// the rim: the straight drop in.
else if (part == "probe_fit_plate_no_pad") intersection() {
    translate([fp_shift[0], fp_shift[1], t_f + 0.01]) fit_plate_no_pad();
    union() { base(true); ghost_ports(); }
}
else if (part == "probe_fit_plate_no_pad_drop_clear") intersection() {
    translate([0, 0, t_f + 0.01]) linear_extrude(Hb + 1 - t_f) projection() fit_plate_no_pad();
    base(true);
}
// ---- antenna post gates (owner 2026-12-21: every post on the print bed) -------------------------
// post_probe_base picks the base: 0 the standard base (or the coupon's), 1 the flat-floor base with
// the hanger, 2 the round-pole base. Its bed: z = 0, or the flat-floor slab's underside.
// Each post's and bridge's footprint, less the open shaft, in its first 0.2 mm above the bed: none
// of it may be missing from the base (posts_to_bed = false: the flat-floor bases' 11.5 mm gap).
else if (part == "probe_posts_on_bed") difference() {
    post_footprints(mast_box_dock_z(post_probe_base > 0) + 0.05, 0.2);
    post_probe_base();
}
// A column the jack's hex passes (10.8 mm round), from below the bed to post_shaft_gap under each
// post's panel, meets nothing: the shaft is open from the bed to the panel (post_shaft_gap < 0 runs
// it into the panel: the negative control).
else if (part == "probe_post_shafts_open") intersection() {
    post_probe_base();
    for (p = concat([for (s = tw_sides) [s * tw_jx, tw_y]],
                    [for (x = rear_posts(post_probe_base == 2)) [x, rear_jack_y]]))
        translate([p[0], p[1], mast_box_dock_z(post_probe_base > 0) - 1])
            cylinder(d = 10.8, $fn = 48, h = tw_panel_z - sma_land - post_shaft_gap
                                              - mast_box_dock_z(post_probe_base > 0) + 1);
}
// The round-pole base's post jacks, nuts and antenna bases (the middle post's through the jaw) and
// its floor ports clear the base and the lid.
else if (part == "probe_round_jacks_clear")
    intersection() { ghost_ports(rear_posts_round); union() { base(true, round_pole_in); lid(); } }
// The lid opening from a quarter degree to 60 deg clears all of the base behind the back wall's
// outer face: the rear posts, their bridges, the hanger or the jaw. The back skirt is above the
// hinge axis, so opening lifts it and moves it forward; the first degree, where it is still low,
// is sampled finely (the jaw without its skirt cut is still hit at 0.25 deg: negative control).
else if (part == "probe_lid_swing_back_clear") intersection() {
    post_probe_base();
    translate([-500, Do + 0.01, -100]) cube([1000, 300, 400]);
    for (a = [0.25, 0.5, 1, 2, 3, 4, 6, 10, 20, 40, 60]) swing(a) lid();
}
// ---- hinge pin gates ----------------------------------------------------------------------------
// The installed pin clears every knuckle; pulled out 1 mm its barb catches the last base knuckle,
// pushed in 1 mm its head lands on the first.
else if (part == "probe_hinge_pin_clear") intersection() { hinge_pin_installed(); union() { base(); lid(); } }
else if (part == "probe_hinge_pin_hold_1mm") intersection() { hinge_pin_installed(-1); base(); }
else if (part == "probe_hinge_pin_seat_1mm") intersection() { hinge_pin_installed(1); base(); }
// A misspelled or renamed part must fail loudly, never render empty and pass as "clear".
else assert(false, str("Unknown part: ", part));
