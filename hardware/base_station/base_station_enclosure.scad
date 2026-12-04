// Porch base-station enclosure: RTK base (Orange Pi 4 Pro + LC29H(BS) HAT + M.2 HaLow card) and
// HaLow AP (Raspberry Pi Zero 2 W + HaLow HAT). Owner request 2026-11-09: a full, print-in-place,
// weatherproof enclosure; two ports for the two HaLow antennas; a weatherproof port for the RTK
// antenna cable; "mounted on my porch".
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
// part = "print" | "closed" | "open" | "section" | "fit_plate" | "mast_print" | "mast_assembly"
//        | "base" | "lid" | "ghosts" | probe_* (see the bottom; run by probe_base_station.py)
part = "print";
open_deg = 110;              // "open" view
mast_lid_test_angle = 0;    // probe_mast_lid_clear: sampled lid angle in degrees
// probe_dock_vs_base: what of the dock's tube half, moved how (box frame; see the probe below)
dock_rail = true;
dock_finger = true;
dock_shift = [0, 0, 0];
dock_deg = 0;               // latch finger turned down about its root
dock_sweep = 0;             // pieces dragged this far forward: an insertion or release path
mast_lever_test_deg = -1;    // probe_mast_lever_cover: -1 = closed; 0 = open (negative control)
mast_lever_swing_sign = 1;   // probe_mast_lever_swing_clear: -1 swings the wrong way (negative control)
mast_lever_test_site = -1;   // probe_mast_lever_captive: one index into mast_switch_sites
coupon = false;              // true: the 77 x 79 test box (hinge, clips, seal, lid relief, hanger)
relief = true;               // false: the as-printed constant skirt gap (probe self-test only)
clip_flex = 0;               // probe only: straps moved this far outward, as when they ride the pegs
include <mount_interface.scad>

$fn = 64;

// ---- print process ---------------------------------------------------------------------------
gap = 0.8;                   // knuckle-to-front-wall clearance; sets the hinge axis (was the PIP gap)
flank = 50;                  // overhang faces near the other body: 50 deg from horizontal (> 45)
print_volume = [400, 400, 490];   // ../mounts/hardware_77603_catalog.py USABLE_VOLUME_MM

// ---- box -------------------------------------------------------------------------------------
Li = coupon ? 70 : 190;      // interior, x
Di = coupon ? 72 : 110;      // interior, y (coupon: room for one antenna post beside a latch)
// Strengthened 2026-11-13 (owner: "strengthen the base station enclosure, especially the hinges"):
// walls 3 -> 3.5, floor 3 -> 3.5, lid plate 3 -> 4, skirt 3 -> 3.5, lid ribs 5 x 2 -> 6 x 2.5, latch
// tab 1.8 -> 2.2, and the hinge below. The base is 3 mm taller (rim 43 -> 46) so the skirt still
// covers the seam by ~10 mm where it is notched round the larger hinge knuckles.
t_w = 3.5;                   // walls
t_f = 3.5;                   // floor
r_o = 6;                     // base outer corner radius
Hb = 46;                     // base rim top (closed frame)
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
// 2026-11-27 (owner): the lid carries an antenna hood, so it prints top-up on supports and can no
// longer print in place with the base. The cone pins are gone: one printed pin runs through all
// nine knuckles (the sets are 10.4 mm apart, too close to insert a pin per set).
r_k = 7.2;                   // knuckle radius
y_a = -(r_k + gap);          // axis in front of the base front face
z_a = (Hb + t_l) / 2;        // axis height (kept from the print-in-place layout)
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
peg_zb = 12.5;               // keel height
peg_land = 8.3;              // vertical land at the peg tip: the tallest root the window allows
peg_ramp = 60;               // peg top: lead-in ramp, degrees from horizontal
latch_play = 0.7;            // 0.7 mm window underlap: more positive clip engagement
st_z0 = 1.0;                 // toe height above the base floor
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
pad_z0 = 5;                  // the pad's corbel starts here: finger room behind the tab below it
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
gland_hole_d = 16.2;         // M16 x 1.5 cable gland (locknut 22 AF inside)
gland_keep_d = 27;

// ---- boards: positions are interior (x, y) from the interior front-left corner ---------------
// ASSUMED until measured (README "Measure before printing"): Orange Pi 4 Pro 89 x 56 with the
// Raspberry Pi HAT hole pattern 58 x 49 at the header end; USB-C on the long edge opposite the
// header like a Pi 5. Mounted header-to-the-front, so its I/O edge faces the back strip.
opi_xy = [6, 5];
opi_size = [89, 56, 1.6];
opi_h = 12;                  // floor top -> PCB: the bottom M.2 card + its U.FL plug
opi_holes = [[27.5, 3.5], [85.5, 3.5], [27.5, 52.5], [85.5, 52.5]];
// Pi Zero 2 W 65 x 30 (holes 58 x 23) under a full-size HaLow HAT 65 x 56.5 (58 x 49): the HAT's
// two back holes overhang the Zero and stand on tall floor posts. Header to the front.
zero_xy = [118, 5];
zero_h = 4;
zero_pcb = 1.0;
stack = 11;                  // board-to-board on the 40-pin header (M2.5 x 11 standoffs)
zero_holes = [[3.5, 3.5], [61.5, 3.5], [3.5, 26.5], [61.5, 26.5]];
hat_post_h = zero_h + zero_pcb + stack;
hat_holes = [[3.5, 52.5], [61.5, 52.5]];
standoffs = coupon ? [] : concat(
    [for (h = opi_holes) [opi_xy[0] + h[0], opi_xy[1] + h[1], opi_h]],
    [for (h = zero_holes) [zero_xy[0] + h[0], zero_xy[1] + h[1], zero_h]],
    [for (h = hat_holes) [zero_xy[0] + h[0], zero_xy[1] + h[1], hat_post_h]]);
so_d = 6;
pilot_d = 2.2;               // M2.5 self-tapping, or a brass M2.5 standoff's male thread
function pilot_depth(h) = min(h + t_f - 1.5, 9);
// Over the mast dock channel a pilot stops 2.2 mm above the channel roof.
function over_dock(p) = !coupon && ib(p)[0] > mast_dock_pad_x0_mm && ib(p)[0] < mast_dock_pad_x1_mm
    && ib(p)[1] < mast_dock_pad_y1_mm;
function pilot_depth_at(p) = over_dock(p) ? min(pilot_depth(p[2]), t_f + p[2] - mast_dock_pilot_floor_mm)
                                          : pilot_depth(p[2]);

// Floor ports (interior x, y): the RTK antenna jack and the power gland. The two HaLow jacks are
// in the antenna towers on the end walls (below), pointing up.
port_rtk = [50, 100];        // RTK HAT IPEX -> its kit's SMA-F pigtail
port_power = [105, 95];
sma_ports = coupon ? [] : [port_rtk];
// U.FL sockets the pigtails start from (interior x, y, z above the floor top)
ufl_opi_card = [50, 33, 5];  // ASSUMED: card under the board centre
ufl_lc29h = [62, 20, 26];
ufl_zero_card = [170, 50, 24];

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

// ---- HaLow antenna posts ----------------------------------------------------------------------
// Owner 2026-11-09: HaLow antennas "on the side with weather protection", in "an aperture to allow
// the antenna base to fit within them snugly". Owner 2026-11-13: "completely rainproof and no water
// that goes down into them will end up inside the enclosure".
// Two end-wall posts plus three rear-wall posts on the full-size enclosure.
// Each sits outside the lid skirt. The antenna base sits in a snug bore in the
// post top; its SMA jack points up through a 2.5 mm panel at the bore floor, held by its nut (and an
// O-ring) there; a weep hole drains the bore floor out through the outer wall.
// The post below the panel is NOT part of the box: it is a shaft open at the bottom, so water that
// gets past the jack falls straight out. The pigtail reaches the box through a slot that climbs
// 45 deg from the shaft to the box, starting above the end of the jack's heat-shrink, so the cable
// hangs in a drip loop below the slot and the slot itself rises 13 mm: water cannot run up it.
// The slot is in the dry zone; seal the cable in it with RTV for insects and damp air only.
// With the box mounted floor-down (as designed), no water path into the box exists.
tw_gap = 1.9;                // the 2.8 mm straps pass 1.5 mm (axial play + 0.7) inside the antennas
tw_wall = 3;
tw_cav = 14;                 // shaft: jack hex 9.3 and heat-shrink; the jack goes in from below
tw_ch = 1.5;                 // 45 deg chamfer round the top
// Owner, 2026-11-13: "the antenna ports must be the size of the largest hole on the gauge", the
// gauge's 14.2 mm bore (its holes were 12.8-14.2 around the old 13.4). The base is taken as that
// bore less ant_fit; the listings gave 13.
ant_base_d = 13.8;           // antenna base, widest: bore 14.2 = 13.8 + ant_fit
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
// Keep the full rear saddle installation path open; one post fits on its right. The post that
// stood at x = 56, beside x = 81, moved to the lid (owner 2026-11-27).
rear_post_x = coupon ? [] : [-72, 81];
rear_post_inner_x = sd_w / 2 + 1 + tw_gus; // the post's root gussets clear the saddle by >= 1 mm
rear_post_outer_x = Lo / 2 - r_o;
rear_post_offset = max(0, so_b + hinge_play + 0.5 - (tw_x0 - Lo / 2));
rear_post_cable_slope = atan2(cab_rise, cab_run + rear_post_offset);
for (x = rear_post_x)
    assert(abs(x) - tw_w >= rear_post_inner_x && abs(x) + tw_w <= rear_post_outer_x,
           "rear antenna post outside clear rear-wall span");
for (i = [1:1:len(rear_post_x)-1])
    assert(rear_post_x[i] - rear_post_x[i-1] > 2 * tw_w, "rear antenna post shafts overlap");
jack_above = sma_thread - 0.5 - sma_land; // jack thread above the panel (O-ring, nut, antenna nut)
// Clips sit midway between the antenna post's bridge block and the back corner radius.
clip_y = (tw_y + tw_w + tw_gus + Do - r_o) / 2;

// Pigtail routes: [U.FL, slot end inside the box, cable length]; interior x, y and z above the floor
// top. A post route adds the slot, the drip loop and the jack's rigid hex + heat-shrink.
// HaLow A's estimate needs a 200 mm pigtail (the antenna pack's are 150 mm).
pig_a_len = 200;
links = [
    [ufl_opi_card, [Li / 2 - cab_x_box, tw_y - t_w, cab_z_box - t_f], pig_a_len, "post"],  // HaLow A
    [ufl_zero_card, [Li / 2 + cab_x_box, tw_y - t_w, cab_z_box - t_f], 150, "post"],       // HaLow B
    [ufl_lc29h, [port_rtk[0], port_rtk[1], sma_hex_t + sma_shrink_len], 170, "floor"]];    // RTK
function route(a, b, kind) = abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2])
    + sma_hex_t + sma_shrink_len
    + (kind == "post" ? cab_run / cos(cab_slope) + (cab_z_shaft - tw_hs_bot) + 10 : 0);

// ---- lid antenna port (owner 2026-11-27) --------------------------------------------------------
// The hinge-side hood is centered on the lid. Its bore has a raised SMA sealing land and
// separate overflow drains. The chamber below it is a wet zone: its floor slopes outside.
// The only passage from that chamber into the enclosure is a raised, keyed potting well.
// Install the panel O-ring and fill the well around the cable; the open print is not a seal.
// The pigtail moves with the lid: the pipe's inner mouth is 29 mm from the hinge axis (52.6 mm of
// travel at the 130 deg mast stop, ~58 mm fully open), so leave ~65 mm slack.
lp_x = 0;
lp_pipe_d = 6;               // pipe bore: passes the U.FL plug (MEASURE, as the tower slot)
lp_pipe_wall = 1.6;
lp_pipe_y = 12;              // pipe axis: inside the seal line, clear of the front lid rib
lp_offset = 13;              // jack axis this far in front of the pipe axis
lp_jack_y = lp_pipe_y - lp_offset;
lp_floor_z = Hb + t_l;       // chamber floor = the lid top
lp_hs_z = lp_floor_z + 7;    // jack heat-shrink end
// Pipe lip 16 mm above the chamber floor (was 9): the drip loop rises 9 mm to it, and the front
// curtain below shades its mouth from wind-driven rain.
lp_rim_z = lp_floor_z + 16;
lp_panel_z = lp_hs_z + sma_shrink_len + sma_hex_t + 0.5 + sma_land;   // panel top = bore floor
lp_roof_z = lp_panel_z - sma_land;       // roof underside (chamber ceiling)
lp_top = lp_panel_z + ant_bore_depth;    // hood top
lp_boss = tw_cav + 2 * tw_wall;          // square boss round the bore, as the side posts
lp_wall = 2.5;
lp_in_hw = 10;               // chamber interior half-width, x
lp_back_y = lp_pipe_y + lp_pipe_d / 2 + lp_pipe_wall + 2.4;   // back wall inner face
lp_front_y = lp_jack_y - lp_boss / 2;   // boss and roof front: overhangs the hinge edge
lp_sump_z = lp_panel_z - 0.8; // drain the annulus below the flat SMA O-ring land
lp_weep_w = 4;
lp_weep_drop = 0.4;           // downward fall through each of the three radial outlets
lp_spill_y = lp_front_y + 0.2;
lp_tray_rise = 2.4;           // back-to-front fall across the chamber floor
function lp_tray_z(y) = lp_floor_z + lp_tray_rise * (y - lp_spill_y) / (lp_back_y - lp_spill_y);
lp_pot_d = 8.4;               // sealant well; retain the smaller U.FL passage below it
lp_pot_od = 12;
lp_pot_depth = 6;
lp_pot_key_h = 1;             // rim narrows by 0.4 mm per side to retain the cured sealant
lp_pot_throat = 7.6;
lp_pot_filled = true;         // seal bypass probe only; no sealant in the exported print
// Front curtain (was a 3 mm drip lip): hangs from the roof's front edge to 3.5 mm above the pipe
// lip. Rain moving downward through the front opening at up to 75 deg from vertical then meets
// the pipe's outside wall below its mouth; the 19.5 mm opening under it drains the floor and lets
// the jack in.
lp_curtain_z = lp_rim_z + 3.5;
lp_curtain_t = 2;
lp_curtain = true;           // false: the old 3 mm drip lip (wind-gate self-test only)
// Wind-driven rain directions for the wind gate, [x, y] travel per mm of fall: from the front at
// 45, 60 and 75 deg from vertical, and from either front corner at 60 deg.
lp_rain = [[0, tan(45)], [0, tan(60)], [0, tan(75)],
           [tan(60) * sin(30), tan(60) * cos(30)], [-tan(60) * sin(30), tan(60) * cos(30)]];
lp_cable_d = 2.5;            // pigtail envelope for the cable-path gate (RG178 is 1.8)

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
// lid antenna port: drip loop, seal line, ribs, jack and pipe room, mast carrier
assert(lp_hs_z - lp_tray_z(lp_jack_y) >= 6 && lp_rim_z >= lp_hs_z + 1.5,
       "lid port: no drip loop below the pipe lip");
// front curtain: shades the pipe mouth from rain at 75 deg from vertical; leaves the jack's way in
assert(lp_curtain_z <= lp_rim_z + (lp_pipe_y - lp_pot_od / 2
       - (lp_front_y + lp_curtain_t)) / tan(75)
       && lp_curtain_z - lp_tray_z(lp_front_y + lp_curtain_t) >= 18
       && lp_curtain_z <= lp_roof_z - 3, "lid port: rain shade or jack access too small");
assert(lp_rim_z + lp_cable_d + 1 <= lp_roof_z - 5, "lid port pipe lip leaves no room for the cable");
assert(lp_pipe_y - lp_pipe_d / 2 >= rim_w + 1 && lp_pipe_y + lp_pipe_d / 2 <= rib_y0 - 0.5,
       "lid port pipe on the seal line or on the front lid rib");
assert(lp_offset >= sma_hex_d / cos(30) / 2 + lp_pipe_d / 2 + lp_pipe_wall + 2
       && lp_in_hw >= sma_hex_d / cos(30) / 2 + 3, "lid port chamber too tight round the jack");
assert(lp_pot_d > lp_pot_throat && lp_pot_throat > lp_pipe_d
       && (lp_pot_od - lp_pot_d) / 2 >= 1.6 && lp_back_y - lp_pipe_y - lp_pot_od / 2 >= 1
       && lp_rim_z - lp_pot_depth > lp_tray_z(lp_pipe_y) + 2,
       "lid port: keyed well too thin, obstructed, or too low");
assert(lp_sump_z - lp_weep_drop - lp_roof_z >= 1.2 && lp_weep_w >= 3
       && lp_spill_y < -so && lp_tray_z(-so) > lp_floor_z,
       "lid port: weak sump or tray does not drain off the lid");
assert(lp_x - lp_in_hw - lp_wall > mast_dock_pad_x1_mm + 1, "lid port hood would meet the mast dock");
for (x = hinge_x) assert(abs(x) + set_half <= Lo / 2 - r_o, "hinge set runs onto the corner radius");
assert(notch_cover >= 9.5, "skirt covers the seam by under 9.5 mm where notched round the knuckles");
assert(lp_back_y + lp_wall < Do - rim_w, "lid port hood runs past the box");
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
lid_print_z = lp_top - lid_low;
assert(max(Hb, tw_top) <= print_volume[2] && lid_print_z <= print_volume[2]
       && hp_len <= print_volume[0] && Lo + 2 * so <= print_volume[0], "a print exceeds the printer");
echo(str("BOX outer ", Lo, " x ", Do, " x ", Hb + t_l, "; lid ", Lo + 2 * so, " x ", Do + 2 * so,
         "; with towers ", 2 * tw_out, " wide; lid prints top-up on supports, ", lid_print_z,
         " mm tall; hinge pin ", hp_len, " mm; HaLow antennas ", 2 * tw_jx, " mm apart"));
echo(str("LID PORT jack at y=", lp_jack_y, ", panel z=", lp_panel_z, ", hood top ", lp_top,
         " (", lp_top - lp_floor_z, " above the lid); heat-shrink end z=", lp_hs_z, ", pipe lip z=",
         lp_rim_z, " (", lp_rim_z - lp_floor_z, " above the floor), pipe bore ", lp_pipe_d, " at y=",
         lp_pipe_y, "; keyed seal well ", lp_pot_d, " x ", lp_pot_depth, "; three ", lp_weep_w,
         " mm weeps; tray fall ", lp_tray_rise, " mm; front curtain down to z=", lp_curtain_z));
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
// Mount, box half: floor-tied rear wall backing, hanger plate and latch lug.
module hanger() {
    v1 = Do + hg_off + hg_t;
    tie_cap_t = 2;
    translate([-hg_w / 2, Do + hg_off, 0]) cube([hg_w, hg_t, hg_h + tie_cap_t]);
    // Spread the web roots into the box floor. Keep the floor gland's
    // locknut and tool envelope clear without changing the outer wall.
    backer_extra = 3;
    backer_w = hg_w + 8;
    difference() {
        translate([-backer_w / 2, Do - t_w - backer_extra, 0])
            cube([backer_w, t_w - 0.2 + backer_extra, hg_h + tie_cap_t]);
        if (!coupon)
            at_i(port_power, t_f - 0.02)
                cylinder(d = gland_keep_d, h = hg_h + tie_cap_t, $fn = 48);
    }
    // Tie the webs together above the 20 mm tongue tips. Opposing 45°
    // ramps grow off the rear wall and plate, closing the 6 mm span.
    along_x(-hg_w / 2, hg_w) {
        polygon([[Do - 0.3, hg_h - hg_off / 2 - 0.2],
                 [Do, hg_h - hg_off / 2 - 0.2],
                 [Do + hg_off / 2 + 0.2, hg_h], [Do - 0.3, hg_h]]);
        polygon([[Do + hg_off, hg_h - hg_off / 2 - 0.2],
                 [Do + hg_off + 0.3, hg_h - hg_off / 2 - 0.2],
                 [Do + hg_off + 0.3, hg_h], [Do + hg_off / 2 - 0.2, hg_h]]);
    }
    translate([-hg_w / 2, Do - 0.3, hg_h - 0.05])
        cube([hg_w, hg_off + 0.6, tie_cap_t + 0.05]);
    for (x = [-hg_w / 2, -hg_web / 2, hg_w / 2 - hg_web])
        translate([x, Do - 0.5, 0]) cube([hg_web, hg_off + 0.51, hg_h]);
    along_x(-lug_w / 2, lug_w) polygon([[v1 - 0.01, 0], [v1 + lug_p, lug_p * tan(lug_lead)],
        [v1 + lug_p, lug_h], [v1 - 0.01, lug_h]]);
}
module rear_post_pose(x) {
    translate([x + tw_y, Do - Lo / 2 + rear_post_offset, 0])
        rotate([0, 0, 90]) children();
}
module tower_solid(s, rear_offset = 0) mirror([s < 0 ? 1 : 0, 0, 0]) {
    translate([tw_x0, tw_y - tw_w, 0]) cube([tw_out - tw_x0, 2 * tw_w, tw_top - tw_ch]);
    hull() {   // chamfered top: rain runs off
        translate([tw_x0, tw_y - tw_w, tw_top - tw_ch - 0.01]) cube([tw_out - tw_x0, 2 * tw_w, 0.01]);
        translate([tw_x0 + tw_ch, tw_y - tw_w + tw_ch, tw_top - 0.01])
            cube([tw_out - tw_x0 - 2 * tw_ch, 2 * tw_w - 2 * tw_ch, 0.01]);
    }
    // bridge block to the end wall, under the lid skirt, wider than the post
    translate([Lo / 2 - 0.5 - rear_offset, tw_y - tw_w - tw_gus, 0])
        cube([tw_out - Lo / 2 + 0.5 + rear_offset, 2 * (tw_w + tw_gus), tw_neck_z]);
    // 45 deg root gussets on the post's front and back faces, standing on the bridge
    for (m = [0, 1]) translate([0, 2 * tw_y * m, 0]) mirror([0, m, 0])   // reflect about y = tw_y
        multmatrix([[0, 0, 1, tw_x0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]])   // (y, z) 2D, along x
            linear_extrude(tw_out - tw_x0) polygon([[tw_y + tw_w - 0.01, tw_neck_z - 0.01],
                [tw_y + tw_w + tw_gus, tw_neck_z - 0.01], [tw_y + tw_w - 0.01, tw_neck_z + tw_gus]]);
}
module tower_void(s, rear_offset = 0) mirror([s < 0 ? 1 : 0, 0, 0]) {
    c = tw_cav / 2;
    // drained shaft, open at the bottom: the jack goes in from below, water falls out
    translate([tw_x0 + tw_wall, tw_y - c, -1]) cube([tw_cav, tw_cav, tw_panel_z - sma_land + 1]);
    translate([tw_jx, tw_y, tw_panel_z - sma_land - 1]) linear_extrude(sma_land + 2) sma_hole_2d();
    translate([tw_jx, tw_y, tw_panel_z]) cylinder(d = ant_bore_d, h = ant_bore_depth + 1, $fn = 96);
    translate([tw_jx, tw_y, tw_panel_z + tw_drain_d / 2]) rotate([0, 90, 0])   // weep, outward
        cylinder(d = tw_drain_d, h = tw_out - tw_jx + 1, $fn = 24);
    // Keep the same vertical rise at rear posts while reaching the rear wall.
    slope = rear_offset > 0 ? rear_post_cable_slope : cab_slope;
    e = 1.5;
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
module base() {
    difference() {
        union() {
            difference() {
                rbox(-Lo / 2, 0, Lo / 2, Do, r_o, 0, Hb);
                rbox(-Li / 2, t_w, Li / 2, t_w + Di, r_o - t_w, t_f, Hb + 1);
            }
            rim_flange();
            for (x = hinge_x) base_hinge(x);
            for (s = [-1, 1]) clip_pad(s);
            for (s = tw_sides) tower_solid(s);
            for (x = rear_post_x) intersection() {
                rear_post_pose(x) tower_solid(1, rear_post_offset);
                // Trim only the bridge wings; leave the full post and shaft.
                translate([x < 0 ? -rear_post_outer_x : rear_post_inner_x, Do - 1, 0])
                    cube([rear_post_outer_x - rear_post_inner_x,
                          tw_out - Lo / 2 + rear_post_offset + 2, tw_top + 1]);
            }
            hanger();
            mast_box_dock_pad();
            for (p = standoffs)
                translate([ib(p)[0], ib(p)[1], t_f - 0.01]) cylinder(d = so_d, h = p[2] + 0.01, $fn = 32);
        }
        cord_groove();
        for (s = tw_sides) tower_void(s);
        for (x = rear_post_x) rear_post_pose(x) tower_void(1, rear_post_offset);
        for (p = standoffs) translate([ib(p)[0], ib(p)[1], t_f + p[2] - pilot_depth_at(p)])
            cylinder(d = pilot_d, h = pilot_depth_at(p) + 1, $fn = 24);
        mast_box_dock_cuts();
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
            lid_port_solid();
        }
        for (xc = hinge_x) {
            s = base_segs(xc);
            along_x(xc - kl_len / 2 - 1, kl_len + 2) hinge_bore_2d();
            // clear the base knuckles over their whole swing
            for (k = s) translate([k[0] - g_ax, y_a, z_a]) rotate([0, 90, 0])
                cylinder(r = R_n, h = k[1] - k[0] + 2 * g_ax - 0.01);
        }
        lid_port_void();
    }
}

// Pin bore in the (y, z) plane, teardrop roof up: base and lid both print in their installed pose.
module hinge_bore_2d() translate([y_a, z_a]) hull() {
    circle(d = hp_bore, $fn = 48);
    translate([0, hp_bore / 2 * sqrt(2)]) square(0.02, center = true);
}

// The wet chamber drains forward under the curtain. Only the potted passage pierces the deck.
module lid_port_solid() {
    x0 = lp_x - lp_in_hw - lp_wall;
    w = 2 * (lp_in_hw + lp_wall);
    yl = lp_back_y + lp_wall - lp_front_y;
    hw = lp_roof_z - lp_floor_z + 0.02;
    translate([x0, lp_front_y, lp_roof_z]) cube([w, yl, sma_land]);                     // roof
    for (x = [x0, lp_x + lp_in_hw]) translate([x, lp_front_y, lp_floor_z - 0.01]) cube([lp_wall, yl, hw]);
    translate([x0, lp_back_y, lp_floor_z - 0.01]) cube([w, lp_wall, hw]);              // back wall
    curtain_z = lp_curtain ? lp_curtain_z : lp_roof_z - 3;                             // front curtain
    translate([x0, lp_front_y, curtain_z])
        cube([w, lp_curtain ? lp_curtain_t : 1.2, lp_roof_z - curtain_z + 0.01]);
    hull() {                                                                           // bore boss
        translate([lp_x - lp_boss / 2, lp_jack_y - lp_boss / 2, lp_roof_z])
            cube([lp_boss, lp_boss, lp_top - tw_ch - lp_roof_z]);
        translate([lp_x - lp_boss / 2 + tw_ch, lp_jack_y - lp_boss / 2 + tw_ch, lp_top - 0.01])
            cube([lp_boss - 2 * tw_ch, lp_boss - 2 * tw_ch, 0.01]);
    }
    along_x(lp_x - lp_in_hw - 0.01, 2 * lp_in_hw + 0.02) polygon([
        [lp_spill_y, lp_floor_z - 1.6], [lp_back_y + 0.01, lp_floor_z - 1.6],
        [lp_back_y + 0.01, lp_tray_z(lp_back_y + 0.01)], [lp_spill_y, lp_floor_z]]);
    neck_z = lp_rim_z - lp_pot_depth;
    pipe_od = lp_pipe_d + 2 * lp_pipe_wall;
    flare_h = (lp_pot_od - pipe_od) / 2;
    translate([lp_x, lp_pipe_y, lp_floor_z - 0.01]) rotate_extrude($fn = 48)
        polygon([[0, 0], [pipe_od / 2, 0], [pipe_od / 2, neck_z - flare_h - lp_floor_z],
            [lp_pot_od / 2, neck_z - lp_floor_z], [lp_pot_od / 2, lp_rim_z - lp_floor_z + 0.01],
            [0, lp_rim_z - lp_floor_z + 0.01]]);
}
// The shoulder under the well and tapered rim retain the sealant around the cable.
module lid_port_pot_well() {
    translate([lp_x, lp_pipe_y, lp_rim_z - lp_pot_depth]) rotate_extrude($fn = 48)
        polygon([[0, 0], [lp_pot_d / 2, 0], [lp_pot_d / 2, lp_pot_depth - lp_pot_key_h],
            [lp_pot_throat / 2, lp_pot_depth], [lp_pot_throat / 2, lp_pot_depth + 0.1],
            [0, lp_pot_depth + 0.1]]);
}
module lid_port_seal_cable() {
    translate([lp_x, lp_pipe_y, lp_rim_z - lp_pot_depth - 1])
        cylinder(d = lp_cable_d, h = lp_pot_depth + 2, $fn = 48);
}
// Show the installed elastomer in the section, never in the print.
module lid_port_potting() difference() {
    intersection() {
        lid_port_pot_well();
        translate([lp_x, lp_pipe_y, lp_rim_z - lp_pot_depth])
            cylinder(d = lp_pot_d + 1, h = lp_pot_depth, $fn = 48);
    }
    lid_port_seal_cable();
}
module lid_port_void() {
    translate([lp_x, lp_jack_y, lp_panel_z]) cylinder(d = ant_bore_d, h = ant_bore_depth + 1, $fn = 96);
    translate([lp_x, lp_jack_y, lp_roof_z - 1]) linear_extrude(sma_land + 2) sma_hole_2d();
    difference() {
        translate([lp_x, lp_jack_y, lp_sump_z]) cylinder(d = ant_bore_d, h = 1, $fn = 96);
        translate([lp_x, lp_jack_y, lp_sump_z - 0.1]) cylinder(d = sma_seat_d, h = 2, $fn = 96);
    }
    for (a = [-90, 0, 90]) {
        mouth = (a == 0 ? lp_boss / 2 : lp_in_hw + lp_wall) + 1;
        translate([lp_x, lp_jack_y, 0]) rotate([0, 0, a])
            along_x(-lp_weep_w / 2, lp_weep_w) polygon([
                [-mouth, lp_sump_z - lp_weep_drop], [-sma_seat_d / 2 - 0.1, lp_sump_z - 0.02],
                [-sma_seat_d / 2 - 0.1, lp_sump_z + 3.5], [-mouth, lp_sump_z + 3.5]]);
    }
    lid_port_pot_well();
    translate([lp_x, lp_pipe_y, Hb - 1]) cylinder(d = lp_pipe_d, h = lp_rim_z - Hb + 2, $fn = 48);
}
// The pigtail as fitted: from the heat-shrink end down into a sag, up over the pipe lip, then down
// the pipe into the box. Its low point is below the lip: the drip loop.
module lid_port_cable() {
    r = lp_cable_d / 2;
    pts = [[lp_x, lp_jack_y, lp_hs_z], [lp_x, lp_jack_y + 2, lp_floor_z + 3],
           [lp_x, lp_pipe_y - lp_pot_od / 2 - r - 0.6, lp_rim_z + r + 1],
           [lp_x, lp_pipe_y, lp_rim_z + r + 1], [lp_x, lp_pipe_y, Hb - 5]];
    for (i = [0 : len(pts) - 2]) hull() {
        translate(pts[i]) sphere(r = r, $fn = 16);
        translate(pts[i + 1]) sphere(r = r, $fn = 16);
    }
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
module ghost_opi() {
    zb = t_f + opi_h + 0.02;
    zt = zb + opi_size[2];
    at_i(opi_xy, zb) cube(opi_size);                                      // PCB
    at_i(opi_xy + [-2.5, 2], zt) cube([23.5, 52, 16]);                    // RJ45 + USB-A block
    at_i(opi_xy + [24, 0], zt + stack) cube([65, 30.5, 1.6 + 2.4]);       // LC29H(BS) pHAT
    at_i(opi_xy + [24, 17], zb - 4.5) cube([42, 22, 3.5]);                // M.2 2242 card
    at_i(opi_xy + [64, 26], zb - 4.5 - 2.5) cylinder(d = 6, h = 2.6);     // its U.FL plug
    at_i(opi_xy + [89 - 11.2 - 6.2, 56 - 1], zt) cube([12.4, 23, 6.5]);   // USB-C plug overmold
    at_i(opi_xy + [89 - 11.2, 56 + 22], zt + 3.25) rotate([-90, 0, 0]) cylinder(d = 4.5, h = 14);
}
module ghost_zero() {
    zb = t_f + zero_h + 0.02;
    zt = zb + zero_pcb;
    ht = zt + stack;
    at_i(zero_xy, zb) cube([65, 30, zero_pcb]);
    at_i(zero_xy, ht) cube([65, 56.5, 1.6]);                              // HaLow HAT
    at_i(zero_xy + [7, 20], ht + 1.6) cube([51, 30, 5.7]);                // mini-PCIe card + socket
    at_i(zero_xy + [55, 45], ht + 7.3) cylinder(d = 4, h = 2.5);          // its U.FL plug
    at_i(zero_xy + [11 - 5.25, 30 - 1], zt) cube([10.5, 19, 7]);           // micro-USB power plug
    at_i(zero_xy + [11, 30 + 18], zt + 3.5) rotate([-90, 0, 0]) cylinder(d = 4, h = 12);
}
// lid_angle swings the lid port's jack and antenna with the lid (0 = closed, for every probe).
module ghost_ports(lid_angle = 0) {
    for (p = sma_ports) at_i(p, t_f + 0.02) {
        cylinder(d = sma_hex_d, h = sma_hex_t);
        cylinder(d = sma_shrink_d, h = sma_hex_t + sma_shrink_len);
    }
    at_i(port_power, t_f + 0.02) { cylinder(d = 25.4, h = 5); cylinder(d = 16, h = 8); }
    for (p = concat([for (s = tw_sides) [s * tw_jx, tw_y, tw_panel_z]],
                    [for (x = rear_post_x) [x, Do + tw_jx - Lo / 2 + rear_post_offset, tw_panel_z]]))
        translate(p) ghost_post_jack();
    swing(lid_angle) translate([lp_x, lp_jack_y, lp_panel_z]) ghost_post_jack();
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
module ghosts(lid_angle = 0) if (!coupon) { ghost_opi(); ghost_zero(); ghost_ports(lid_angle); }

// ---- fit plate: floor footprint, standoffs and port holes, 1.6 mm thick -----------------------
fp_t = 1.6;
module fit_plate() difference() {
    union() {
        rbox(-Li / 2, t_w, Li / 2, t_w + Di, r_o - t_w, 0, fp_t);
        difference() {   // 2 mm outline lip, overlapping the plate (no shared faces)
            rbox(-Li / 2, t_w, Li / 2, t_w + Di, r_o - t_w, fp_t - 0.01, fp_t + 2);
            rbox(-Li / 2 + 2, t_w + 2, Li / 2 - 2, t_w + Di - 2, r_o - t_w, fp_t - 0.5, fp_t + 3);
        }
        for (p = standoffs) translate([ib(p)[0], ib(p)[1], fp_t - 0.01]) cylinder(d = so_d, h = p[2] + 0.01, $fn = 32);
        // the mast dock's floor pad, so the board's underside can be checked against it
        if (!coupon) translate([0, 0, fp_t - t_f]) mast_box_dock_pad();
    }
    for (p = standoffs) translate([ib(p)[0], ib(p)[1], fp_t + p[2] - 8]) cylinder(d = pilot_d, h = 9, $fn = 24);
    for (p = sma_ports) translate([ib(p)[0], ib(p)[1], -1]) linear_extrude(fp_t + 4) sma_hole_2d();
    translate([ib(port_power)[0], ib(port_power)[1], -1]) cylinder(d = gland_hole_d, h = fp_t + 4);
}

// ---- bore gauge: eight post bores 0.2 mm apart; the default (ant_bore_d) is 4th from the cut
// corner. Print it, find the bore your antenna base turns in snugly, set ant_base_d + ant_fit.
gauge_d = [for (k = [0:7]) ant_bore_d - 0.6 + 0.2 * k];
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

// ---- parts ------------------------------------------------------------------------------------
// Three prints: the base (floor down), the lid (top-up, on supports) and the hinge pin (on its flat).
if (part == "print") base();
else if (part == "lid_print") translate([0, 0, -lid_low]) lid();
else if (part == "pins_print") translate([0, 0, hp_d / 2 - hp_flat]) hinge_pin();
else if (part == "base") base();
else if (part == "lid") lid();
else if (part == "closed") { color("white") base(); color("lightblue", 0.6) lid(); color("green") ghosts();
    color("orange") hinge_pin_installed(); }
else if (part == "open") { color("white") base(); color("lightblue") swing(open_deg) lid(); color("green") ghosts(open_deg);
    color("orange") hinge_pin_installed(); }
else if (part == "section") intersection() {
    union() { color("white") base(); color("lightblue") lid(); color("green") ghosts(); }
    translate([hinge_x[len(hinge_x) - 1], -50, -10]) cube([200, 300, 100]);
}
else if (part == "tower_section") intersection() {   // cut through the right tower and its tunnel
    union() { color("white") base(); color("lightblue") lid(); color("green") ghosts(); }
    translate([0, tw_y, -10]) cube([300, 200, 100]);
}
else if (part == "mast_print") mast_print();
// the mast alone as installed, back wall outer face at y = 0 (the mount's dead-load cross-check)
else if (part == "mast_installed") translate([0, -Do, 0]) mast_assembly();
else if (part == "mast_assembly") {
    color("white") base();
    color("lightblue") lid();
    color("orange") mast_assembly();
}
else if (part == "probe_mast_saddle_clear")
    intersection() { mast_assembly(); saddle(Do); }
else if (part == "probe_mast_ports_clear")
    intersection() { mast_assembly(); ghost_ports(); }
else if (part == "probe_mast_lid_clear")
    intersection() { mast_assembly(); swing(mast_lid_test_angle) lid(); }
// ---- box-to-mast dock gates (box frame) ----------------------------------------------------------
// The dock's tube half against the base: seated, moved by dock_shift, with the latch turned down
// dock_deg about its root, and dragged dock_sweep forward (insertion and release paths).
else if (part == "probe_dock_vs_base") intersection() {
    base();
    translate(dock_shift) {
        if (dock_rail) mast_dock_rail(dock_sweep);
        if (dock_finger) mast_latch_finger(dock_deg, dock_sweep);
    }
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
// Exposed horizontal sockets have no installed-top (+y) window; the bottom window remains.
else if (part == "probe_mast_exposed_tops_closed") union() {
    difference() {
        translate([-mast_socket_window_w_mm / 2 + 0.1, mast_tube_bore_mm / 2 + 0.1,
                   mast_segment_len_mm - 8 - mast_socket_window_h_mm + 0.1])
            cube([mast_socket_window_w_mm - 0.2, mast_tube_wall_mm - 0.2, mast_socket_window_h_mm - 0.2]);
        mast_lower_tube_piece();
    }
    difference() {
        translate([-mast_socket_window_w_mm / 2 + 0.1, mast_tube_bore_mm / 2 + 0.1,
                   mast_extension_body_len_mm - 8 - mast_socket_window_h_mm + 0.1])
            cube([mast_socket_window_w_mm - 0.2, mast_tube_wall_mm - 0.2, mast_socket_window_h_mm - 0.2]);
        mast_horizontal_extension_piece();
    }
}
// Both exposed bottom windows stay open: the extension's window void is shifted onto the lower
// tube's, so the result is solid only if both voids exist.
else if (part == "probe_mast_exposed_bottom_windows_open") intersection() {
    difference() {
        translate([-mast_socket_window_w_mm / 2 + 0.1, -mast_tube_w_mm / 2 + 0.1,
                   mast_segment_len_mm - 8 - mast_socket_window_h_mm + 0.1])
            cube([mast_socket_window_w_mm - 0.2, mast_tube_wall_mm - 0.2, mast_socket_window_h_mm - 0.2]);
        mast_lower_tube_piece();
    }
    translate([0, 0, mast_segment_len_mm - mast_extension_body_len_mm]) difference() {
        translate([-mast_socket_window_w_mm / 2 + 0.1, -mast_tube_w_mm / 2 + 0.1,
                   mast_extension_body_len_mm - 8 - mast_socket_window_h_mm + 0.1])
            cube([mast_socket_window_w_mm - 0.2, mast_tube_wall_mm - 0.2, mast_socket_window_h_mm - 0.2]);
        mast_horizontal_extension_piece();
    }
}
// Single-tooth exposed joints (tube frames): seated 0.05 mm off the seam they are clear; pulled
// 1 mm the bottom tooth catches its window.
else if (part == "probe_mast_joints_seated_clear") union() {
    intersection() {
        translate([0, 0, mast_segment_len_mm + 0.05]) mast_horizontal_extension_piece();
        mast_lower_tube_piece();
    }
    intersection() {
        translate([0, 0, mast_extension_body_len_mm + 0.05]) mast_elbow90();
        mast_horizontal_extension_piece();
    }
}
else if (part == "probe_mast_extension_hold_1mm") intersection() {
    translate([0, 0, mast_segment_len_mm + 1]) mast_horizontal_extension_piece();
    mast_lower_tube_piece();
}
else if (part == "probe_mast_elbow_hold_1mm") intersection() {
    translate([0, 0, mast_extension_body_len_mm + 1]) mast_elbow90();
    mast_horizontal_extension_piece();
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
// Window levers: closed, each cover pad spans its socket window; open, each window keeps a clear
// sight line for the pen-tip release; swung open -> closed the free way they clear every host;
// slid 2.3 mm along its pin (gap + head height + 0.2), each lever meets its capture head.
else if (part == "probe_mast_lever_cover")
    difference() {
        mast_window_cover_slabs();
        mast_levers(mast_lever_test_deg < 0 ? mast_switch_closed_deg : mast_lever_test_deg);
    }
else if (part == "probe_mast_lever_open_windows")
    intersection() { mast_window_sight_prisms(); mast_levers(mast_switch_open_deg); }
else if (part == "probe_mast_lever_swing_clear")
    intersection() { mast_levers_swept(mast_lever_swing_sign); mast_hosts(); }
else if (part == "probe_mast_lever_captive") intersection() {
    mast_levers(shift_mm = mast_switch_head_gap_mm + mast_switch_head_h_mm + 0.2,
                only = mast_lever_test_site);
    mast_hosts();
}
// views: the hat and riser top cut at y = 0; the front carrier and its two docks, from below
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
else if (part == "fit_plate") fit_plate();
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
    translate([2, Do - 30, -20]) cube([300, 80, 100]);   // just off the centre web: through the lug
}
else if (part == "clip_section") intersection() {     // cut across a clip, seen from the back
    union() { color("white") base(); color("lightblue") lid(); }
    translate([0, -50, -10]) cube([300, 50 + clip_y, 100]);
}
else if (part == "mounted") { color("white") base(); color("lightblue") lid(); color("orange") saddle(Do); }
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
// ---- lid antenna port and hinge pin gates ------------------------------------------------------
// The roof covers the cable pipe's whole footprint from above: no rain falls into its mouth.
else if (part == "probe_lid_port_sky_closed") difference() {
    translate([lp_x, lp_pipe_y, 0]) cylinder(d = lp_pot_od, h = 1, $fn = 48);
    translate([0, 0, -1]) linear_extrude(3) projection() intersection() {
        lid();
        translate([-500, -500, lp_rim_z + 1]) cube([1000, 1000, 500]);
    }
}
// Wind-driven rain: along each of lp_rain (up to 75 deg from vertical from the open front, 60 from
// either front corner) lid material above the pipe lip shades the pipe's whole footprint. Sheared
// so each rain direction is vertical, then projected as in the sky gate.
else if (part == "probe_lid_port_wind_closed") for (d = lp_rain) difference() {
    translate([lp_x, lp_pipe_y, 0]) cylinder(d = lp_pot_od, h = 1, $fn = 48);
    translate([0, 0, -1]) linear_extrude(3) projection()
        multmatrix([[1, 0, d[0], -d[0] * lp_rim_z], [0, 1, d[1], -d[1] * lp_rim_z],
                    [0, 0, 1, 0], [0, 0, 0, 1]])
            intersection() {
                lid();
                translate([lp_x - 60, lp_jack_y - 80, lp_rim_z + 1]) cube([120, 160, lp_top - lp_rim_z]);
            }
}
// Two floor-level paths run beside the well and discharge beyond the lid's front edge.
else if (part == "probe_lid_port_drain_open") intersection() {
    lid();
    union() for (s = [-1, 1]) mirror([s < 0 ? 1 : 0, 0, 0])
        along_x(lp_pot_od / 2 + 0.4, lp_in_hw - lp_pot_od / 2 - 0.8) polygon([
            [lp_spill_y - 1, lp_floor_z + 0.1], [lp_back_y - 0.1, lp_tray_z(lp_back_y - 0.1) + 0.1],
            [lp_back_y - 0.1, lp_tray_z(lp_back_y - 0.1) + 1], [lp_spill_y - 1, lp_floor_z + 1]]);
}
else if (part == "probe_lid_port_bore_drains_open") intersection() {
    lid();
    union() for (a = [-90, 0, 90])
        translate([lp_x, lp_jack_y, lp_sump_z + 0.15]) rotate([0, 0, a])
            translate([-lp_weep_w / 2 + 0.3, -lp_in_hw - lp_wall - 1, 0])
                cube([lp_weep_w - 0.6, lp_in_hw + lp_wall + 1 - sma_seat_d / 2 - 0.2, 1]);
}
// Except for the cable bore, there is a solid lid deck beneath the entire wet chamber.
else if (part == "probe_lid_port_deck_bypass") difference() {
    translate([lp_x - lp_in_hw - lp_wall, -so + 0.05, Hb + 1])
        cube([2 * (lp_in_hw + lp_wall), lp_back_y + lp_wall + so - 0.05, 1]);
    lid();
    translate([lp_x, lp_pipe_y, Hb]) cylinder(d = lp_pipe_d, h = t_l, $fn = 48);
}
// Test the actual wet/dry section; omit the sealant to show the original leak path.
else if (part == "probe_lid_port_seal_bypass") difference() {
    translate([lp_x, lp_pipe_y, lp_rim_z - 3]) cylinder(d = lp_pot_od - 0.4, h = 1, $fn = 48);
    lid();
    if (lp_pot_filled) { lid_port_potting(); lid_port_seal_cable(); }
}
// U.FL plug through the shaft, socket to the SMA nut, and slim sealant nozzle through the curtain.
else if (part == "probe_lid_port_service_clear") intersection() {
    lid();
    union() {
        translate([lp_x, lp_pipe_y, Hb - 1]) cylinder(d = 4.2, h = lp_rim_z - Hb + 2, $fn = 48);
        translate([lp_x, lp_jack_y, lp_panel_z + 0.05])
            cylinder(d = 13.7, h = ant_bore_depth + 1, $fn = 96);
        translate([lp_x + 3.1, lp_front_y - 1, lp_rim_z + 1.7]) rotate([-90, 0, 0])
            cylinder(d = 1.6, h = lp_pipe_y - lp_front_y + 1, $fn = 24);
    }
}
else if (part == "probe_lid_port_cable_path") intersection() { lid_port_cable(); lid(); }
// Negative control for the drain gate: the chamber's side walls do stand round that path.
else if (part == "probe_lid_port_chamber_walls") intersection() {
    lid();
    translate([lp_x - lp_in_hw - lp_wall + 0.2, lp_jack_y, lp_floor_z + 5])
        cube([2 * (lp_in_hw + lp_wall) - 0.4, 0.5, lp_roof_z - lp_floor_z]);
}
// The installed pin clears every knuckle; pulled out 1 mm its barb catches the last base knuckle,
// pushed in 1 mm its head lands on the first.
else if (part == "probe_hinge_pin_clear") intersection() { hinge_pin_installed(); union() { base(); lid(); } }
else if (part == "probe_hinge_pin_hold_1mm") intersection() { hinge_pin_installed(-1); base(); }
else if (part == "probe_hinge_pin_seat_1mm") intersection() { hinge_pin_installed(1); base(); }
// view: the lid port cut at x = 0
else if (part == "lid_port_section") intersection() {
    union() { color("white") base(); color("lightblue") lid(); color("green") ghosts();
        color("orange") hinge_pin_installed(); color("gold") lid_port_potting(); }
    translate([lp_x, -60, -10]) cube([120, 160, 160]);
}
// A misspelled or renamed part must fail loudly, never render empty and pass as "clear".
else assert(false, str("Unknown part: ", part));
