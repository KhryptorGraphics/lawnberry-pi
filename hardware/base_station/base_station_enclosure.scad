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
// 2026-11-24: 0.6 mm hinge cone/axial gaps and stronger window-clip rails, pegs and finger tabs.
//
// part = "print" | "closed" | "open" | "section" | "fit_plate" | "mast_print" | "mast_assembly"
//        | "base" | "lid" | "ghosts" | probe_* (see the bottom; run by probe_base_station.py)
part = "print";
open_deg = 110;              // "open" view
mast_lid_test_angle = 0;    // probe_mast_lid_clear: sampled lid angle in degrees
coupon = false;              // true: the 77 x 79 test box (hinge, clips, seal, lid relief, hanger)
relief = true;               // false: the as-printed constant skirt gap (probe self-test only)
clip_flex = 0;               // probe only: straps moved this far outward, as when they ride the pegs
include <mount_interface.scad>

$fn = 64;

// ---- print process ---------------------------------------------------------------------------
gap = 0.6;                   // PIP normal gap: 0.4 mm fused on the printed hinges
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
rim_w = 6;                   // rim width from the outer face: wall 3.5 + inward flange 2.5
groove_w = 3.6;              // cord groove, centred in the rim (1.2 mm lips)
groove_d = 1.5;
cord_d = 3.0;                // SPONGE silicone/EPDM cord; solid cord needs ~10x the latch force
proud = cord_d - groove_d;   // cord above the rim before the lid lands
flange_t = groove_d + 1.6;   // rim flange under the groove floor

// ---- lid -------------------------------------------------------------------------------------
t_l = 4;                     // lid plate
// Skirt clearance = hinge radial play + 0.3 mm print tolerance. The BACK gets more: see "lid relief".
c_s = 1.35;                  // skirt clearance = hinge radial play + 0.3 mm
t_s = 3.15;                  // 0.35 mm to the added clearance: outer envelope and mounts unchanged
t_s_min = 2.5;               // back skirt wall at its thinnest (its bottom edge)
ch_s = 0.8;                  // 45 deg lead-in chamfer on the skirt's inner bottom edge
so = c_s + t_s;              // skirt outer offset from the base outer face (front and sides)
rib_h = 6;                   // lid stiffening ribs (hang into the base)
rib_t = 2.5;
rib_y0 = 16;                 // front rib edge: clears the rim's swing arc (asserted below)

// ---- hinge: three base | lid | base knuckle sets on the front edge ----------------------------
// Strengthened 2026-11-13: knuckle radius 5 -> 7, knuckles 12/14 -> 16/18 mm, cone pins 3.3 -> 5.5 mm
// base radius (2.8x the shear area, 1.7x the engagement depth), three sets instead of two, and each
// lid knuckle tied straight to the lid plate by a solid leaf instead of hanging off the skirt.
r_k = 7;                     // knuckle radius
y_a = -(r_k + gap);          // axis in front of the base front face
z_a = (Hb + t_l) / 2;        // print constraint: flipped about the axis, the lid's top lands at z = 0
z_sb = z_a + r_k + 0.5;      // skirt bottom: just above the knuckles
drop = Hb - z_sb;            // skirt depth below the seam
kb_len = 16;                 // base knuckle length
kl_len = 18;                 // lid knuckle length
g_ax = 0.6;                  // axial gap between knuckle faces: widened with the cone clearance
pin_r = 5.5;                 // cone pin base radius unchanged; socket rim stays 1.31 mm
pin_beta = 55;               // cone half-angle to the axis = flank angle from horizontal
pin_h = pin_r / tan(pin_beta);
d_ax = gap / sin(pin_beta);  // axial offset that gives a normal gap `gap` on the cone
td = r_k / sin(90 - flank);  // teardrop tip distance (flank 50 deg)
R_n = td + 0.6;              // lid notch radius over the base knuckles
// Each lid knuckle is the hull of the knuckle and a leaf of the lid plate reaching forward to
// lk_leaf_y0. Flipped for printing, that leaf stands on the bed and carries the knuckle, and its
// front stays 4 mm off the base front wall. Opened past level, the leaves' top corners land on
// the base front wall: that is the open stop (~190 deg), so the open lid rests on three solid
// leaves rather than on the knuckle pins.
lk_leaf_y0 = 2 * y_a + 4;
sock_rim = r_k - (pin_h + d_ax - g_ax) * tan(pin_beta);   // knuckle wall round the cone socket
notch_cover = Hb - (z_a + sqrt(pow(R_n, 2) - pow(-so - y_a, 2)));   // skirt left over the seam where notched
hinge_play = gap / cos(pin_beta);   // radial play the cones allow

// ---- clips: a window strap on the lid over a peg on the base ----------------------------------
// The first print's clips were 26 mm tabs with a 0.8 mm lip on their INNER face: the gasket load
// acted 2.3 mm off the tab's centre line, bent the tab outward and peeled the lip off its catch.
// Now each clip is a flat strap hanging from an eave of the lid plate, outside the skirt, with a
// window that drops over a peg which pokes right through it. The load is on the strap's centre
// line, so the strap is in tension and nothing pushes it off the peg.
// Printability, traced bottom-up:
//  lid (flipped, plate on the bed): eave on the bed; strap rises from it; the window's bearing edge
//   is a 5 mm bridge between two 50 deg flanks; the strap ends in a plain top edge.
//  base (floor down): the pad grows from the wall on a 50 deg corbel; the peg stands on the pad
//   face; its underside is a V (50 deg flanks running ALONG the wall, so they cannot cam the strap
//   outward) with a 2 mm flat keel. The widened peg and rails increase retention without changing
//   the 2 mm strap's flexibility or its swept envelope.
st_w = 24;                   // strap width, y: unchanged, so its antenna sweep stays unchanged
st_t = 2.0;                  // strap thickness unchanged: thicker would raise its closing strain
st_gap = 0.7;                // skirt-to-strap flex gap; keeps 0.1 mm extra antenna sweep margin
pad_c = 0.5;                 // pad face -> strap inner face
cl_win = 12;                 // window width: 6 mm tension rails, up from 5 mm
trough_w = 5;                // flat bottom of the window's bearing edge
peg_w = 9;                   // peg width, y: wider shear root and bearing face
keel_w = 2.0;                // peg's flat keel: wider than the fragile 1.2 mm printed strip
peg_over = 0.2;              // peg tip beyond the strap's outer face
peg_zb = 12.5;               // keel height: room for the deeper finger tab
peg_land = 1.0;              // flat on the peg tip above the keel
peg_ramp = 60;               // peg top: lead-in ramp, degrees from horizontal
latch_play = 0.5;            // window edge this far under the keel with the lid pressed on the rim
bar_h = 6;                   // strap crossbar under the window
tab_h = 5;                   // deeper finger tab; bar + tab stays 11 mm to preserve strap flexibility
pad_z0 = 5;                  // the pad's corbel starts here: finger room behind the tab below it
st_xi = so + st_gap;         // strap inner face, outboard of the base outer face
st_xo = st_xi + st_t;        // strap outer face
pad_x = st_xi - pad_c;       // pad face
peg_x = st_xo + peg_over;    // peg tip
peg_cant = peg_x - pad_x;    // peg length beyond the pad
st_edge = peg_zb - latch_play;        // window bearing edge (lid seated on the rim)
st_z0 = st_edge - bar_h - tab_h;      // strap bottom
flank_rise = (cl_win - trough_w) / 2 * tan(flank);
hop_rise = (peg_w - keel_w) / 2 * tan(flank);
peg_zt = peg_zb + peg_land + peg_cant * tan(peg_ramp);
win_zt = peg_zt + 1.2;       // window top
pad_w = st_w - 6;            // the strap overhangs the pad 3 mm each side
pad_z1 = win_zt + 2;
// Strap as a cantilever from the eave, pushed st_defl outward at the window edge (worst case: the
// edge is the last thing to slide off the peg tip).
st_L = Hb - st_edge;
st_defl = peg_x - st_xi;     // = the engagement: what the strap must move outward to let go
st_strain = 1.5 * st_t * st_defl / pow(st_L, 2);
st_push = 3 * mi_E * (st_w * pow(st_t, 3) / 12) * st_defl / pow(st_L, 3);   // sideways, per clip
rail_w = (st_w - cl_win) / 2;
// Retention per clip: the weakest of the two rails in tension ACROSS layers (mi_s_il), the crossbar
// as a fixed-ended beam loaded at mid-span (along layers), and the peg root in shear across layers.
ret_rails = 2 * rail_w * st_t * mi_s_il;
ret_bar = mi_s_in * st_t * pow(bar_h, 2) / 6 * 8 / cl_win;
ret_peg = mi_t_il * ((keel_w + peg_w) / 2 * hop_rise + peg_w * (peg_zt - peg_zb - hop_rise));
retention = min(ret_rails, ret_bar, ret_peg);
// Peel: the keel bears on the full strap thickness; worst case its pressure is triangular, i.e. the
// load sits st_t / 6 off the centre line. Outward movement of the window edge under 40 N:
st_ecc = st_t / 6;
st_Lw = win_zt - st_edge;    // the part of the strap that is two rails only
st_peel = 40 * st_ecc / mi_E * ((pow(st_L, 2) - pow(st_Lw, 2)) / (2 * st_w * pow(st_t, 3) / 12)
    + pow(st_Lw, 2) / (2 * 2 * rail_w * pow(st_t, 3) / 12));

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
// One post per end wall, just outside the lid skirt. The antenna base sits in a snug bore in the
// post top; its SMA jack points up through a 2.5 mm panel at the bore floor, held by its nut (and an
// O-ring) there; a weep hole drains the bore floor out through the outer wall.
// The post below the panel is NOT part of the box: it is a shaft open at the bottom, so water that
// gets past the jack falls straight out. The pigtail reaches the box through a slot that climbs
// 45 deg from the shaft to the box, starting above the end of the jack's heat-shrink, so the cable
// hangs in a drip loop below the slot and the slot itself rises 13 mm: water cannot run up it.
// The slot is in the dry zone; seal the cable in it with RTV for insects and damp air only.
// With the box mounted floor-down (as designed), no water path into the box exists.
tw_gap = 1.0;                // unchanged: so + tw_gap stays 5.5, so the posts and cable paths do not move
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
tw_y = coupon ? 27 : 68;     // post centre, y: behind the boards, clear of the latch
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
cab_slope = 45;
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

// ---- checks -----------------------------------------------------------------------------------
assert(sma_land <= sma_panel_max && sma_land < t_f, "SMA jack panel too thick");
assert(sma_thread - sma_land - sma_stack >= sma_plug_need, "antenna plug nut short of thread");
assert(abs(2 * z_a - Hb - t_l) < 1e-9, "flipped lid must land on the bed");
assert(z_sb < Hb - 6 && drop >= 12, "skirt too shallow for a rain shield");
assert(proud > hinge_play + 0.3,
       "cord must stand proud by more than the hinge play + 0.3 at the hinge edge");
assert(proud - latch_play >= 0.6, "too little cord squeeze left at the latches");
assert(sock_rim >= 1.2, "knuckle wall round the cone socket under 1.2 mm");
for (x = hinge_x) assert(abs(x) + set_half <= Lo / 2 - r_o, "hinge set runs onto the corner radius");
assert(notch_cover >= 9.5, "skirt covers the seam by under 9.5 mm where notched round the knuckles");
assert(2 * y_a - lk_leaf_y0 <= -3.5, "lid leaf within 3.5 mm of the base front wall in the print pose");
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
assert(st_strain <= 0.006, "clip strap strain over 0.6 % (bends across layers)");
assert(retention >= 150, "clip retention under 150 N");
assert(st_peel < 0.25 * st_defl, "clip edge moves over 25 % of its engagement under 40 N");
assert(peg_over > 0 && pad_c >= 0.4, "peg must poke right through the strap, clear of the pad");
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
assert(clip_y - st_w / 2 - y_a > 1 + max(norm([tw_y + tw_w + tw_gus - y_a, tw_neck_z - z_a]),
       norm([tw_y + tw_w - y_a, tw_top - z_a])), "open lid's strap would sweep the antenna post");
assert(tw_jx - ant_base_d / 2 - (Lo / 2 + st_xo) >= g_ax + 0.7,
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
print_x = 2 * max(Lo / 2 + st_xo, tw_out);
print_y = (Do + hg_off + hg_t + lug_p) - (2 * y_a - (Do + so_b));
print_z = max(Hb, tw_top, 2 * z_a - st_z0);
assert(print_x <= print_volume[0] && print_y <= print_volume[1] && print_z <= print_volume[2],
       "print pose exceeds the printer");
echo(str("BOX outer ", Lo, " x ", Do, " x ", Hb + t_l, "; lid ", Lo + 2 * so, " x ", Do + 2 * so,
         "; with towers ", 2 * tw_out, " wide; print pose <= ", print_x, " x ", print_y, " x ",
         print_z, "; HaLow antennas ", 2 * tw_jx, " mm apart"));
echo(str("ANTENNA POST bore ", ant_bore_d, " x ", ant_bore_depth, " deep for a ", ant_base_d,
         " mm base; base inside the post ", ant_bore_depth - jack_above, " mm; post top ", tw_top,
         "; open shaft below the panel; cable slot climbs ", round(cab_rise * 10) / 10,
         " mm from z=", round(cab_z_shaft * 10) / 10, " to ", round(cab_z_box * 10) / 10,
         "; heat-shrink end z=", round(tw_hs_bot * 10) / 10));
echo(str("HINGE axis y=", y_a, " z=", z_a, "; skirt drop ", drop, "; radial play=", hinge_play,
         "; ", len(hinge_x), " sets; socket rim ", round(sock_rim * 100) / 100, "; skirt over the seam ",
         drop, " (", round(notch_cover * 10) / 10, " where notched); cord proud ", proud, " (",
         round(100 * (proud - latch_play) / cord_d), "% squeeze at the latches, >= ",
         round(100 * (proud - hinge_play) / cord_d), "% at the hinge edge, ",
         round(100 * squeeze), "% pressed shut); cord length ", round(cord_len), " mm"));
echo(str("RELIEF skirt gap to the back wall ", round(relief_top * 100) / 100, " at the top, ",
         round(relief_bot * 100) / 100, " at the bottom edge (front and sides ", c_s,
         "); back skirt wall ", round((so_b - relief_top) * 100) / 100, " .. ",
         round((so_b - relief_bot) * 100) / 100, "; swept ", round(sw_deg * 10) / 10, " deg"));
echo(str("CLIP strap ", st_w, " x ", st_t, ", free length ", st_L, ", rides out ", st_defl,
         " at strain ", round(st_strain * 10000) / 100, " %, side push ", round(st_push * 10) / 10,
         " N; retention ", round(retention), " N (rails ", round(ret_rails), ", crossbar ",
         round(ret_bar), ", peg root ", round(ret_peg), "); edge moves ",
         round(st_peel * 100) / 100, " mm out under 40 N = ", round(100 * st_peel / st_defl),
         " % of the ", st_defl, " engagement; keel bearing ", round(400 / (keel_w * st_t)) / 10,
         " MPa at 40 N; keel overhang ", peg_cant, "; SMA thread left for the antenna nut ",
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
    for (k = s) along_x(k[0], k[1] - k[0]) base_knuckle_2d();
    // cone pins pointing into the lid knuckle
    translate([s[0][1] - 0.01, y_a, z_a]) rotate([0, 90, 0])
        cylinder(r1 = pin_r, r2 = 0, h = pin_h + 0.01);
    translate([s[1][0] + 0.01, y_a, z_a]) rotate([0, -90, 0])
        cylinder(r1 = pin_r, r2 = 0, h = pin_h + 0.01);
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
// Mount, box half: hanger plate on three webs, and the latch lug (mount_interface.scad).
module hanger() {
    v1 = Do + hg_off + hg_t;
    translate([-hg_w / 2, Do + hg_off, 0]) cube([hg_w, hg_t, hg_h]);
    for (x = [-hg_w / 2, -hg_web / 2, hg_w / 2 - hg_web])
        translate([x, Do - 0.5, 0]) cube([hg_web, hg_off + 0.51, hg_h]);
    along_x(-lug_w / 2, lug_w) polygon([[v1 - 0.01, 0], [v1 + lug_p, lug_p * tan(lug_lead)],
        [v1 + lug_p, lug_h], [v1 - 0.01, lug_h]]);
}
module tower_solid(s) mirror([s < 0 ? 1 : 0, 0, 0]) {
    translate([tw_x0, tw_y - tw_w, 0]) cube([tw_out - tw_x0, 2 * tw_w, tw_top - tw_ch]);
    hull() {   // chamfered top: rain runs off
        translate([tw_x0, tw_y - tw_w, tw_top - tw_ch - 0.01]) cube([tw_out - tw_x0, 2 * tw_w, 0.01]);
        translate([tw_x0 + tw_ch, tw_y - tw_w + tw_ch, tw_top - 0.01])
            cube([tw_out - tw_x0 - 2 * tw_ch, 2 * tw_w - 2 * tw_ch, 0.01]);
    }
    // bridge block to the end wall, under the lid skirt, wider than the post
    translate([Lo / 2 - 0.5, tw_y - tw_w - tw_gus, 0])
        cube([tw_out - Lo / 2 + 0.5, 2 * (tw_w + tw_gus), tw_neck_z]);
    // 45 deg root gussets on the post's front and back faces, standing on the bridge
    for (m = [0, 1]) translate([0, 2 * tw_y * m, 0]) mirror([0, m, 0])   // reflect about y = tw_y
        multmatrix([[0, 0, 1, tw_x0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]])   // (y, z) 2D, along x
            linear_extrude(tw_out - tw_x0) polygon([[tw_y + tw_w - 0.01, tw_neck_z - 0.01],
                [tw_y + tw_w + tw_gus, tw_neck_z - 0.01], [tw_y + tw_w - 0.01, tw_neck_z + tw_gus]]);
}
module tower_void(s) mirror([s < 0 ? 1 : 0, 0, 0]) {
    c = tw_cav / 2;
    // drained shaft, open at the bottom: the jack goes in from below, water falls out
    translate([tw_x0 + tw_wall, tw_y - c, -1]) cube([tw_cav, tw_cav, tw_panel_z - sma_land + 1]);
    translate([tw_jx, tw_y, tw_panel_z - sma_land - 1]) linear_extrude(sma_land + 2) sma_hole_2d();
    translate([tw_jx, tw_y, tw_panel_z]) cylinder(d = ant_bore_d, h = ant_bore_depth + 1, $fn = 96);
    translate([tw_jx, tw_y, tw_panel_z + tw_drain_d / 2]) rotate([0, 90, 0])   // weep, outward
        cylinder(d = tw_drain_d, h = tw_out - tw_jx + 1, $fn = 24);
    // cable slot: climbs cab_slope from the shaft wall to the box, overshooting both ends 1.5 mm
    e = 1.5;
    hull() for (yo = [-1, 1] * (cab_w - cab_h) / 2, end = [0, 1])
        translate(end == 0
            ? [cab_x_shaft + e * cos(cab_slope), tw_y + yo, cab_z_shaft - e * sin(cab_slope)]
            : [cab_x_box - e * cos(cab_slope), tw_y + yo, cab_z_box + e * sin(cab_slope)])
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
            hanger();
            mast_box_lugs();
            for (p = standoffs)
                translate([ib(p)[0], ib(p)[1], t_f - 0.01]) cylinder(d = so_d, h = p[2] + 0.01, $fn = 32);
        }
        cord_groove();
        for (s = tw_sides) tower_void(s);
        for (p = standoffs) translate([ib(p)[0], ib(p)[1], t_f + p[2] - pilot_depth(p[2])])
            cylinder(d = pilot_d, h = pilot_depth(p[2]) + 1, $fn = 24);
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
    y1 = Do - rim_w - 1;
    z0 = Hb - rib_h;
    difference() {
        translate([x0, rib_y0, z0]) cube([x1 - x0, y1 - rib_y0, rib_h + 0.01]);
        translate([x0 + rib_t, rib_y0 + rib_t, z0 - 1]) cube([x1 - x0 - 2 * rib_t, y1 - rib_y0 - 2 * rib_t, rib_h + 2]);
    }
    for (x = [-Lo / 6, Lo / 6]) translate([x - rib_t / 2, rib_y0, z0]) cube([rib_t, y1 - rib_y0, rib_h + 0.01]);
    translate([x0, (rib_y0 + y1) / 2 - rib_t / 2, z0]) cube([x1 - x0, rib_t, rib_h + 0.01]);
}
// Clip, lid half: the eave (a tab of the lid plate, outside the skirt) and the strap hanging from
// it. clip_flex moves the strap outward for the swing probe (as when it rides the peg).
module clip_strap(s) mirror([s < 0 ? 1 : 0, 0, 0]) {
    X = Lo / 2;
    y0 = clip_y - st_w / 2;
    translate([X + so - 0.5, y0, Hb]) cube([st_xo - so + 0.5, st_w, t_l]);          // eave
    along_y(y0, st_w) polygon([[X + so - 0.01, Hb + 0.01], [X + st_xi + 0.01, Hb + 0.01],
        [X + st_xi + 0.01, Hb - st_gap], [X + so - 0.01, Hb - 0.01]]);              // root fillet
    translate([clip_flex, 0, 0]) difference() {
        translate([X + st_xi, y0, st_z0]) cube([st_t, st_w, Hb - st_z0 + 0.01]);
        // window: bearing edge = trough_w flat between two flanks (a short bridge between two
        // self-supporting slopes in the lid's flipped print pose)
        along_x(X + st_xi - 1, st_t + 2) polygon([[clip_y - trough_w / 2, st_edge],
            [clip_y + trough_w / 2, st_edge], [clip_y + cl_win / 2, st_edge + flank_rise],
            [clip_y + cl_win / 2, win_zt], [clip_y - cl_win / 2, win_zt],
            [clip_y - cl_win / 2, st_edge + flank_rise]]);
        // lead-in on the tab's inner bottom edge: it lands on the peg's ramp
        translate([X + st_xi, clip_y, st_z0]) rotate([0, 45, 0]) cube([1.4, st_w + 2, 1.4], center = true);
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
            lid_outline(Hb, Hb + t_l);
            difference() {
                lid_outline(z_sb, Hb + 0.01);
                skirt_cavity();
            }
            lid_ribs();
            for (xc = hinge_x) along_x(xc - kl_len / 2, kl_len) lid_knuckle_2d();
            for (s = [-1, 1]) clip_strap(s);
        }
        for (xc = hinge_x) {
            s = base_segs(xc);
            // cone sockets: the pin cones pushed d_ax along their axes (normal gap = `gap`)
            translate([s[0][1] - 0.5, y_a, z_a]) rotate([0, 90, 0])
                cylinder(r1 = (pin_h + d_ax + 0.5) * tan(pin_beta), r2 = 0, h = pin_h + d_ax + 0.5);
            translate([s[1][0] + 0.5, y_a, z_a]) rotate([0, -90, 0])
                cylinder(r1 = (pin_h + d_ax + 0.5) * tan(pin_beta), r2 = 0, h = pin_h + d_ax + 0.5);
            // clear the base knuckles over their whole swing
            for (k = s) translate([k[0] - g_ax, y_a, z_a]) rotate([0, 90, 0])
                cylinder(r = R_n, h = k[1] - k[0] + 2 * g_ax - 0.01);
        }
    }
}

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
module ghost_ports() {
    for (p = sma_ports) at_i(p, t_f + 0.02) {
        cylinder(d = sma_hex_d, h = sma_hex_t);
        cylinder(d = sma_shrink_d, h = sma_hex_t + sma_shrink_len);
    }
    at_i(port_power, t_f + 0.02) { cylinder(d = 25.4, h = 5); cylinder(d = 16, h = 8); }
    for (s = tw_sides) translate([s * tw_jx, tw_y, tw_panel_z]) {
        translate([0, 0, -sma_land - 0.5 - 0.02]) mirror([0, 0, 1]) {
            cylinder(d = sma_hex_d, h = sma_hex_t);                     // jack hex under the panel
            cylinder(d = sma_shrink_d, h = sma_hex_t + sma_shrink_len); // pigtail heat-shrink
        }
        translate([0, 0, 0.02]) cylinder(d = 10.2, h = 2.5);            // O-ring + panel nut
        translate([0, 0, 2.6]) cylinder(d = ant_base_d, h = ant_bore_depth + 20);  // antenna base
    }
}
module ghosts() if (!coupon) { ghost_opi(); ghost_zero(); ghost_ports(); }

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
if (part == "print") { base(); swing(180) lid(); }
else if (part == "base") base();
else if (part == "lid") lid();
else if (part == "closed") { color("white") base(); color("lightblue", 0.6) lid(); color("green") ghosts(); }
else if (part == "open") { color("white") base(); color("lightblue") swing(open_deg) lid(); color("green") ghosts(); }
else if (part == "section") intersection() {
    union() { color("white") base(); color("lightblue") lid(); color("green") ghosts(); }
    translate([hinge_x[len(hinge_x) - 1], -50, -10]) cube([200, 300, 100]);
}
else if (part == "tower_section") intersection() {   // cut through the right tower and its tunnel
    union() { color("white") base(); color("lightblue") lid(); color("green") ghosts(); }
    translate([0, tw_y, -10]) cube([300, 200, 100]);
}
else if (part == "mast_print") mast_print();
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
else if (part == "probe_mast_lugs_pip_clear")
    intersection() { mast_box_lugs(); swing(180) lid(); }
else if (part == "ghosts") ghosts();
else if (part == "fit_plate") fit_plate();
else if (part == "bore_gauge") bore_gauge();
// probes: an empty result is the pass for *_clear; a solid is the pass for *_contact / *_latch
else if (part == "probe_closed_clear") intersection() { base(); translate([0, 0, 0.01]) lid(); }
else if (part == "probe_closed_contact") intersection() { base(); translate([0, 0, -0.1]) lid(); }
else if (part == "probe_latch") intersection() { base(); translate([0, 0, latch_play + 0.05]) lid(); }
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
