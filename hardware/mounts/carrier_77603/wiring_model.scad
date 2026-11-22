// 3D wiring model of the folded, loaded carrier: every header pin and terminal drawn, every
// conductor a coloured tube from pin to pin with a numbered flag. Pictures and a viewable GLB are
// built by wiring_3d.py, which also writes wires_generated.scad (the conductor list) and the legend.
//
// SCHEMATIC, NOT A HARNESS DRAWING. Pin positions on the Pi / Alta 40-pin header are the standard
// ones. Pin positions on the PCA9685, Pololu #2806, relay and INA3221 boards are APPROXIMATE
// (drawn from the boards' usual layouts, not measured). Cable routes are tidy straight runs, not
// the real dressed paths. Conductors whose pin or supply no document decides are drawn to a red
// "TBD" stub. See README.md and prev_carrier_wiring_3d_legend.png.
include <carrier_inset.scad>
part = "none";                   // carrier_inset.scad's own dispatch draws nothing here
show = "PISRDA";                 // which conductor groups to draw
layer = "all";                   // all | carrier | hardware | pins | wires | flags
view_rot = [62, 0, 25];          // the camera's rotation: flags turn to face it
flags3d = true;
carrier_alpha = 0.28;           // pictures: see-through carrier, so no wire hides behind a panel
$fn = 16;

hb = t_p + riser_h + pcb_t;      // board top above a panel's outer face
hp = hb + 8.5;                   // header pin tops
z_pi = 118;                      // ASSUMED: Pi signals are picked up on the top board's pass-through header
z_alta = 52;                     // ASSUMED: Alta signals on its HaLow HAT's header
function B(p, q, h) = [-p, y_bo + h, q];            // back panel local -> body
function WP(p, q, h) = [x_wo - h, -p, q];           // +X wing local -> body
function WM(p, q, h) = [-x_wo + h, p, q];           // -X wing local -> body
// 40-pin header, pin n (1..40): odd pins on the inner row, pin 1 at the microSD end
function hdr(n, z) = [stk_x0 + 8.37 + 2.54 * floor((n - 1) / 2), stk_y0 + (n % 2 == 1 ? 50.23 : 52.77), z];
pcaP = wing_p_boards[0][1];
pcaA = wing_p_boards[1][1];
mux = wing_p_boards[2][1];
kpi = back_boards[0][1];
kal = back_boards[1][1];
ina = wing_m_boards[0][1];
// PCA9685: control header k = 0..5 (GND, OE, SCL, SDA, VCC, V+) at each short end; channel n
// (0..15), row 0 PWM / 1 V+ / 2 GND along the long edge
function pca_ctl(o, k, far = false) = WP(o[0] + (far ? 60.7 : 1.8), o[1] + 6.35 + 2.54 * k, hp);
function pca_ch(o, n, row = 0) = WP(o[0] + 10.77 + 12.4 * floor(n / 4) + 2.54 * (n % 4), o[1] + 2.47 + 2.54 * row, hp);
// Pololu #2806 (approximate): M row, S row, OUT row; SEL and VM at the far end
mux_pins = [["M1", 4, 9.5], ["M2", 6.54, 9.5], ["M3", 9.08, 9.5], ["M4", 11.62, 9.5], ["S1", 4, 20], ["S2", 6.54, 20],
            ["S3", 9.08, 20], ["S4", 11.62, 20], ["SEL", 21, 20], ["OUT1", 14.5, 9.5], ["OUT2", 17.04, 9.5],
            ["OUT3", 19.58, 9.5], ["OUT4", 22.12, 9.5], ["VM", 21, 14.7], ["GND", 18.4, 14.7], ["VS", 15.9, 14.7]];
function muxp(name) = let(m = mux_pins[search([name], mux_pins)[0]]) WP(mux[0] + m[1], mux[1] + m[2], t_p + riser_h + 1.02 + 8.5);
// Relay: signal header DC+ / DC- / IN at the top, screw terminals NO / COM / NC at the bottom
rly_pins = [["DC+", 14, 65], ["DC-", 20, 65], ["IN", 26, 65], ["NO", 10, 6], ["COM", 20, 6], ["NC", 30, 6]];
function rly(o, name) = let(m = rly_pins[search([name], rly_pins)[0]]) B(o[0] + m[1], o[1] + m[2], hb + 12);
// INA3221 (Adafruit layout, approximate): header VCC GND SCL SDA; channel 3 terminals IN3+ IN3-
ina_pins = [["VCC", 10.3, 2.3], ["GND", 12.84, 2.3], ["SCL", 15.38, 2.3], ["SDA", 17.92, 2.3], ["IN1+", 6.5, 17.5], ["IN1-", 11.5, 17.5],
            ["IN2+", 17, 17.5], ["IN2-", 22, 17.5], ["IN3+", 27.5, 17.5], ["IN3-", 32.5, 17.5]];
function inap(name) = let(m = ina_pins[search([name], ina_pins)[0]]) WM(ina[0] + m[1], ina[1] + m[2], hb + 9);
// Converter pads: lead ends of the assumed bricks (u along the long rails)
function padpt(pd, u, v) = pd[2] == 1 ? [pd[1][0] + v, pd[1][1] + u] : [pd[1][0] + u, pd[1][1] + v];
function conv_p(pd, u, v) = let(q = padpt(pd, u, v)) WP(q[0], q[1], t_p + rail_h + 10);
function conv_m(pd, u, v) = let(q = padpt(pd, u, v)) WM(q[0], q[1], t_p + rail_h + 10);
usbc_pi = wing_p_pads[0];
usbc_alta = wing_m_pads[0];
steer_l = wing_m_pads[1];
steer_r = wing_m_pads[2];
function gland(i) = [gland_centres[i][0], gland_centres[i][1], 8];
function jack(i) = [jacks[i][0], jacks[i][1], shelf_z[0] - 6];
pi_pcb = stk_z0 + 29.2 + pcb_t;
usbc_port_pi = [stk_x0 + 11.2, stk_y0 - 3, pi_pcb + 2];
usbc_port_alta = [stk_x0 + 11.2, stk_y0 - 3, stk_z0 + pcb_t + 2];
rj45_pi = [stk_x1 + 2, stk_y0 + 10.2, pi_pcb + 7];
rj45_alta = [stk_x1 + 2, stk_y0 + 10.2, stk_z0 + pcb_t + 7];
usb_pi = [stk_x1 + 2, stk_y0 + 29, pi_pcb + 8];
cam_port = [0, 62, 110];
ufl_pi = [10, stk_y0 + 16.9, 115];
ufl_gps = [stk_x0 + 57, stk_y0 + 44.5, 98];
ufl_alta = [-37.2, stk_y0 + 16.7, 56];

c_kind = [["P", [0.8, 0.1, 0.1]], ["I", [0.1, 0.35, 0.8]], ["S", [0.9, 0.5, 0]], ["R", [0.1, 0.55, 0.25]], ["D", [0.5, 0.2, 0.65]], ["A", [0.35, 0.35, 0.35]]];
function kcol(k) = c_kind[search([k], c_kind)[0]][1];
function on(k) = len(search(k, show)) > 0;
function lay(n) = layer == "all" || layer == n;
// a path that leaves each end along its stand-off, then runs at height zc
function route(a, b, zc, na, nb) = [a, a + na, [a[0] + na[0], a[1] + na[1], zc], [b[0] + nb[0], b[1] + nb[1], zc], b + nb, b];
function link(a, b, na, nb) = [a, a + na, b + nb, b];
module tube(pts, d = 1.5) for (i = [0 : len(pts) - 2]) hull() {
    translate(pts[i]) sphere(d = d, $fn = 8);
    translate(pts[i + 1]) sphere(d = d, $fn = 8);
}
module flag(pos, txt, k) translate(pos) rotate(view_rot) {
    w = 3.9 * len(txt) + 3;
    color(kcol(k)) translate([-w / 2, -3.6, -0.3]) cube([w, 7.2, 0.3]);
    color("white") linear_extrude(0.25) text(txt, size = 4.8, font = label_font, halign = "center", valign = "center", $fn = 6);
}
// one conductor: id, group, path, tbd = it ends at an undecided pin or supply
module W(id, k, pts, tbd = false, f = 0.5) if (on(k)) {
    if (lay("wires")) color(kcol(k)) tube(pts);
    if (tbd && lay("wires")) color("red") translate(pts[len(pts) - 1]) sphere(d = 4, $fn = 12);
    m = floor((len(pts) - 1) / 2);
    // f: where along its middle run this conductor's flag sits, so bundled wires' flags do not stack
    if (flags3d && lay("flags")) flag(pts[m] + f * (pts[m + 1] - pts[m]) + [0, 0, 3], id, k);
}
module pin(p, d = [0.64, 0.64, 3]) color(c_gold) translate(p - [d[0] / 2, d[1] / 2, d[2]]) cube(d);
module pins() {
    for (n = [1 : 40]) { pin(hdr(n, z_pi)); pin(hdr(n, z_alta)); }
    for (o = [pcaP, pcaA]) {
        for (k = [0 : 5], far = [false, true]) translate(pca_ctl(o, k, far)) color(c_gold) cube([3, 0.64, 0.64], center = true);
        for (n = [0 : 15], r = [0 : 2]) translate(pca_ch(o, n, r)) color(c_gold) cube([3, 0.64, 0.64], center = true);
    }
    for (m = mux_pins) translate(muxp(m[0])) color(c_gold) cube([3, 0.64, 0.64], center = true);
    for (o = [kpi, kal], m = rly_pins) translate(rly(o, m[0])) color(c_metal) cube([2.5, 4, 2.5], center = true);
    for (m = ina_pins) translate(inap(m[0])) color(c_gold) cube([3, 0.64, 0.64], center = true);
}
if (lay("carrier")) color([0.82, 0.84, 0.86], carrier_alpha) carrier(90, 90);
if (lay("hardware")) all_hardware(90, 90);
if (lay("pins")) pins();
include <wires_generated.scad>
