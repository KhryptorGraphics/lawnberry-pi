// Chassis: the internal frame of the electronics enclosure, ONE print (the old base is merged
// into it). Body coordinates of the unchanged legacy enclosure (../enclosure_body.scad).
//
//   PLATE: 3.5 mm, lying directly on the four floor-boss tops and clamped there by the four
//   EXISTING box-to-arm-layer M4 bolts (3.5 mm = the legacy tray, so the bolts keep their grip
//   length). The bolts come UP from under the arm layer into M4 nuts held in hex collars on the
//   plate (crush-rib pockets), so the box comes off the mower from below with nothing inside
//   unhooked. Ribs on its top stiffen it between the bosses. It carries the tower seat:
//   pedestals, two mushroom studs and the tower-lock finger.
//   PANELS: -Y, -X and +X, with a 45-degree fillet along each foot. They carry the molded
//   French-cleat strips (../electronics_rail.scad) for the strap bays and the harness clamp,
//   and the keyed signal-board SLOTS (2x PCA9685, Pololu #2806). Every slot and strip position
//   is labelled with embossed text (chassis_labels(), drawn in the print pose).
//
// Install it once, empty, with the box off the mower: drop it in, set an M4 nut on each collar
// and draw it into its pocket with its bolt from under the arm layer (head + washer under the
// layer). From then on the nuts stay in the chassis: the box comes off and goes back on with
// the four bolts alone, and every board and carrier comes off the chassis without them.
//
// Printability: plate down, panels vertical. The strips' only flat overhang is the 2 mm catch
// land; mushroom heads, gussets, fillets and slot pockets are 45 degrees; labels are embossed
// on vertical faces. Strength, stiffness and vibration are NOT qualified.
include <cleat_carrier.scad>
use <compute_tower.scad>

module ch_outline_2d() {
    r = ch_corner_r;
    hull() for (x = [ch_x[0] + r, ch_x[1] - r], y = [ch_y[0] + r, ch_y[1] - r])
        translate([x, y]) circle(r = r);
}
module ch_outline(z0, z1) { translate([0, 0, z0]) linear_extrude(height = z1 - z0) ch_outline_2d(); }

// Cleat local frame (wall face y = 0, interior y < 0, strip along +x, z = 0 at root) on a
// chassis panel face. `start` is the body coordinate of local x = 0 along the face.
// Exact matrices (no trigonometric round-off, so coplanar faces stay coplanar).
function face_matrix(face, start, root) =
    face == "-Y" ? [[-1, 0, 0, start], [0, -1, 0, ch_face_y], [0, 0, 1, root], [0, 0, 0, 1]] :
    face == "-X" ? [[0, -1, 0, -ch_face_x], [1, 0, 0, start], [0, 0, 1, root], [0, 0, 0, 1]] :
    face == "+X" ? [[0, 1, 0, ch_face_x], [-1, 0, 0, start], [0, 0, 1, root], [0, 0, 0, 1]] :
    undef;
module at_face(face, start, root) {
    assert(!is_undef(face_matrix(face, start, root)), str("unknown face ", face));
    multmatrix(face_matrix(face, start, root)) children();
}
module at_strip(i) {
    s = ch_strips[i];
    at_face(s[0], s[2], s[1]) children();
}

// ---- Plate --------------------------------------------------------------------------------
// The tower-lock finger's x span (under the toe's end face).
function ch_lock_x() = [ctw_body(ctw_toe_u, 0)[0] - 0.4 - ch_lock_w, ctw_body(ctw_toe_u, 0)[0] - 0.4];
// Room round each box bolt's nut collar (kept free of ribs).
module ch_bolt_columns(z0, h) {
    for (p = tray_fixings) translate([p[0], p[1], z0]) cylinder(d = box_mount_access_d, h = h, $fn = 32);
}
module ch_gland_cyl(z0, h) {
    for (g = gland_centres) translate([g[0], g[1], z0]) cylinder(d = ch_gland_hole_d, h = h);   // same facets as ec_keepouts()
}
module ch_plate() {
    z0 = ch_seat_z;
    z1 = ch_top();
    lx = ch_lock_x();
    difference() {
        union() {
            ch_outline(z0, z1);
            // Stiffening ribs on the plate top.
            intersection() {
                ch_outline(z1 - 0.01, z1 + ch_rib_h);
                difference() {
                    union() for (r = ch_ribs) box3([r[0], r[1], z1 - 0.01], [r[2], r[3], z1 + ch_rib_h]);
                    ch_gland_cyl(z1 - 1, ch_rib_h + 2);
                    ch_bolt_columns(z1 - 1, ch_rib_h + 2);
                }
            }
        }
        // Box bolts: plain M4 clearance holes (the nuts sit on the plate top in their collars).
        for (p = tray_fixings) translate([p[0], p[1], z0 - 1]) cylinder(d = ch_bolt_hole_d, h = ch_plate_t + 2, $fn = 24);
        // Gland cable passages.
        ch_gland_cyl(z0 - 1, ch_plate_t + 2);
        // Tower-lock finger: slot round two sides and the free end, thinned from the top; it
        // flexes down into the free space under the plate.
        box3([lx[0] - ch_lock_slot, ch_lock_y[0], z0 - 1], [lx[0], ch_lock_y[1] + ch_lock_slot, z1 + 1]);
        box3([lx[1], ch_lock_y[0], z0 - 1], [lx[1] + ch_lock_slot, ch_lock_y[1] + ch_lock_slot, z1 + 1]);
        box3([lx[0] - ch_lock_slot, ch_lock_y[1], z0 - 1], [lx[1] + ch_lock_slot, ch_lock_y[1] + ch_lock_slot, z1 + 1]);
        box3([lx[0] - 0.01, ch_lock_y[0] + 1, z0 + ch_lock_t], [lx[1] + 0.01, ch_lock_y[1] + 0.01, z1 + 1]);
    }
}

// ---- Box-bolt nut collars -------------------------------------------------------------------
// A hex pocket (the lid nuts' pocket) in a round collar over each boss; the pocket floor is the
// plate top, so the nut bears on the full plate. Three crush ribs on alternate flats bite
// ch_nut_crush into a 7.00 AF nut, below a plain ch_nut_lead mouth that keys the nut first. Cut from the WHOLE chassis (the -Y panel's foot fillet
// reaches the -Y collars), see ch_solid().
module ch_nut_collars() {
    for (p = tray_fixings) translate([p[0], p[1], ch_top() - 0.01])
        cylinder(d = ch_nut_collar_d, h = ch_nut_collar_h + 0.01, $fn = 48);
}
module ch_nut_pockets() {
    // The bolt hole again: the collar overlaps the plate top by 0.01 over it.
    for (p = tray_fixings) translate([p[0], p[1], ch_seat_z - 1]) cylinder(d = ch_bolt_hole_d, h = ch_plate_t + 2, $fn = 24);
    for (p = tray_fixings) translate([p[0], p[1], ch_top()]) difference() {
        cylinder(d = box_nut_pocket_d, h = ch_nut_collar_h + 1, $fn = 6);
        for (a = [30, 150, 270]) rotate([0, 0, a])
            translate([box_nut_af / 2 - ch_nut_crush, -ch_nut_rib_w / 2, -1])   // ribs end ch_nut_lead under the rim
                cube([box_nut_pocket_af() / 2 - box_nut_af / 2 + ch_nut_crush + 1, ch_nut_rib_w, ch_nut_collar_h - ch_nut_lead + 1]);
    }
}

// ---- Tower seat ----------------------------------------------------------------------------
function ctw_shelf_bot_z() = ch_top() + ctw_pedestal_h;
module ch_tower_seat(lock_nub = true) {
    zb = ctw_shelf_bot_z();
    for (st = ctw_studs) translate([ctw_body(st[0], st[1])[0], ctw_body(st[0], st[1])[1], 0]) {
        translate([0, 0, ch_top() - 0.01]) cylinder(d = ctw_ped_d, h = ctw_pedestal_h + 0.01);
        // 45-degree root fillet on each pedestal.
        translate([0, 0, ch_top() - 0.5]) cylinder(d1 = ctw_ped_d + 5, d2 = ctw_ped_d, h = 2.5);
        zn = zb + ctw_floor_t + 0.4;
        translate([0, 0, zb - 0.01]) cylinder(d = ctw_stud_neck_d, h = zn - zb + 0.02);
        hc = (ctw_stud_head_d - ctw_stud_neck_d) / 2;
        translate([0, 0, zn]) cylinder(d1 = ctw_stud_neck_d, d2 = ctw_stud_head_d, h = hc);
        translate([0, 0, zn + hc - 0.01]) cylinder(d = ctw_stud_head_d, h = zb + ctw_shelf_t - zn - hc + 0.01);
    }
    for (pd = ctw_pads) translate([ctw_body(pd[0], pd[1])[0], ctw_body(pd[0], pd[1])[1], ch_top() - 0.01]) {
        cylinder(d = ctw_pad_d, h = ctw_pedestal_h + 0.01);
        translate([0, 0, -0.49]) cylinder(d1 = ctw_pad_d + 5, d2 = ctw_pad_d, h = 2.5);
    }
    // Lock nub on the finger's free end; catch face 0.4 behind the toe's end face.
    lx = ch_lock_x();
    if (lock_nub) box3([lx[0], ch_lock_y[1] - ch_lock_nub_len, ch_seat_z + ch_lock_t - 0.01],
                       [lx[1], ch_lock_y[1], zb + ch_lock_engage]);
}

// ---- Panels, fillets, strips, board slots ------------------------------------------------------
module ch_panels() {
    z0 = ch_top() - 0.01;
    intersection() {
        ch_outline(z0, ch_ceiling);
        union() {
            difference() {
                box3([ch_x[0], ch_y[0], z0], [ch_x[1], ch_face_y, ch_my_top]);
                // Over the floor-gland keep-outs (locknut + cable bend to z 30.5).
                for (g = gland_centres)
                    box3([g[0] - ch_gland_hole_d / 2 - 0.5, ch_y[0] - 1, z0 - 1],
                         [g[0] + ch_gland_hole_d / 2 + 0.5, ch_face_y + 1, ch_gland_notch_z]);
            }
            box3([ch_x[0], ch_side_y[0], z0], [-ch_face_x, ch_side_y[1], ch_mx_top]);
            difference() {
                box3([ch_face_x, ch_side_y[0], z0], [ch_x[1], ch_side_y[1], ch_px_top]);
                // Window round the breather fitting.
                box3([ch_face_x - 1, ch_vent_cut[0][0], z0 - 1], [ch_x[1] + 1, ch_vent_cut[1][0], ch_vent_cut[1][1]]);
            }
        }
    }
}
// 45-degree fillet along each panel's inner foot (strength at the panel root), clear of the
// gland notches and the breather window.
module ch_fillets() {
    z1 = ch_top();
    f = ch_fillet;
    difference() {
        union() {
            // Each triangle overlaps 0.5 into its panel and the plate (no sliver faces).
            yz_prism(ch_x[0] + 1, ch_x[1] - 1) polygon([[ch_face_y - 0.5, z1 - 0.5], [ch_face_y + f + 0.5, z1 - 0.5],
                                                       [ch_face_y - 0.5, z1 + f + 0.5]]);
            for (s = [-1, 1]) xz_prism(ch_side_y[0] + 0.5, ch_side_y[1] - 1) polygon([
                [s * (ch_face_x + 0.5), z1 - 0.5], [s * (ch_face_x - f - 0.5), z1 - 0.5], [s * (ch_face_x + 0.5), z1 + f + 0.5]]);
        }
        for (g = gland_centres)
            box3([g[0] - ch_gland_hole_d / 2 - 0.5, ch_y[0] - 1, z1 - 1], [g[0] + ch_gland_hole_d / 2 + 0.5, ch_face_y + f + 1, z1 + f + 1]);
        box3([ch_face_x - f - 1, ch_vent_cut[0][0], z1 - 1], [ch_x[1] + 1, ch_vent_cut[1][0], z1 + f + 1]);
    }
}
// Strips are clipped to the plate outline (a strip end at a rounded corner would otherwise
// leave a sliver outside the panel).
module ch_strip_set() {
    intersection() {
        ch_outline(ch_top() - 0.01, ch_ceiling);
        union() for (i = [0 : len(ch_strips) - 1]) at_strip(i) wall_cleat(ch_strips[i][3], 1);
    }
}

// Signal-board SLOT, board in the plane parallel to the panel: x [bx, bx+bw], z [bz, bz+bh],
// back face at sig_board_back() (sig_standoff off the panel), thickness bt. Per side: a bottom
// corner pocket (stop, standoff, lip; 45-degree gusset under it), a continuous side rail up the
// edge, and a latch finger outside the rail whose hook arm springs over the top corner.
function sig_board_back() = cr_plate_front - sig_standoff;
module board_holder(bx, bz, bw, bh, bt) {
    cl = sig_cl;
    lip = sig_lip;
    yb = sig_board_back();
    yf = yb - bt;
    ylf = yf - cl - 1.2;
    yhf = yf - cl - 3.0;
    zt = bz + bh;
    for (m = [0, 1]) translate([m * (2 * bx + bw), 0, 0]) mirror([m, 0, 0]) {
        // Bottom pocket: floor, side wall, standoff, L-shaped lip over the corner.
        difference() {
            box3([bx - cl - 2, ylf, bz - cl - 2], [bx + 5, cr_plate_front + 0.01, bz + 5]);
            box3([bx - cl, yf - cl, bz - cl], [bx + 6, yb + cl, bz + 6]);
            box3([bx + lip, ylf - 1, bz + lip], [bx + 6, yf - cl + 0.01, bz + 6]);
        }
        yz_prism(bx - cl - 2, bx + 5) polygon([
            [cr_plate_front + 0.01, bz - cl - 2 + 0.01], [ylf, bz - cl - 2 + 0.01],
            [cr_plate_front + 0.01, bz - cl - 2 - (cr_plate_front - ylf)]]);
        // Side rail from the pocket to under the hook arm: locates the edge in x all the way up.
        box3([bx - cl - sig_rail_w, ylf, bz + 4.99], [bx - cl, cr_plate_front + 0.01, max(bz + 5, zt - 10.6)]);
        // Latch finger outside the rail, flexing in x.
        xf1 = bx - cl - 2 - 0.6;
        xf0 = xf1 - rt_finger_t;
        z_fb = zt - 30;
        box3([xf0, yhf, z_fb - 4], [xf1, cr_plate_front + 0.01, z_fb]);
        yz_prism(xf0, xf1) polygon([
            [cr_plate_front + 0.01, z_fb - 4 + 0.01], [yhf, z_fb - 4 + 0.01],
            [cr_plate_front + 0.01, z_fb - 4 - (cr_plate_front - yhf)]]);
        box3([xf0, yhf, z_fb - 0.01], [xf1, cr_plate_front - 0.6, zt + cl + 3.6]);
        // Hook arm over the board front at the corner: 45-degree lead-in in plan, 45-degree
        // underside in elevation.
        intersection() {
            translate([0, 0, zt - 10]) linear_extrude(height = 10 + cl + 1) polygon([
                [xf0 + 0.05, yhf + 0.05], [bx - cl, yhf + 0.05], [bx + lip, yhf + lip + cl],
                [bx + lip, yf - cl], [xf0 + 0.05, yf - cl]]);
            xz_prism(yhf - 1, yf) polygon([
                [xf0 + 0.05, zt - 9.4], [xf1, zt - 9.4], [bx + lip, zt - 9.4 + (bx + lip - xf1)],
                [bx + lip, zt + cl + 1], [xf0 + 0.05, zt + cl + 1]]);
        }
        // Ceiling over the board's top corner (kept 0.05 inside the finger's faces).
        // Flat over the corner (a chamfer there would cam the finger open when the board is
        // pulled up): the board's top edge is held cl under it, the finger's spring not needed.
        xz_prism(yhf + 0.15, cr_plate_front - 0.65) polygon([
            [xf0 + 0.1, zt + cl], [bx + lip, zt + cl],
            [bx + lip, zt + cl + 3.55], [xf0 + 0.1, zt + cl + 3.55]]);
    }
}
module at_sig_board(i) { b = sig_boards[i]; at_face(b[1], b[2], 0) translate([0, -cr_plate_front, 0]) children(); }

// ---- Labels (embossed sig_label_t on panel faces; drawn in the print pose and by labels_clear) --
// Text on a face, readable from inside the box: (x along the face, z up), extruded into the box.
module ch_face_text(lines, size, x, z, vertical = false) {
    for (i = [0 : len(lines) - 1])
        translate([x + (vertical ? (i - (len(lines) - 1) / 2) * size * 1.5 : 0), 0.01,
                   z - (vertical ? 0 : (i - (len(lines) - 1) / 2) * size * 1.5)])
            rotate([90, vertical ? -90 : 0, 0]) linear_extrude(height = sig_label_t + 0.01) label_2d(lines[i], size);
}
// Bay and harness labels: [strip index, lines, label centre z (body)]. Each sits on the panel
// face over its own carrier's column, above its plate or below its feet (the payload boxes stand
// 11.4 off the panel, so the labels read with the bay empty, at install).
ch_bay_labels = [
    [0, ["B1  RELAY K-PI"], 72],
    [1, ["B2  RELAY K-ALTA"], 72],
    [2, ["B3  STEER CONV L"], 154.5],
    [3, ["B4 ^ STEER CONV R"], 117],
    [4, ["B5  USB-C PI"], 150.5],
    [5, ["B6 ^ USB-C ALTA"], 121],
    [6, ["HARNESS"], 72],
];
module chassis_labels() {
    for (l = ch_bay_labels) let(s = ch_strips[l[0]], w = l[0] == lay_harness ? hc_w : bay_w)
        at_face(s[0], s[2], 0) ch_face_text(l[1], 4, w / 2, l[2]);
    // Slot labels on the panel face behind each board (vertical text on the tall PCA9685s).
    for (i = [0 : len(sig_boards) - 1]) let(b = sig_boards[i], tall = b[5][1] > 2 * b[5][0])
        at_face(b[1], b[2], 0)
            ch_face_text(b[7], tall ? 3.6 : 3.4, b[3] + b[5][0] / 2, b[4] + b[5][1] / 2, tall);
}

// ---- Whole chassis -----------------------------------------------------------------------------
// The one solid; skip_slot >= 0 leaves that slot's holder out (its latches held open while that
// board comes out). The nut pockets are cut from the whole union.
module ch_solid(lock_nub = true, skip_slot = -1) {
    difference() {
        union() {
            ch_plate();
            ch_nut_collars();
            ch_panels();
            ch_fillets();
            ch_strip_set();
            for (i = [0 : len(sig_boards) - 1]) if (i != skip_slot) let(b = sig_boards[i])
                at_sig_board(i) board_holder(b[3], b[4], b[5][0], b[5][1], b[6]);
            ch_tower_seat(lock_nub);
        }
        ch_nut_pockets();
    }
}
// Seated pose; (dy, dz) offsets it. lock_nub = false leaves the tower-lock nub out (pressed down).
module chassis(dy = 0, dz = 0, lock_nub = true) { translate([0, dy, dz]) ch_solid(lock_nub); }
module chassis_without_slot(k) { ch_solid(true, k); }
// The old base is merged into the chassis plate. Kept as an empty module so scenes outside this
// package that still call it (../assemblies.scad) render unchanged.
module chassis_base(nub = true) {}

module chassis_print() { translate([0, 0, -ch_seat_z]) { chassis(); chassis_labels(); } }
