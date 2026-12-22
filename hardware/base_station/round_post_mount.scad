// Fully printed split collar. The pole axis is Z; the box back is at Y=0 (mm).
// One front jaw, one rear jaw, and two identical tapered, self-retaining keys. Since 2026-12-21
// the front jaw is part of the box (base_station_enclosure.scad, part "print_round"), which builds
// it with front_jaw() below; this file prints the rear jaw and the keys.
part = "rear_print";
pole_circumference_in = 10.925;  // outside circumference of the pole, in inches
coupon = false;
include <mount_interface.scad>

// 2026-12-20, owner: the 8 in front jaw "has a weak spot and breaks easily under load. it needs
// to be at least 3 times stronger", and the tabs that hold the two jaws together need
// "significantly strengthening as well". The collar is taller (64 -> 110) with a thicker wall
// (10 -> 15); the rails stand further out and are wider (base 17 -> 21); the keys' side walls
// are thicker (5 -> 10) and the keys reach the top of the rails. See "strength estimate" below.
// 2026-12-21, owner: it broke "where there are only two thin parts" between the collar and the
// part the box hangs on, and the box and one side of the pole connection must print "as a single
// peice": the front jaw now grows straight out of the box's back wall, with no saddle.
collar_h = 110;     // the jaws, rails and seated keys; the keys' lever (strength estimate)
pole_face = 52;
seat_c = 0.65;
seat_wall = 15;
seam_half = 1.7;
seat_segments = 24;  // per half; arc ends land exactly on the split
rail_out = 24;       // keep the key lips clear of the curved jaw walls
rail_root = 5.5;     // rail's inner end, out from the pole: buried in the jaw wall
rail_base = 21;    // half-span across both jaws at the bottom of the rails
rail_taper = 0.075;
rail_flank_slope = 0.22;  // ~12.4 degrees; outer rail face is wider than its root
key_clear = 0.45;
key_back = 8;
key_lip = 8.5;      // how far the key's lips reach in over the rail heads
key_wall = 10;      // key side walls; they bend across the layers (the keys print on their backs)
key_depth = -14;    // nominal detent position, relative to the bed of the jaws
key_len = collar_h - key_depth;   // seated, a key covers its rails to the top
jaw_travel = 0.62;  // assembly check: contact is approached from clearance

function round_pole_radius(circumference_in) = circumference_in * 25.4 / (2 * PI);
function pole_axis_y(circumference_in) = pole_face + round_pole_radius(circumference_in);
function rail_span(z, x = 0) = rail_base - z * rail_taper + min(x, 0) * rail_flank_slope;
function arc_point(r, a) = [r * cos(a), r * sin(a)];
function half_arc(r, reverse = false) = let(a = asin(seam_half / r)) [
    for (i = [0:seat_segments]) arc_point(r, a + (180 - 2 * a) * (reverse ? seat_segments - i : i)
                                                       / seat_segments)
];

module collar_half(r) {
    // Circumscribe the bore. The facets must not intrude into its nominal circle.
    bore = (r + seat_c) / cos(90 / seat_segments);
    linear_extrude(collar_h) polygon(concat(half_arc(bore + seat_wall), half_arc(bore, true)));
}

// Extrude an arbitrary YZ section along X. Used for the matching key and rail tapers.
module yz_prism(x0, x1, points) {
    translate([x0, 0, 0]) rotate([90, 0, 90]) linear_extrude(x1 - x0) polygon(points);
}

module rail(front) {
    root_x = rail_root - rail_out;
    eps = 0.01;
    scale([1, front ? -1 : 1, 1]) hull() {
        for (x = [root_x, -eps])
            yz_prism(x, x + eps, [
                [seam_half, 0], [rail_span(0, x + eps), 0],
                [rail_span(collar_h, x + eps), collar_h], [seam_half, collar_h]
            ]);
    }
}

module ratchet() {
    // Flat lower face blocks upward withdrawal; sloping upper face lets the pawl click down.
    // End ribs support each flat underside as a short bridge without blocking the pawl.
    sd_box(-1, 1.6, -12.3, -10.4, 0, 25);
    sd_box(-1, 1.6, -4.6, -2.7, 0, 25);
    for (z = [7.4:3:22.4])
        translate([0, -4.3, 0]) rotate([90, 0, 0]) linear_extrude(6.4)
            polygon([[-1, z], [1.6, z], [1.6, z + 1.05], [-1, z + 2.2]]);
}

module jaw(circumference_in, front) {
    r = round_pole_radius(circumference_in);
    translate([0, pole_axis_y(circumference_in), 0]) {
        scale([1, front ? -1 : 1, 1]) collar_half(r);
        for (s = [-1, 1]) scale([s, 1, 1]) translate([r + rail_out, 0, 0]) {
            rail(front);
            // Stagger the racks so the same key can turn 180 degrees on the opposite side.
            if (front == (s == 1)) scale([1, s, 1]) ratchet();
        }
    }
}

// The front jaw as it grows out of the box's back wall: y = 0 is the wall's outer face and z = 0
// the box's flat underside. One solid block from the wall to the split, the full collar height,
// with the rails growing straight out of it. It starts 0.5 mm inside the wall and stops at the
// same inside arc as the collar, so it cannot crowd the pole. `span`: the block's x extent at the
// wall, kept back to v = `depth` (the enclosure merges it into its rear antenna posts' bridges
// there); by default it is as wide as at the keys.
module front_jaw(circumference_in, span = undef, depth = 0) {
    r = round_pole_radius(circumference_in);
    y_p = pole_axis_y(circumference_in);
    // 1 mm inside the key lips, and 1 mm in front of the widest key (its bottom end).
    body_x = r + rail_out - key_lip - 1;
    key_front = y_p - (rail_base + key_clear + key_wall) - jaw_travel - 1;
    s = is_undef(span) ? [-body_x, body_x] : span;
    assert(s[0] <= -body_x && s[1] >= body_x && depth < key_front - 2,
           "the block must be at least as wide at the wall as at the keys");
    jaw(circumference_in, true);
    difference() {
        union() {
            hull() {
                sd_box(s[0], s[1], -0.5, depth, 0, collar_h);
                sd_box(-body_x, body_x, key_front - 2, key_front, 0, collar_h);
            }
            sd_box(-body_x, body_x, key_front - 2, y_p - seam_half, 0, collar_h);
        }
        translate([0, y_p, -1]) scale([1, -1, 1])
            linear_extrude(collar_h + 2) polygon(half_arc((r + seat_c) / cos(90 / seat_segments)));
    }
}

module key_envelope(x0, x1, added_span, z0, z1) {
    yz_prism(x0, x1, [
        [-rail_span(z0) - added_span, z0], [rail_span(z0) + added_span, z0],
        [rail_span(z1) + added_span, z1], [-rail_span(z1) - added_span, z1]
    ]);
}

module pawl(angle) {
    translate([7, 0, 50]) rotate([0, -angle, 0]) translate([-7, 0, -50]) {
        sd_box(6, key_back, -8.5, -5.5, 16, 52);
        translate([0, -5.5, 0]) rotate([90, 0, 0]) linear_extrude(3)
            polygon([[6.2, 24.5], [6.2, 27], [0.65, 27], [0.65, 26]]);
    }
}

module draw_key(angle = 0) {
    difference() {
        key_envelope(-key_lip, key_back, key_clear + key_wall, 0, key_len);
        // Wider at the rail head, narrower at the open lips: slides down, but cannot pull off
        // sideways. Keep the original pawl cavity depth and the axial seating taper.
        eps = 0.01;
        union() {
            hull() {
                for (x = [-10, -eps])
                    key_envelope(x, x + eps, key_clear + (x + eps) * rail_flank_slope,
                                 -1, key_len + 1);
            }
            key_envelope(-eps, 2.2, key_clear, -1, key_len + 1);
        }
        // Both cuts remain away from the load-bearing lips of the key.
        sd_box(2, key_back + 1, -10, -4, 15, 50);
        sd_box(2, key_back + 1, -13, -1, 5, 15.2);  // reach under the free end of the pawl
    }
    pawl(angle);
}

module key_print() translate([0, 0, key_back]) rotate([0, 90, 0]) draw_key();

module placed_keys(circumference_in, depth = key_depth, angle = 0, sides = [-1, 1]) {
    r = round_pole_radius(circumference_in);
    for (s = sides) translate([s * (r + rail_out), pole_axis_y(circumference_in), depth])
        rotate([0, 0, s == 1 ? 0 : 180]) draw_key(angle);
}

module closed_jaws(circumference_in, travel = jaw_travel) {
    translate([0, travel, 0]) front_jaw(circumference_in);
    translate([0, -travel, 0]) jaw(circumference_in, false);
}

// For probe_round_post_mount.py and base_station_enclosure.scad, which `use` this file.
function round_collar_h() = collar_h;
function round_key_depth() = key_depth;
// Room a key needs from fully above the jaws down to seated, its pawl pressed (it swings up to
// 3 mm past the key's back), as [x, y, z] ranges: the +x key; the other is its mirror image.
function round_key_path(circumference_in) = let(
    xr = round_pole_radius(circumference_in) + rail_out, y_p = pole_axis_y(circumference_in),
    w = rail_base + key_clear + key_wall)
    [[xr - key_lip, xr + key_back + 3], [y_p - w, y_p + w], [key_depth, collar_h + key_len]];

// ---- strength estimate ------------------------------------------------------------------------
// Calculated, not measured: the assumed PETG strengths of mount_interface.scad and an assumed
// load split. The box and mast tip the clamp about the pole: the front jaw bears on the pole low
// down (centred a sixth of the collar up) and the keys pull the rear jaw onto it high up, over the
// top half of their engagement. Each key then carries T = M / (2 * lever) of a tipping moment M.
// The sections, as the T each one takes:
//  key: a side wall bends off the key's back across the layers (the keys print on their backs),
//       the rail pushing on it half a lip in from the lip;
//  rail: where a rail leaves its jaw, along the layers, notch factor 2;
//  collar: the jaw wall at the split, pulled off its centre line by the key, along the layers.
//       Until 2026-12-20 the front jaw's rails stood on this wall too, notched (factor 2) where
//       the saddle's block met it; now they grow out of the solid block.
function st_lever(h, top) = 0.75 * top - h / 6;
function st_key(tw, lip, top) = mi_s_il * tw * tw / (6 * (lip / 2 + 2.2)) * top / 2;
function st_rail(out, wall, base, lip, top) =
    let(x = seat_c + wall - out, s = base - top * rail_taper + x * rail_flank_slope - seam_half)
    mi_s_in * s * s / (12 * (-x - lip / 2)) * top / 2;
function st_collar(out, wall, lip, top, kt) =
    let(e = out - lip / 2 - seat_c - wall / 2, l_eff = top / 2)
    mi_s_in / (1 / (wall * l_eff) + 6 * e * kt / (l_eff * wall * wall));
// Moments (N mm) the keys, rails and collar take; the front jaw's weakest of rail and collar.
function st_moments(h, top, tw, out, wall, base, lip, front_kt) = let(m = 2 * st_lever(h, top)) [
    m * st_key(tw, lip, top), m * st_rail(out, wall, base, lip, top),
    m * st_collar(out, wall, lip, top, 1),
    m * min(st_rail(out, wall, base, lip, top), st_collar(out, wall, lip, top, front_kt))
];
st_old = st_moments(64, 50, 5, 19, 10, 17, 8.5, 2);   // 2026-12-12: the keys reached z = 50
st_new = st_moments(collar_h, key_len + key_depth, key_wall, rail_out, seat_wall, rail_base,
                    key_lip, 0);                       // solid front block: rails decide
// Design load: mount_interface.scad's box and mast, alone and with (a), 100 N down at the box
// centre.
st_box_arm = mi_box_v + pole_axis_y(pole_circumference_in);
st_dead = mi_W * st_box_arm + mi_mast_N * (mi_mast_v + pole_axis_y(pole_circumference_in));
st_a = st_dead + 100 * st_box_arm;
function st_nm(m) = round(m / 100) / 10;
function st_x(m) = round(m / st_a * 10) / 10;
echo(str("ROUND clamp, ", pole_circumference_in, " in pole, calculated N m each section takes, ",
         "2026-12-12 -> now: keys ", st_nm(st_old[0]), " -> ", st_nm(st_new[0]), ", rails ",
         st_nm(st_old[1]), " -> ", st_nm(st_new[1]), ", collar ", st_nm(st_old[2]), " -> ",
         st_nm(st_new[2]), ", front jaw ", st_nm(st_old[3]), " -> ", st_nm(st_new[3]),
         "; design load ", st_nm(st_dead), " N m, ", st_nm(st_a), " with 100 N on the box: keys x",
         st_x(st_old[0]), " -> x", st_x(st_new[0]), ", rails and collar x",
         st_x(min(st_new[1], st_new[2], st_new[3]))));
assert(st_new[0] >= 3 * st_a, "keys under 3 x the design load (they bend across the layers)");
assert(min(st_new[1], st_new[2], st_new[3]) >= 2 * st_a, "rails or collar under 2 x the design load");

if (part == "rear_print") jaw(pole_circumference_in, false);
else if (part == "key_print") key_print();
else if (part == "assembly") {
    color("SteelBlue") closed_jaws(pole_circumference_in);
    color("Orange") placed_keys(pole_circumference_in);
}
else assert(false, str("Unknown part: ", part));
