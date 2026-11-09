// Print-in-place (PIP) rod lock and joint primitives, shared by the throttle pushrod
// (throttle_77603/throttle_pushrod.scad) and the steering pushrods (pushrod.scad).
//
// Self-contained: no include, no top-level variables, no geometry at top level, so callers
// `use <pip_rod_joints.scad>` (root) or `use <../pip_rod_joints.scad>` (a subdirectory). Every
// size is passed in through one spec. Nothing here proves clamp force, holding force, friction,
// creep, wear life or vibration resistance: those are coupon and bench tests (TO MEASURE).
//
// PIP rules (checked on the exported mesh by pip_gate.py): every gap between two bodies is
// `gap` (0.4 mm), every body reaches the bed, and no face of one body that overhangs more than
// 45 degrees lies within 1 mm above another.
//
// =========================================================================================
// THE LOCK (one design for every rod lock): rigid over-centre lever + compliant far-wall jaw
// =========================================================================================
// Why it changed (2026-11-03). The previous lock stored its grip in 0.3 mm of rigid PETG
// interference plus a 0.3 mm bump: a +/-0.2 mm print error or a little creep erased it. The
// grip is now stored in the ELASTIC BEND of two springs, so print error and creep only move
// the clamp force along a spring line instead of deleting it.
//
//   lever side                         far side
//   cheek+pin -- lever lobe (flat) | MEMBER | pad -- tongue ~~~~~~ root (housing wall)
//
// * LEVER (rigid). Turns 90 degrees on two D-section pins standing inward from two cheeks on
//   the housing. Open (as printed) its arm lies radially on the bed. Closing, the lobe reaches
//   through a window in the near wall: its corner (radius rmax) passes the member about
//   `corner_deg` before closed, then the FLAT (distance hf, the wide flat bearing pad on the
//   lever side) lands. Closed, the arm rests on the housing face. The lobe pushes the member
//   across its side play onto the jaw's pads and on by `jaw_d` (1.2 mm nominal).
// * JAW (compliant, part of the housing body: no extra body). The wall opposite the lever is
//   cut into TWO cantilever TONGUES that run tangentially from roots at the housing's corners
//   to tips at the centre line, a `jaw_slit` slit between the tips. Each tip carries a PAD
//   (jaw_pad x tongue height, flush with the bore wall); the rest of each tongue is recessed
//   `jr` = jaw_d + jaw_m behind the pads' line, and so is the rest of the far wall over the
//   member's engagement (`jaw_depth`): only the pads ever touch the member. The pads' line is
//   the old bore line, so the open slide keeps its side play. Closing the lever bends both
//   tongues outward by jaw_d: that bend is the stored preload.
//   - Print-friendly by construction: the tongues stand on the bed at the mouth, their slits
//     are vertical or 45 degrees (V-shaped roof over both tongues), so nothing bridges or
//     droops; each roof slit ends in a round hole (the root fillet).
//   - In-plane bending: each tongue is a horizontal beam as printed (it bends in the layer
//     plane), so its bending stress runs along the layers, never across them.
//   - Tapered: the 45-degree roof makes each tongue c tall at the tip and c + a at the root,
//     so the root (highest moment) is the deepest section.
// * OVER-CENTRE VALLEY: the flat is the bottom of a valley between two corners: to open, the
//   lobe must lift the member a further `bump` against the jaw; rotating either way from closed
//   raises the jaw's deflection, so the closed lever is held, not balanced.
//
// Mechanics (beam theory, tongue tip load P, length a, tip height c, thickness t, E):
//   tongue height h(s) = c + s (s from the tip), J = a^2/2 - c a + c^2 ln((c + a)/c)
//   tip stiffness per tongue  k1 = E t^3 / (12 J);   jaw stiffness k = 2 k1
//   root bending strain at tip deflection d:  eps = a t d / (2 J (c + a))
//   clamp force N = k * jaw_d; friction grip (slide only) = 2 mu N (lobe face + pad faces).
// Assumptions (spec keys, all TO MEASURE on coupons): PETG E = 2000 MPa, yield 50 MPa
// (2.5 %), working-strain ceiling `eps_max` 2 %, PETG-on-PETG friction mu = 0.3.
// Tolerance: the closed deflection is jaw_d +/- 0.2 mm (a +/-0.2 mm print error anywhere in the
// loop); jaw_d = 1.2 keeps >= 1.0 mm at the low end. The corner adds `bump` transiently.
// pip_lock_summary(s) returns [k, N(jaw_d - 0.2), N(jaw_d), eps(jaw_d), eps(jaw_d + 0.2 + bump),
// lobe flat area, pad area] for the caller to echo; pip_lever_spec() asserts eps(jaw_d) <= eps_max.
//
// The callers' numbers (2026-11-03; beam theory and a rigid-lobe cam model, NOT measured):
//   lock (a x c x t mm)         k N/mm  N @1.0/1.2  eps @1.2 / peak  close / open at arm tip
//   throttle cam  19 x 40 x 3.6   367    367 / 441   1.64 / 2.33 %   33 N / 35 N (32 mm arm)
//   throttle B    19 x 30 x 3.6   299    299 / 358   1.61 / 2.28 %   32 N / 35 N (26 mm arm)
//   throttle A    19 x 24 x 3.4   217    217 / 260   1.49 / 2.11 %   22 N / 24 N (30 mm arm)
//   steering x2   18 x 32 x 3.0   209    209 / 251   1.51 / 2.13 %   15 N / 16 N (40 mm arm)
//   "peak" = jaw_d + 0.2 tolerance + bump, passed only while the corner goes over (transient).
//   Pins (D-section, cantilevered 3.5 mm into the lever) at the peak corner force: 9-13 MPa
//   bending, in the layer plane. Lobe flat 56-97 mm^2 and two pads 192-320 mm^2 per lock.
//   Friction-only lock (throttle cam): grip 2 mu N = 220-310 N at mu 0.3 vs the 185 N target.
//
// * TOOTH (optional, tooth_lt > 0): an annular sector under the arm, concentric with the pivot.
//   Closed, it passes through an arc window in the near wall into a pocket in the member. Its
//   flanks and the pocket's walls are arcs about the pivot, so it swings in without sweeping
//   the pocket and an axial load on the member is radial to the pivot: it cannot cam the
//   lever open. POSITIVE axial lock; load path member -> tooth -> the arc window's wall. The
//   tooth is sheared across a vertical plane as printed (within the layers).
// * FILLETS at every fail point: lever root (lobe to arm) and tooth root `fillet` radius, the
//   arc window relieved to match; pin root flared 45 degrees by `pin_fillet` with a matching
//   45-degree countersink on both mouths of the lever's bore (the 0.4 mm gap is kept normal to
//   every face).
// Pins: round at their sides (the clamp reaction is radial and bears there), flat top and
// bottom with 45-degree chamfers, in a round bore 0.4 mm larger: every overhang stays more than
// 1 mm from the other body as printed. Size pin_r for the peak corner force (see the callers).
//
// LEVER-LOCAL FRAME (all lever and jaw modules): origin on the pivot axis, which is lever-local
// y. +x is the outward normal of the clamped face (the member lies at -x, the bore centre at
// x = -xp). +z points toward the housing's MOUTH, which prints on the bed, so +z is DOWN as
// printed and the mouth plane is z = rb. rotate([0, phi, 0]) closes the lever: phi = 0 open
// (as printed), 90 closed. pip_at_lever() maps lever-local geometry onto a housing whose mouth
// is at z = mouth_z and faces +Z (mouth_dir = 1) or -Z (mouth_dir = -1), on side side_deg.
//
// Spec: pip_lever_spec(housing_half, bore_half, member_half, ...) -> key/value list (pip_get).
//   housing_half: lever-side outer face from the bore centre; far_half: far outer face (default
//   housing_half); side_half: tangential outer half-width at the jaw (default housing_half).
// Modules (lever-local unless stated):
//   pip_lever(s)                 lever body, open pose (filleted; tooth when tooth_lt > 0)
//   pip_lever_tooth(s)           the tooth alone (for withdrawal probes)
//   pip_lever_housing_adds(s)    cheeks + flared pins: UNION with the housing
//   pip_lever_housing_cuts(s)    clamp window (+ tooth arc window): SUBTRACT from the housing
//   pip_jaw_cuts(s)              jaw slits and reliefs: SUBTRACT from the housing
//   pip_jaw_tongues(s, closed)   both tongues + pads as printed (closed = bent jaw_d, probes)
//   pip_jaw_tongue(s, side, closed)  one of them (side +1 / -1)
//   pip_jaw_pads(s)              the two pads alone, as printed (preload probes)
//   pip_lever_pocket(s)          tooth pocket: SUBTRACT from the member at its SEATED pose
//   pip_at_lever(s, mouth_z, side_deg = 90, mouth_dir = 1) children
//   pip_lever_seat(s, side_deg = 90)  move a centred member to its locked pose (children)
//
// SQUARE SOCKET / SPIGOT helpers (axis z, mouth facing +Z at z = m):
//   pip_square(z0, z1, w), pip_rect(z0, z1, wx, wy), pip_square_frustum(z0, w0, z1, w1)
//   pip_socket_boss(m, boss_w, boss_len, tube_w)          outside: boss + 45-degree step
//   pip_rect_boss(m, wx, wy, boss_len, tube_w)            the same, rectangular
//   pip_socket_cavity(m, socket_w, straight, bore_w)     inside: socket + 45-degree pyramid
//   pip_spigot(m, spigot_w, insert, flare, tube_w)       spigot + 45-degree flare to the tube

// ---- Spec access ----------------------------------------------------------------------
function pip_get(s, k) =
    let(i = search([k], s)[0])
    assert(is_num(i), str("pip spec has no key ", k))
    s[i][1];

// ---- Jaw mechanics ----------------------------------------------------------------------
function pip_jaw_J(a, c) = a * a / 2 - c * a + c * c * ln((c + a) / c);
function pip_jaw_k(s) =
    2 * pip_get(s, "E") * pow(pip_get(s, "jt"), 3) / (12 * pip_jaw_J(pip_get(s, "ja"), pip_get(s, "jc")));
function pip_jaw_strain(s, d) =
    let(a = pip_get(s, "ja"), c = pip_get(s, "jc"))
    a * pip_get(s, "jt") * d / (2 * pip_jaw_J(a, c) * (c + a));
function pip_lock_summary(s) =
    let(k = pip_jaw_k(s), d = pip_get(s, "jaw_d"), b = pip_get(s, "bump"))
    [k, k * (d - 0.2), k * d, pip_jaw_strain(s, d), pip_jaw_strain(s, d + 0.2 + b),
     2 * sqrt(pow(pip_get(s, "rmax"), 2) - pow(pip_get(s, "hf"), 2)) * pip_get(s, "w"),
     2 * pip_get(s, "jp") * pip_get(s, "jc")];

// ---- Lock spec --------------------------------------------------------------------------
// member_half: half-width of the clamped member (side play = bore - member).
// pivot_out:   pivot axis beyond the lever-side housing face.
function pip_lever_spec(housing_half, bore_half, member_half, pivot_out = 3, arm = 30,
                        width = 12, pin_r = 4, gap = 0.4, jaw_d = 1.2, bump = 0.3,
                        cheek_t = 4.5, cheek_wall = 2.6, roof = 1.2, pin_len = 3.5,
                        tooth_lt = 0, tooth_w = 4.5, pocket_d = 2.8, tooth_clear = 0.8,
                        far_half = undef, side_half = undef,
                        jaw_a = 18, jaw_c = 24, jaw_t = 3.2, jaw_m = 0.4, jaw_pad = 4,
                        jaw_slit = 0.8, jaw_tip = 0.5, jaw_depth = 0, fillet = 1.0,
                        pin_fillet = 0.8, E = 2000, eps_max = 0.02) =
    let(W = housing_half, B = bore_half, F = member_half, clr = B - F,
        Wf = is_undef(far_half) ? W : far_half,
        Wt = is_undef(side_half) ? W : side_half,
        seat = clr + jaw_d,
        jaw_r = jaw_d + jaw_m,           // pad stand-out = far-wall relief behind the member
        xp = W + pivot_out,
        ro = xp - F - gap,
        hf = xp - F + seat + gap,
        rmax = hf + bump,
        R = pin_r + gap,
        // Pin flats: every bore face overhanging > 45 degrees stays >= 1 mm above the pin,
        // every pin face overhanging > 45 degrees >= 1 mm above the bore's floor.
        pin_flat = R * cos(45) - 1.1,
        pin_x0 = sqrt(R * R - pow(pin_flat + 1.15, 2)) - 0.1,
        td = W - (F - seat - pocket_d + tooth_clear),
        s0 = [["W", W], ["B", B], ["F", F], ["clr", clr], ["seat", seat], ["jaw_d", jaw_d],
              ["Wf", Wf], ["Wt", Wt], ["xp", xp], ["ro", ro], ["hf", hf], ["rmax", rmax],
              ["zlo", W - xp], ["rb", rmax], ["arm", arm], ["w", width], ["gap", gap],
              ["pin_r", pin_r], ["pin_bore_r", R], ["pin_flat", pin_flat], ["pin_x0", pin_x0],
              ["pin_len", pin_len], ["cheek_t", cheek_t], ["cheek_wall", cheek_wall],
              ["roof", roof], ["tooth_lt", tooth_lt], ["tooth_w", tooth_w],
              ["pocket_d", pocket_d], ["td", td], ["corner_deg", acos(hf / rmax)],
              ["bump", bump], ["ja", jaw_a], ["jc", jaw_c], ["jt", jaw_t], ["jr", jaw_r],
              ["jp", jaw_pad], ["js", jaw_slit], ["jtip", jaw_tip], ["jdepth", jaw_depth],
              ["fl", fillet],
              ["pf", pin_fillet], ["pc", pin_fillet + 0.1], ["E", E], ["eps_max", eps_max]])
    assert(B > F && W > B && Wf > B, "pip lock: need housing > bore > member")
    assert(ro > R + 2, "pip lock: the lobe must wrap its pin bore (raise pivot_out)")
    assert(hf - R - pin_fillet - 0.1 > 3, "pip lock: lobe wall over the bore too thin")
    assert(pin_flat > 0.5 && pin_x0 > 0.5, "pip lock: pin too small for its gap")
    assert(tooth_lt == 0 || tooth_lt + tooth_w / 2 < arm - 2, "pip lock: tooth past the arm")
    assert(tooth_lt == 0 || tooth_lt - tooth_w / 2 - gap - fillet > rmax,
           "pip lock: tooth too close to the lobe")
    assert(tooth_lt == 0 || td > W - B + 1, "pip lock: the tooth must reach the member")
    assert(jaw_tip + jaw_a + 1.5 <= Wt, "pip lock: jaw roots must stay inside the side walls")
    assert(jaw_tip + jaw_pad <= F - 1, "pip lock: jaw pads must bear on the member's face")
    assert(B + jaw_r + jaw_t <= Wf, "pip lock: jaw tongue thicker than the far wall")
    assert(jaw_slit >= 0.6, "pip lock: jaw slits under 0.6 mm can fuse (a dead spring)")
    assert(jaw_d >= 1.2, "pip lock: closed jaw deflection must stay >= 1.0 mm at -0.2 mm")
    assert(pip_jaw_strain(s0, jaw_d) <= eps_max, "pip lock: jaw over its working strain")
    s0;

// ---- Lever: 2D profiles in the lever plane (x, z) ------------------------------------------
module pip_prism(w) {
    rotate([90, 0, 0]) linear_extrude(height = w, center = true) children();
}
module pip_annulus_2d(r1, r2) {
    difference() {
        circle(r = r2, $fn = 240);
        circle(r = r1, $fn = 240);
    }
}
module pip_lever_2d(s) {
    ro = pip_get(s, "ro"); hf = pip_get(s, "hf"); rm = pip_get(s, "rmax");
    zl = pip_get(s, "zlo"); rb = pip_get(s, "rb");
    union() {
        // Lobe: open face at x = -ro, flat at z = -hf (faces the member when closed), corner
        // on the circle rmax between them.
        intersection() {
            circle(r = rm, $fn = 120);
            translate([-ro, -hf]) square([2 * rm, 2 * rm]);
        }
        // Arm: its z = zlo face rests on the housing when closed; its z = rb face is the bed.
        translate([0, zl]) square([pip_get(s, "arm"), rb - zl]);
        // Filler between the lobe and the bed.
        translate([-ro, 0]) square([ro + 0.01, rb]);
    }
}
// The whole lever outline, every concave corner (lobe to arm, tooth to arm) filleted.
module pip_lever_body_2d(s) {
    f = pip_get(s, "fl");
    offset(r = -f) offset(delta = f) union() {
        pip_lever_2d(s);
        if (pip_get(s, "tooth_lt") > 0) pip_tooth_2d(s);
    }
}
// The lever's bore: round, so its seat on the pin is round in every pose.
module pip_bore_2d(s) {
    circle(r = pip_get(s, "pin_bore_r"), $fn = 48);
}
// The cheek pin: round at its sides (where the clamp reaction bears when closed), flat top
// and bottom at +/- pin_flat, 45-degree chamfers under it.
module pip_pin_2d(s) {
    r = pip_get(s, "pin_r"); f = pip_get(s, "pin_flat"); x0 = pip_get(s, "pin_x0");
    intersection() {
        circle(r = r, $fn = 48);
        translate([-2 * r, -f]) square([4 * r, 2 * f]);
        polygon([[-x0 - 4 * r, f - 4 * r], [-x0, f], [x0, f], [x0 + 4 * r, f - 4 * r]]);
    }
}
module pip_tooth_2d(s) {
    lt = pip_get(s, "tooth_lt"); w = pip_get(s, "tooth_w"); td = pip_get(s, "td");
    intersection() {
        pip_annulus_2d(lt - w / 2, lt + w / 2);
        translate([0, pip_get(s, "zlo") - td]) square([2 * (lt + w), td + 0.01]);
    }
}

// ---- Lever: solids (lever-local) ---------------------------------------------------------------
module pip_lever(s) {
    w = pip_get(s, "w"); R = pip_get(s, "pin_bore_r"); c = pip_get(s, "pc");
    difference() {
        pip_prism(w) pip_lever_body_2d(s);
        pip_prism(w + 2) pip_bore_2d(s);
        // 45-degree countersinks on both bore mouths: room for the pins' flared roots.
        for (side = [-1, 1])
            translate([0, side * (w / 2 - c), 0]) rotate([side > 0 ? -90 : 90, 0, 0])
                cylinder(r1 = R, r2 = R + c + 0.02, h = c + 0.02, $fn = 48);
    }
}
module pip_lever_tooth(s) {
    pip_prism(pip_get(s, "w")) pip_tooth_2d(s);
}
module pip_lever_housing_adds(s) {
    w = pip_get(s, "w"); g = pip_get(s, "gap"); ct = pip_get(s, "cheek_t");
    rb = pip_get(s, "rb"); f = pip_get(s, "pf");
    xf = pip_get(s, "W") - pip_get(s, "xp");       // the housing face, lever-local
    y0 = w / 2 + g;
    x0 = xf - 1;
    x1 = pip_get(s, "pin_bore_r") + pip_get(s, "cheek_wall");
    z0 = -x1;
    for (side = [-1, 1]) {
        // Cheek: its bed end rises at 45 degrees from 0.5 mm above the mouth face inside the
        // housing wall, so it is self-supporting and none of its outline lies on the mouth
        // face or on the window's side planes (coincident outlines leave zero-area triangles).
        intersection() {
            translate([x0, side > 0 ? y0 : -y0 - ct, z0]) cube([x1 - x0, ct, rb - z0]);
            translate([0, side * (y0 + ct / 2), 0]) pip_prism(ct + 2)
                polygon([[x0 - 1, z0 - 1], [x1 + 1, z0 - 1],
                         [x1 + 1, rb - 0.5 - (x1 + 1 - x0)], [x0 - 1, rb + 0.5]]);
        }
        pin_y1 = y0 + 0.5;                       // rooted 0.5 mm into the cheek
        pin_y0 = w / 2 - pip_get(s, "pin_len");
        translate([0, side * (pin_y0 + pin_y1) / 2, 0])
            pip_prism(pin_y1 - pin_y0) pip_pin_2d(s);
        // Pin root fillet: the pin's section grown by f at the cheek face, back to nominal
        // f inside: a 45-degree flare (no horizontal overhang).
        hull() {
            translate([0, side * (y0 + 0.25), 0]) pip_prism(0.5) offset(delta = f) pip_pin_2d(s);
            translate([0, side * (y0 - f + 0.005), 0]) pip_prism(0.01) pip_pin_2d(s);
        }
    }
}
// The tooth's swing shell (an annulus about the pivot, closed side z < 0) widened by the
// gap, between lever-local x0 and x1; near the face (x1) widened again for the root fillet.
module pip_tooth_shell(s, x0, x1, relief = 0) {
    lt = pip_get(s, "tooth_lt"); w = pip_get(s, "tooth_w"); g = pip_get(s, "gap");
    yw = pip_get(s, "w") / 2 + g;
    intersection() {
        pip_prism(2 * yw) pip_annulus_2d(lt - w / 2 - g, lt + w / 2 + g);
        translate([x0, -yw - 1, -(lt + w + 5)]) cube([x1 - x0, 2 * yw + 2, lt + w + 5]);
    }
    if (relief > 0) intersection() {
        pip_prism(2 * yw)
            pip_annulus_2d(lt - w / 2 - g - relief, lt + w / 2 + g + relief);
        translate([x1 - relief - g, -yw - 1, -(lt + w + 5)])
            cube([relief + g + 1, 2 * yw + 2, lt + w + 5]);
    }
}
module pip_lever_housing_cuts(s) {
    g = pip_get(s, "gap"); xp = pip_get(s, "xp"); f = pip_get(s, "fl");
    yw = pip_get(s, "w") / 2 + g;
    x0 = pip_get(s, "B") - 1 - xp;
    x1 = pip_get(s, "W") + 0.01 - xp;
    ztop = -(pip_get(s, "hf") + pip_get(s, "roof"));
    translate([x0, -yw, ztop]) cube([x1 - x0, 2 * yw, pip_get(s, "rb") + 1 - ztop]);
    if (pip_get(s, "tooth_lt") > 0) pip_tooth_shell(s, x0, x1, f);
}
// The tooth pocket, in lever-local coordinates of the SEATED member.
module pip_lever_pocket(s) {
    pip_tooth_shell(s, pip_get(s, "F") - pip_get(s, "seat") - pip_get(s, "pocket_d")
                       - pip_get(s, "xp"),
                    pip_get(s, "W") - pip_get(s, "xp"));
}

// ---- Jaw (lever-local; the far wall is at x = -xp - B .. -xp - Wf) ---------------------------
// (y, z) outline of one tongue (y > 0 side), its tip at y = jtip, 45-degree top rising to the
// root at y = jtip + ja; runs on 1 mm past the root into the wall and 1 mm past the mouth.
module pip_tongue_yz(s, y1) {
    rb = pip_get(s, "rb"); c = pip_get(s, "jc"); t0 = pip_get(s, "jtip");
    ya = t0 + pip_get(s, "ja");
    intersection() {
        polygon([[t0, rb + 1], [ya + 1, rb + 1], [ya + 1, rb - c - (ya + 1 - t0)], [t0, rb - c]]);
        translate([t0, -500]) square([y1 - t0, 1000]);
    }
}
// Lift a (y, z) outline into lever-local space between x0 and x1.
module pip_yz_slab(x0, x1) {
    translate([x0, 0, 0]) rotate([90, 0, 90]) linear_extrude(height = x1 - x0) children();
}
// One tongue with its pad (+y side). As a cut it runs 1 mm past the mouth and the root; for
// the probes (clip) it stops at the mouth plane.
module pip_jaw_half(s, pads_only = false, clip = false) {
    xb = -pip_get(s, "xp") - pip_get(s, "B");
    xi = xb - pip_get(s, "jr");
    xo = xi - pip_get(s, "jt");
    big = pip_get(s, "jtip") + pip_get(s, "ja") + 1;
    intersection() {
        union() {
            if (!pads_only) pip_yz_slab(xo, xi + 0.01) pip_tongue_yz(s, big);
            pip_yz_slab(pads_only ? xi : xi - 0.01, xb)
                pip_tongue_yz(s, pip_get(s, "jtip") + pip_get(s, "jp"));
        }
        if (clip) translate([-500, -500, -1000]) cube([1000, 1000, 1000 + pip_get(s, "rb")]);
    }
}
// One tongue (side +1 or -1). Closed: turned about its root so every pad point has moved
// >= jaw_d away from the member (a rigid stand-in for the bent tongue, for the probes).
module pip_jaw_tongue(s, side = 1, closed = false) {
    ya = pip_get(s, "jtip") + pip_get(s, "ja");
    xr = -pip_get(s, "xp") - pip_get(s, "B") - pip_get(s, "jr") - pip_get(s, "jt") / 2;
    ang = closed ? atan(pip_get(s, "jaw_d") / (pip_get(s, "ja") - pip_get(s, "jp"))) : 0;
    mirror([0, side > 0 ? 0 : 1, 0])
        translate([xr, ya, 0]) rotate([0, 0, -ang]) translate([-xr, -ya, 0])
            pip_jaw_half(s, clip = true);
}
module pip_jaw_tongues(s, closed = false) {
    for (side = [-1, 1]) pip_jaw_tongue(s, side, closed);
}
module pip_jaw_pads(s) {
    for (m = [0, 1]) mirror([0, m, 0]) pip_jaw_half(s, pads_only = true, clip = true);
}
// What to subtract from the housing: the jaw zone (far wall over |y| <= root, from past the
// mouth up to a V roof one slit above the tongues) less the tongues and pads; plus a hole
// ending each roof slit at its root (the root fillet: a diamond, so its roof is 45 degrees).
module pip_jaw_cuts(s) {
    rb = pip_get(s, "rb"); c = pip_get(s, "jc"); t0 = pip_get(s, "jtip");
    ya = t0 + pip_get(s, "ja"); sv = pip_get(s, "js") * sqrt(2);
    x0 = -pip_get(s, "xp") - pip_get(s, "Wf") - 1;
    x1 = -pip_get(s, "xp") - pip_get(s, "B") + 0.01;
    zt = function(y) rb - c - sv - (y - t0);
    difference() {
        pip_yz_slab(x0, x1)
            polygon([[-ya, rb + 1], [ya, rb + 1], [ya, zt(ya)], [0, zt(0)], [-ya, zt(ya)]]);
        for (m = [0, 1]) mirror([0, m, 0]) pip_jaw_half(s);
    }
    for (side = [-1, 1])
        translate([x0, side * (ya - 0.2), zt(ya) + sv / 2])
            rotate([0, 90, 0]) rotate([0, 0, 45]) cylinder(r = pip_get(s, "js") * 1.2, h = x1 - x0, $fn = 4);
    // Far-wall relief over the member's whole engagement (jdepth from the mouth): the rigid
    // wall stands jr behind the pads' line, so the locked member (jaw_d past that line) bears
    // on the pads only; its deep end closes at 45 degrees (prints without a ledge).
    jr = pip_get(s, "jr"); B = pip_get(s, "B"); xb = -pip_get(s, "xp") - B;
    if (pip_get(s, "jdepth") > 0)
        hull() {
            translate([xb - jr, -B, rb - pip_get(s, "jdepth")]) cube([jr + 0.01, 2 * B, pip_get(s, "jdepth") + 1]);
            translate([xb, -B, rb - pip_get(s, "jdepth") - jr]) cube([0.01, 2 * B, 0.01]);
        }
}

module pip_at_lever(s, mouth_z, side_deg = 90, mouth_dir = 1) {
    translate([0, 0, mouth_z]) rotate(mouth_dir > 0 ? [0, 0, 0] : [180, 0, 0])
        rotate([0, 0, side_deg]) translate([pip_get(s, "xp"), 0, -pip_get(s, "rb")])
            children();
}
// The closed lever pushes its member across its side play and on by jaw_d into the jaw.
module pip_lever_seat(s, side_deg = 90) {
    translate(-pip_get(s, "seat") * [cos(side_deg), sin(side_deg), 0]) children();
}

// ---- Square socket / spigot -------------------------------------------------------------------
module pip_square(z0, z1, w) {
    translate([-w / 2, -w / 2, z0]) cube([w, w, z1 - z0]);
}
module pip_rect(z0, z1, wx, wy) {
    translate([-wx / 2, -wy / 2, z0]) cube([wx, wy, z1 - z0]);
}
module pip_square_frustum(z0, w0, z1, w1) {
    hull() {
        translate([0, 0, z0]) linear_extrude(height = 0.01) square(w0, center = true);
        translate([0, 0, z1 - 0.01]) linear_extrude(height = 0.01) square(w1, center = true);
    }
}
// Boss outside: boss_w square from m - boss_len to the mouth m, then a 45-degree step down to
// the tube (self-supporting with the mouth on the bed).
module pip_socket_boss(m, boss_w, boss_len, tube_w) {
    pip_rect_boss(m, boss_w, boss_w, boss_len, tube_w);
}
module pip_rect_boss(m, wx, wy, boss_len, tube_w) {
    step = (max(wx, wy) - tube_w) / 2;
    pip_rect(m - boss_len, m, wx, wy);
    hull() {
        pip_rect(m - boss_len, m - boss_len + 0.01, wx, wy);
        pip_rect(m - boss_len - step, m - boss_len - step + 0.01, tube_w, tube_w);
    }
}
// Socket inside: socket_w square from the mouth to depth `straight`, then a 45-degree pyramid
// down to the bore (the spigot's end corner seats on it).
module pip_socket_cavity(m, socket_w, straight, bore_w) {
    pip_square(m - straight, m + 1, socket_w);
    pip_square_frustum(m - straight - (socket_w - bore_w) / 2, bore_w, m - straight + 0.01, socket_w);
}
// Spigot: spigot_w square from m - insert to the mouth, then a 45-degree flare to the tube.
module pip_spigot(m, spigot_w, insert, flare, tube_w) {
    pip_square(m - insert, m, spigot_w);
    pip_square_frustum(m - 0.01, spigot_w, m + flare, tube_w);
}
