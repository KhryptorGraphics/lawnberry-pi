// Mount half of the tool-less post-mount interface: the SADDLE the base-station box drops onto.
// The post clamp (post_mount.scad) does `use <mount_saddle.scad>` and builds on the saddle's rear
// wall. The numbers AND the saddle() module live in mount_interface.scad, which the enclosure also
// includes, so the two halves cannot drift apart. Contract: MOUNT_INTERFACE.md.
//
// saddle(back_y = 0, leaf = true): the saddle in BOX coordinates, for a box whose back wall outer
//   face is at y = back_y (the enclosure's Do: 117, coupon 79). x centre 0, box floor underside
//   z = 0, so the saddle floor is z = -sd_tf..0. Prints floor-down as it stands, no supports.
// part = "saddle_print" (on the bed) | "saddle" | "saddle_noleaf" (probe)
part = "saddle_print";
coupon = false;              // true: the small test saddle for the coupon's short hanger
include <mount_interface.scad>

$fn = 48;

if (part == "saddle_print") translate([0, 0, sd_tf]) saddle(0);
else if (part == "saddle") saddle(0);
else if (part == "saddle_noleaf") saddle(0, leaf = false);
