// Tower-mounted ELP B0CCXRVV48 case. FDM ASA/PETG, 0.4 mm nozzle.
// Camera enters along -Z in case coordinates; lens face is Z=0.
// Lens-base and component envelopes are first-article estimates.
include <enclosure_common.scad>
use <camera_mount.scad>
use <camera_tower.scad>
case_part = "body"; // body | lid | adapter | assembled | exploded
$fn = 90;

board = camera_board_outline_mm("stereo");
face = 2;
cover = 3.2;
inner = board + [1,1];
outer = [100,26];
corner = 3;
gasket_inner = [82,18.5];
gasket_outer = gasket_inner + 2*[2.7,2.7]; // continuous groove for 2 mm silicone cord
gasket_depth = 1.55;
// Keep the screws outside the sealing loop, including the insert pilot radius.
cover_mid_bolts = [[0,-14.5],[0,14.5]];
cover_bolts = concat([for (x=[-46.5,46.5],y=[-7.5,7.5]) [x,y]],cover_mid_bolts);
cover_insert_pilot = 4; // match a 5 mm M3 heat-set insert and test pilot on scrap
cover_insert_depth = 5.5;
cover_boss_t = cover_insert_depth+2;
cover_boss_r = 3.5;
cable_port = 12.5;      // low-profile sealed split grommet, not a bare open slot
cable_y = 0;
mount_pitch = 68;
mount_z = 12;
mount_depth = 6.6;
mount_foot = [10, mount_depth+0.2, 12];
tower_case_front_y = -62;
deck_h = stereo_tower_axis_z() - outer[1]/2 - mount_depth;
mount_y = tower_case_front_y + mount_z;
board_z = camera_stereo_projection() - camera_stereo_lens_proud();
seat_z = board_z - camera_stereo_base_depth();
board_t_max = camera_pcb_thickness_capacity_mm()[1];
back_z = board_z + board_t_max + 3;
base = [camera_stereo_base_w(),camera_stereo_base_h()];
// PCB lands and bolt bosses are outside the optics. No fastening holes breach the cavity.

module rounded_outline(size, r) {
    offset(r=r) square(size-2*[r,r], center=true);
}

module gasket_track() difference() {
    rounded_outline(gasket_outer,2.7);
    rounded_outline(gasket_inner,1.2);
}

module centered_box(size, z) {
    translate([-size[0]/2,-size[1]/2,z]) cube(size);
}

module lens_locations() {
    for (x = [-1, 1]* (camera_stereo_baseline()/2)) translate([x,0,0]) children();
}

module base_fingers() {
    // Compliant ramps bear on the lens-base sides, never on the barrels or glass.
    for (side = [-1,1]) scale([side,1,1]) {
        x = base[0]/2;
        tip_z = board_z-0.8;
        translate([x+0.6,-2.7,face-0.02]) cube([1.2,5.4,tip_z+0.02-face]);
        hull() {
            translate([x-0.2,-2.7,tip_z-1.2]) cube([2,5.4,0.2]);
            translate([x+0.6,-2.7,tip_z]) cube([1.2,5.4,0.2]);
        }
    }
}

module case_mount_feet() {
    for (x=[-mount_pitch/2,mount_pitch/2])
        translate([x-mount_foot[0]/2,outer[1]/2-0.2,mount_z-mount_foot[2]/2])
            cube(mount_foot);
}

module case_body() {
    difference() {
        union() {
            difference() {
                linear_extrude(back_z) rounded_outline(outer,corner);
                // Square internal corners keep the nominal rectangular PCB insertable.
                centered_box([inner[0],inner[1],back_z-face+0.1],face);
            }
            lens_locations() {
                centered_box([base[0]+0.5,base[1]+0.5,seat_z-face+0.02],face-0.02);
                base_fingers();
            }
            case_mount_feet();
            // Short rear lugs carry the insert; sloped roots avoid full-depth ribs
            // and support the lugs when the lens face is on the print bed.
            for (p=cover_mid_bolts) {
                side = sign(p[1]);
                root_z = back_z-cover_boss_t;
                translate([p[0],p[1],root_z]) cylinder(r=cover_boss_r,h=cover_boss_t);
                scale([1,side,1])
                    translate([-2.6,0,0]) rotate([90,0,90])
                        linear_extrude(5.2) polygon([
                            [11.8,root_z-6], [17,root_z-0.8],
                            [17,root_z+0.8], [11.8,root_z+0.8]
                        ]);
            }
        }
        // Gasket groove is outside the PCB cavity and inside the cover bolts.
        translate([0,0,back_z-gasket_depth])
            linear_extrude(gasket_depth+0.02) gasket_track();
        for (p=cover_bolts)
            translate([p[0],p[1],back_z-cover_insert_depth])
                cylinder(d=cover_insert_pilot,h=cover_insert_depth+0.1);
        for (x=[-mount_pitch/2,mount_pitch/2])
            translate([x,outer[1]/2+mount_depth+0.02,mount_z]) rotate([90,0,0])
                cylinder(d=5.2,h=5.7); // match two 5 mm M4 heat-set inserts
        lens_locations() translate([0,0,-0.1])
            cylinder(d=camera_stereo_aperture_d(),h=seat_z+0.2);
        // No uncovered cable slot or catch windows in the case walls.
    }
}

module rear_lid() {
    difference() {
        union() {
            translate([0,0,back_z]) linear_extrude(cover) rounded_outline(outer,corner);
            for (p=cover_mid_bolts)
                translate([p[0],p[1],back_z]) cylinder(r=cover_boss_r,h=cover);
            // Backup stops near bare PCB ends; check the real board before installing.
            for (x=[-38.5,38.5],y=[-6.8,6.8])
                translate([x-1,y-0.8,board_z+board_t_max+0.3]) cube([2,1.6,2.8]);
        }
        for (p=cover_bolts)
            translate([p[0],p[1],back_z-0.1]) cylinder(d=3.4,h=cover+0.2);
        translate([0,cable_y,back_z-0.1]) cylinder(d=cable_port,h=cover+0.2);
    }
}

module reference_camera() {
    color("SeaGreen") centered_box([board[0], board[1], 1.6], board_z);
    lens_locations() {
        color("DimGray") centered_box([base[0],base[1],board_z-seat_z],seat_z);
        color("#252633") translate([0,0,-camera_stereo_lens_proud()])
            cylinder(d=camera_stereo_barrel_d_mm(),h=seat_z+camera_stereo_lens_proud());
        color("#425b80") translate([0,0,-camera_stereo_lens_proud()-0.02]) cylinder(d=5,h=0.03);
    }
}

module stereo_case_view(exploded=false) {
    color("#30798c") case_body();
    translate([0,0,exploded ? 13 : 0]) reference_camera();
    color("#6ca7ac") translate([0,0,exploded ? 25 : 0]) rear_lid();
}

module stereo_case_clearance() union() {
    // Exclude the zero-volume seam between the lid and the case rim.
    intersection() {
        case_body();
        intersection() { rear_lid(); centered_box([100,30,back_z-0.02],0); }
    }
    intersection() {
        case_body();
        centered_box([80,16.5,back_z+1-board_z],board_z);
    }
    intersection() {
        rear_lid();
        centered_box([80,16.5,3],board_z);
    }
    intersection() {
        case_body();
        for (x = [-30,30]) translate([x,0,-1]) cylinder(d=9,h=seat_z+1);
    }
}

// Captive between the stock extension and cap. The camera unbolts from the
// two forward arms without disturbing either mast joint or the cover seal.
module stereo_tower_adapter() {
    h = camera_stereo_housing_h_mm;
    difference() {
        union() {
            tower_joint_flange();
            tower_tube(h);
            translate([0,0,h-tower_flange_t]) tower_joint_flange();
            translate([0,0,h]) tower_spigot();
            for (s=[-1,1]) scale([s,1,1]) hull() {
                translate([24,-35,0]) cube([10,4,deck_h]);
                translate([mount_pitch/2-6,mount_y-6,0]) cube([12,12,deck_h]);
            }
        }
        // Connector opening below the upper flange, into the original hollow spine.
        translate([-11,-26,15]) cube([22,12,13]);
        for (x=[-mount_pitch/2,mount_pitch/2])
            translate([x,mount_y,-0.1]) cylinder(d=m4_clear,h=deck_h+0.2);
    }
}

module stereo_case_on_tower(exploded=false) {
    color("#737e83") stereo_tower_adapter();
    translate([0,tower_case_front_y,stereo_tower_axis_z()])
        rotate([-90,0,0]) stereo_case_view(exploded);
}

module stereo_mount_clearance() union() {
    // Ignore only the contact plane at the foot seats.
    intersection() {
        stereo_tower_adapter();
        translate([0,tower_case_front_y,stereo_tower_axis_z()+0.02])
            rotate([-90,0,0]) union() { case_body(); rear_lid(); }
    }
    for (x=[-mount_pitch/2,mount_pitch/2]) intersection() {
        stereo_tower_adapter();
        translate([x,mount_y,-1]) cylinder(d=4,h=deck_h+2);
    }
}

module stereo_cover_bore_clearance() intersection() {
    rear_lid();
    for (p=cover_bolts)
        translate([p[0],p[1],back_z-0.1]) cylinder(d=3,h=cover+0.2);
}

module stereo_seal_land_check() union() {
    // The nominal track must have uninterrupted floor and cover material.
    difference() {
        translate([0,0,back_z-gasket_depth-0.22])
            linear_extrude(0.2) gasket_track();
        case_body();
    }
    difference() {
        translate([0,0,back_z+0.02]) linear_extrude(0.2) gasket_track();
        rear_lid();
    }
}

module stereo_case_snap(index) {
    x = (index == 0 ? -1 : 1)*camera_stereo_baseline()/2;
    translate([x,0,0]) intersection() {
        base_fingers();
        centered_box([base[0],base[1],board_z-seat_z-0.02],seat_z+0.01);
    }
}

if (case_part == "body") case_body();
else if (case_part == "lid") translate([0,0,back_z+cover]) rotate([180,0,0]) rear_lid();
else if (case_part == "adapter") translate([0,0,tower_flange/2]) rotate([-90,0,0]) stereo_tower_adapter();
else if (case_part == "assembled") stereo_case_on_tower();
else if (case_part == "exploded") stereo_case_view(true);
else assert(false,"Unknown stereo case part");
