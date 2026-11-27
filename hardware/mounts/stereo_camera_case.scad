// Tower-mounted ELP B0CCXRVV48 case. FDM ASA/PETG, 0.4 mm nozzle.
// Camera enters along -Z in case coordinates; lens face is Z=0.
// Lens-base and component envelopes are first-article estimates.
include <enclosure_common.scad>
use <camera_mount.scad>
use <camera_tower.scad>
case_part = "body"; // body | lid | assembled | exploded
$fn = 90;

board = camera_board_outline_mm("stereo");
face = 2;
cover = 3.2;
inner = board + [1,1];
outer = [100,30]; // wider short axis preserves the rear seal around the USB socket recess
corner = 3;
gasket_inner = [82,22.5];
gasket_outer = gasket_inner + 2*[2.7,2.7]; // continuous groove for 2 mm silicone cord
gasket_depth = 1.55;
// Keep the screws outside the sealing loop, including the insert pilot radius.
cover_mid_bolts = [[0,-16.5],[0,16.5]];
cover_bolts = concat([for (x=[-46.5,46.5],y=[-7.5,7.5]) [x,y]],cover_mid_bolts);
cover_insert_pilot = 4; // match a 5 mm M3 heat-set insert and test pilot on scrap
cover_insert_depth = 5.5;
cover_boss_t = cover_insert_depth+2;
cover_boss_r = 3.5;
cable_port = 16; // mast entry for a split grommet; the rear cover no longer carries USB
tower_case_front_y = -70;
board_z = camera_stereo_projection() - camera_stereo_lens_proud();
seat_z = board_z - camera_stereo_base_depth();
board_t_max = camera_pcb_thickness_capacity_mm()[1];
back_z = board_z + board_t_max + 3;
// Camera-end position from the ELP product photo and user orientation. Plug
// dimensions are fitting capacities, not measurements of the supplied cable.
usb_plug_w = 12;
usb_plug_t = 8;
usb_axis_z = board_z-1.5;
usb_socket_y = 10.5; // local rear-load relief beyond the nominal 8.25 mm PCB edge
usb_turn_z = -58; // mounted Z: below the buttress before turning toward the mast
usb_bend_r = 8;
usb_lead_d = 4;
mast_entry_z = usb_turn_z-usb_bend_r;
mast_entry_y = -tower_od/2;
usb_axis_y = tower_case_front_y+usb_axis_z;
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

module usb_socket_recess() {
    translate([-usb_plug_w/2,inner[1]/2-0.1,usb_axis_z-usb_plug_t/2])
        cube([usb_plug_w,usb_socket_y-inner[1]/2+0.1,back_z-usb_axis_z+usb_plug_t/2+0.1]);
}

module usb_downward_passage() {
    // +Y in case coordinates is down on the tower. Keep the cut ahead of
    // the rear gasket and open its lower end through the central buttress.
    translate([-usb_plug_w/2-1,inner[1]/2-0.2,usb_axis_z-usb_plug_t/2-0.8])
        cube([usb_plug_w+2,stereo_tower_axis_z()-usb_turn_z+3,usb_plug_t+1.6]);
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
            // Short rear lugs carry the insert; sloped roots avoid full-depth ribs
            // and support the lugs when the lens face is on the print bed.
            for (p=cover_mid_bolts) {
                side = sign(p[1]);
                root_z = back_z-cover_boss_t;
                translate([p[0],p[1],root_z]) cylinder(r=cover_boss_r,h=cover_boss_t);
                scale([1,side,1])
                    translate([-2.6,0,0]) rotate([90,0,90])
                        linear_extrude(5.2) polygon([
                            [13.8,root_z-6], [19,root_z-0.8],
                            [19,root_z+0.8], [13.8,root_z+0.8]
                        ]);
            }
        }
        // Gasket groove is outside the PCB cavity and inside the cover bolts.
        translate([0,0,back_z-gasket_depth])
            linear_extrude(gasket_depth+0.02) gasket_track();
        for (p=cover_bolts)
            translate([p[0],p[1],back_z-cover_insert_depth])
                cylinder(d=cover_insert_pilot,h=cover_insert_depth+0.1);
        lens_locations() translate([0,0,-0.1])
            cylinder(d=camera_stereo_aperture_d(),h=seat_z+0.2);
        usb_socket_recess();
        usb_downward_passage();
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
    }
}

module reference_camera() {
    color("SeaGreen") centered_box([board[0], board[1], 1.6], board_z);
    color("Silver") translate([-4.2,5.5,board_z-3])
        cube([8.4,3.7,3]); // approximate edge-facing USB socket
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

// One uninterrupted upper tower: lower Pi spigot socket to terminal cap spigot.
module stereo_tower_spine() {
    h = camera_stereo_housing_h_mm;
    difference() {
        union() {
            translate([0,0,-camera_extension_mm]) {
                tower_joint_flange();
                tower_tube(camera_extension_mm+h);
            }
            translate([0,0,h-tower_flange_t]) tower_joint_flange();
            translate([0,0,h]) tower_spigot();
            // Wide tapered buttress spreads the cantilever load down the mast
            // front wall. Its bridge runs below the swept lid and center lug.
            underside = stereo_tower_axis_z()-outer[1]/2;
            root_w = tower_od-2;
            saddle_w = outer[0]-18;
            hull() {
                translate([-root_w/2,-tower_od/2-0.2,underside-59])
                    cube([root_w,tower_wall-0.8,53]);
                translate([-saddle_w/2,tower_case_front_y+2,underside-17])
                    cube([saddle_w,12,11]);
            }
            // Lap the saddle into the case floor ahead of the rear cover's
            // stops, below the PCB cavity, and behind the lens face.
            hull() {
                translate([-saddle_w/2,tower_case_front_y+2,underside-6.2])
                    cube([saddle_w,12,0.4]);
                translate([-saddle_w/2,tower_case_front_y+3,underside+2.3])
                    cube([saddle_w,8,0.2]);
            }
        }
        stereo_case_pose() usb_downward_passage();
        translate([0,mast_entry_y-1,mast_entry_z]) rotate([-90,0,0])
            cylinder(d=cable_port,h=tower_wall+2);
    }
}

module stereo_case_pose() {
    translate([0,tower_case_front_y,stereo_tower_axis_z()])
        rotate([-90,0,0]) children();
}

module stereo_integrated_body() {
    stereo_tower_spine();
    stereo_case_pose() case_body();
}

module stereo_case_on_tower(exploded=false) {
    color("#737e83") stereo_tower_spine();
    stereo_case_pose() stereo_case_view(exploded);
}

module stereo_mount_clearance() union() {
    // Exact straight sweeps of the cover, then the board after cover removal.
    intersection() {
        stereo_tower_spine();
        stereo_case_pose() minkowski() {
            rear_lid();
            translate([-0.001,-0.001,0]) cube([0.002,0.002,6]);
        }
    }
    intersection() {
        stereo_tower_spine();
        stereo_case_pose() centered_box([80,16.5,back_z+4],0);
    }
}

module stereo_cover_bore_clearance() intersection() {
    rear_lid();
    for (p=cover_bolts)
        translate([p[0],p[1],back_z-0.1]) cylinder(d=3,h=cover+0.2);
}

module stereo_usb_plug_clearance() intersection() {
    stereo_integrated_body();
    stereo_case_pose() {
        // Rigid plug: straight approach from below, terminating at the PCB edge.
        translate([-usb_plug_w/2,board[1]/2,usb_axis_z-usb_plug_t/2])
            cube([usb_plug_w,stereo_tower_axis_z()-usb_turn_z,usb_plug_t]);
        // Socket shell follows the board into the housing from the rear.
        translate([-4.5,board[1]/2,board_z-3.3])
            cube([9,1.75,back_z-board_z+8]);
    }
}

module stereo_cable_clearance() intersection() {
    stereo_integrated_body();
    union() {
        for (a=[0:5:85]) hull()
            for (b=[a,a+5]) {
                // Camera lead turns rearward below the brace, then down inside the mast.
                translate([0,usb_axis_y+usb_bend_r*(1-cos(b)),usb_turn_z-usb_bend_r*sin(b)])
                    sphere(d=usb_lead_d,$fn=16);
                translate([0,-usb_bend_r+usb_bend_r*sin(b),mast_entry_z-usb_bend_r*(1-cos(b))])
                    sphere(d=usb_lead_d,$fn=16);
            }
        translate([-usb_lead_d/2,usb_axis_y+usb_bend_r-0.1,mast_entry_z-usb_lead_d/2])
            cube([usb_lead_d,-usb_bend_r-usb_axis_y-usb_bend_r+0.2,usb_lead_d]);
        translate([0,0,-camera_extension_mm+1])
            cylinder(d=usb_lead_d,h=mast_entry_z-usb_bend_r+camera_extension_mm,$fn=16);
        // Check the plug also fits through the mast's grommet bore.
        translate([-usb_plug_w/2,mast_entry_y-2,mast_entry_z-usb_plug_t/2])
            cube([usb_plug_w,tower_wall+4,usb_plug_t]);
    }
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

if (case_part == "body")
    translate([0,0,tower_flange/2]) rotate([-90,0,0]) stereo_integrated_body();
else if (case_part == "lid") translate([0,0,back_z+cover]) rotate([180,0,0]) rear_lid();
else if (case_part == "assembled") stereo_case_on_tower();
else if (case_part == "exploded") stereo_case_view(true);
else assert(false,"Unknown stereo case part");
