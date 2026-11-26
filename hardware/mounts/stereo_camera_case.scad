// Standalone ELP B0CCXRVV48 enclosure. FDM ASA or PETG, 0.4 mm nozzle.
// Camera enters along -Z; lens face is Z=0. Both parts export flat on their outer face.
// Lens-mount bases and rear component depth are first-article envelopes, not vendor tolerances.
use <camera_mount.scad>
case_part = "body"; // body | lid | assembled | exploded
$fn = 90;

board = camera_board_outline_mm("stereo");
wall = 2.2;
end_wall = 3.1; // holds the lid catches without adding external ears
face = 2;
cover = 1.6;
inner = board + [1,1];
outer = inner + 2*[end_wall,wall];
corner = 2;
board_z = camera_stereo_projection() - camera_stereo_lens_proud();
seat_z = board_z - camera_stereo_base_depth();
board_t_max = camera_pcb_thickness_capacity_mm()[1];
back_z = board_z + board_t_max + 3;
base = [camera_stereo_base_w(),camera_stereo_base_h()];
usb_opening = [13,8]; // cable/plug-neck envelope; route with the lid off
clip_w = 5.6;
clip_in = inner[0]/2 + 0.3;
clip_t = 1.2;
clip_z = board_z - 1;
catch_z = clip_z + 2;
catch_overlap = 0.45;
clip_channel = 0.2;

module rounded_outline(size, r) {
    offset(r=r) square(size-2*[r,r], center=true);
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
        }
        lens_locations() translate([0,0,-0.1])
            cylinder(d=camera_stereo_aperture_d(),h=seat_z+0.2);
        translate([-usb_opening[0]/2,inner[1]/2-0.1,back_z-usb_opening[1]])
            cube([usb_opening[0],wall+0.2,usb_opening[1]+0.1]);
        for (side = [-1,1]) scale([side,1,1]) {
            // Internal guide plus through-wall catch/release window.
            translate([inner[0]/2-0.1,-clip_w/2-clip_channel,clip_z-0.25])
                cube([clip_in+clip_t+clip_channel-inner[0]/2+0.1,
                      clip_w+2*clip_channel,back_z-clip_z+0.35]);
            translate([inner[0]/2-0.1,-clip_w/2-clip_channel,clip_z-0.25])
                cube([end_wall+0.2,clip_w+2*clip_channel,catch_z-clip_z+0.45]);
        }
    }
}

module lid_clips() {
    for (side = [-1,1]) scale([side,1,1]) {
        translate([clip_in,-clip_w/2,clip_z]) cube([clip_t,clip_w,back_z-clip_z+0.1]);
        hull() {
            translate([clip_in,-clip_w/2,clip_z]) cube([clip_t,clip_w,0.1]);
            translate([clip_in,-clip_w/2,catch_z-0.2])
                cube([clip_t+clip_channel+catch_overlap,clip_w,0.2]);
        }
    }
}

module rear_lid() {
    translate([0,0,back_z]) linear_extrude(cover) rounded_outline(outer,corner);
    lid_clips();
    // Backup stops near the PCB ends. Leave the connector and rear components clear.
    for (x = [-38.5,38.5], y = [-6.8,6.8])
        translate([x-1,y-0.8,board_z+board_t_max+0.3]) cube([2,1.6,2.8]);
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

module stereo_case_catch(side) intersection() {
    // A straight withdrawal must intersect each relaxed catch ledge.
    case_body();
    translate([0,0,0.5]) lid_clips();
    translate([side < 0 ? -outer[0] : 0,-outer[1],0])
        cube([outer[0],2*outer[1],back_z]);
}

if (case_part == "body") case_body();
else if (case_part == "lid") translate([0,0,back_z+cover]) rotate([180,0,0]) rear_lid();
else if (case_part == "assembled") stereo_case_view();
else if (case_part == "exploded") stereo_case_view(true);
else assert(false,"Unknown standalone stereo case part");
