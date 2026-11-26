// Raspberry Pi Camera Module 2 (RPI-CAM-V2_1). FDM ASA, 0.4 mm nozzle.
// The board mounts to the removable lens plate. CSI leaves the bay through the mast.
include <enclosure_common.scad>
use <camera_tower.scad>

pi_part = "body"; // body | cover
$fn = 72;
plate_t = 2.4;
cover_seat = 3.2;
outer = [42,40];
pocket = [26,27];
gasket_w = 2.1;
gasket_d = 1.15; // 1.5 mm silicone cord, nominal 23% compression at flat seating
lens_hole = 10.4;
front_y = -65;
axis_z = camera_housing_h/2;
center_x = -2.469; // rectangle center relative to the published lens axis
cover_points = [for (x=[-17,17],y=[-16,16]) [x+center_x,y]];
// Vendor drawing coordinates transformed to lens origin, connector on +X.
pcb_points = [for (x=[2,14.5],y=[2,23]) [x-14.4,y-12.5]];

module pi_outline(size,r) {
    translate([center_x,0]) offset(r=r) square(size-2*[r,r],center=true);
}

module pi_gasket_track() difference() {
    pi_outline([27,28]+2*[gasket_w,gasket_w],3.6);
    pi_outline([27,28],1.5);
}

module pi_service_plate() difference() {
    union() {
        linear_extrude(plate_t) pi_outline(outer,3);
        for (p=pcb_points)
            translate([p[0],p[1],plate_t-0.1]) cylinder(d=4,h=cover_seat-plate_t+0.1);
    }
    for (p=pcb_points)
        translate([p[0],p[1],0.9]) cylinder(d=1.6,h=cover_seat-0.8);
    for (p=cover_points)
        translate([p[0],p[1],-0.1]) cylinder(d=3.4,h=plate_t+0.2);
    translate([0,0,-0.1]) cylinder(d=lens_hole,h=plate_t+0.2);
    // Exterior flare also clears a barrel whose face isn't quite proud.
    translate([-4.65,-4.65,-0.1]) cube([9.3,9.3,plate_t+0.2]);
    translate([0,0,-0.02]) cylinder(d1=12.4,d2=lens_hole,h=1.02);
}

module pi_case_frame() difference() {
    union() {
        translate([0,0,plate_t]) linear_extrude(12) pi_outline(outer,3);
        hull() {
            translate([0,0,12.4]) linear_extrude(2) pi_outline(outer,3);
            translate([0,0,39.5]) linear_extrude(2) pi_outline([36,29],2);
        }
    }
    translate([0,0,plate_t-0.02]) linear_extrude(15) pi_outline(pocket,0.4);
    translate([0,0,plate_t-0.02]) linear_extrude(gasket_d+0.02) pi_gasket_track();
    for (p=cover_points)
        translate([p[0],p[1],plate_t-0.1]) cylinder(d=4,h=5.6);
    // Continuous 20 × 8 mm ribbon path from the bay into the mast. No outward slit.
    translate([-10,-4,15]) cube([20,8,38]);
}

module pi_case_pose() {
    translate([0,front_y,axis_z]) rotate([-90,0,0]) children();
}

module pi_station_body() difference() {
    union() {
        tower_tube(camera_housing_h);
        tower_joint_flange();
        translate([0,0,camera_housing_h-tower_flange_t]) tower_joint_flange();
        translate([0,0,camera_housing_h]) tower_spigot();
        pi_case_pose() pi_case_frame();
    }
    pi_case_pose() translate([-10,-4,15]) cube([20,8,38]);
}

module pi_camera_reference() {
    color("SeaGreen") translate([0,0,cover_seat])
        linear_extrude(1) pi_outline([23.862,25],2);
    color("#303743") translate([-4.25,-4.25,-0.2]) cube([8.5,8.5,cover_seat+0.2]);
    color("#465771") translate([0,0,-0.23]) cylinder(d=5,h=0.04);
}

module pi_station_view(exploded=false, show_camera=true) {
    color("#30798c") pi_station_body();
    pi_case_pose() translate([0,0,exploded ? -22 : 0]) {
        color("#6ca7ac") pi_service_plate();
        if(show_camera) pi_camera_reference();
    }
}

module pi_interface_clearance() union() {
    // Vendor board envelope sweeps out through the front; exclude seal mating plane.
    intersection() {
        pi_case_frame();
        translate([0,0,-30]) linear_extrude(cover_seat+31) pi_outline([23.862,25],2);
    }
    intersection() {
        pi_service_plate();
        for(p=cover_points) translate([p[0],p[1],-0.2]) cylinder(d=3,h=plate_t+0.4);
    }
    intersection() {
        pi_service_plate();
        translate([-4.25,-4.25,-0.3]) cube([8.5,8.5,plate_t+0.6]);
    }
    intersection() {
        pi_station_body();
        pi_case_pose() translate([-9,-3.5,8]) cube([18,7,44]);
    }
}

module pi_ribbon_clearance() intersection() {
    pi_station_body();
    union() {
        // 18 mm ribbon/connector width through the neck; 6 mm ribbon bend
        // radius into the vertical trunk, with 1 mm thickness allowance.
        translate([-9,front_y+8,axis_z-0.5])
            cube([18,-9-front_y-8,1]);
        for (a=[0:5:85]) hull()
            for (b=[a,a+5])
                translate([0,-9+6*sin(b),axis_z-6+6*cos(b)])
                    rotate([-b,0,0]) cube([18,0.2,1],center=true);
        translate([-9,-3.5,0.1]) cube([18,1,axis_z-6]);
    }
}

module pi_seal_land_check() union() {
    difference() {
        translate([0,0,plate_t+gasket_d+0.02]) linear_extrude(0.2) pi_gasket_track();
        pi_case_frame();
    }
    difference() {
        translate([0,0,plate_t-0.22]) linear_extrude(0.2) pi_gasket_track();
        pi_service_plate();
    }
}

if(pi_part=="body") translate([0,0,tower_flange/2]) rotate([-90,0,0]) pi_station_body();
else if(pi_part=="cover") pi_service_plate();
else assert(false,"Unknown Pi Camera 2 part");
