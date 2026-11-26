// Front-service Pi Camera 2 below the one-piece upper stereo tower.
include <enclosure_common.scad>
use <camera_tower.scad>
use <pi_camera_case.scad>
use <stereo_camera_case.scad>

assert(abs(camera_extension_mm-304.8)<0.001,"Camera-to-camera tower span must be12 inches");
assert(camera_upper_z()>camera_lower_z(),"Stereo housing must be ABOVE the Pi housing");
assert(abs(camera_lens_z("stereo")-camera_lens_z("pi")-
           (camera_housing_h/2+camera_extension_mm+stereo_tower_axis_z()))<0.001,
       "Unexpected vertical separation between camera axes");

module camera_stack_structure() {
    camera_tower_assembly();
    translate([0,tower_y,camera_lower_z()]) pi_station_view(false,false);
    translate([0,tower_y,camera_upper_z()]) stereo_integrated_body();
}

module camera_stack_assembly() {
    color([0.16,0.55,0.60]) camera_tower_assembly();
    translate([0,tower_y,camera_lower_z()]) pi_station_view();
    translate([0,tower_y,camera_upper_z()]) stereo_case_on_tower();
}

camera_stack_assembly();
