"""A frame that carries every input the VLA model reads (``missing_model_input``).

The AI loop requires the USB stereo camera's left-eye frame, all nine IMU values and a
GNSS position. Tests that drive the loop over a stand-in recorder build their frames here.
"""

import numpy as np

from backend.src.models.mower_data_frame import GPSData, IMUData, MowerDataFrame, RTKFixType


def model_ready_frame(lat: float = 40.0, lon: float = -83.0) -> MowerDataFrame:
    frame = MowerDataFrame()
    # dark on the left, bright on the right: a picture that is the same all over counts as none
    frame.stereo_left = np.tile(np.linspace(0, 255, 64, dtype=np.uint8)[:, None], (48, 1, 3))
    frame.imu = IMUData(linear_accel_z=9.81)  # level, at rest: every value given
    frame.gps = GPSData(
        latitude=lat, longitude=lon, rtk_fix_type=RTKFixType.FIXED, num_satellites=20
    )
    return frame
