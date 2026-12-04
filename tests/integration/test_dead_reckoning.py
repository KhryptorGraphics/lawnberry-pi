"""Without GPS the navigation state must not invent a position.

The service used to advance a placeholder 0.1 m per tick when GPS was missing, which let a
mission keep driving on a made-up position. That estimate is gone.
"""

import pytest

from backend.src.models import GpsReading, ImuReading, Position, SensorData
from backend.src.services.navigation_service import NavigationService


@pytest.mark.asyncio
async def test_no_position_is_invented_without_gps():
    nav = NavigationService()
    for _ in range(10):
        state = await nav.update_navigation_state(SensorData(imu=ImuReading(yaw=90.0)))
    assert state.current_position is None


@pytest.mark.asyncio
async def test_a_gps_fix_sets_the_position():
    nav = NavigationService()
    await nav.update_navigation_state(SensorData(imu=ImuReading(yaw=0.0)))
    gps_pos = Position(latitude=37.0, longitude=-122.0)
    sd = SensorData(
        gps=GpsReading(latitude=gps_pos.latitude, longitude=gps_pos.longitude, accuracy=2.0)
    )
    state = await nav.update_navigation_state(sd)
    assert state.current_position is not None
    assert abs(state.current_position.latitude - 37.0) < 1e-6
