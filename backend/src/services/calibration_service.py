"""IMU calibration orchestration helpers.

In SIM_MODE the routine returns a result marked ``simulated``. On hardware it
reports "not available": the motion pattern it used to drive belonged to the
removed push-mower drive controller, and the BNO085 calibrates itself in use.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from typing import Any

from ..core.simulation import is_simulation_mode

logger = logging.getLogger(__name__)


class CalibrationInProgressError(RuntimeError):
    """Raised when a calibration attempt is already running."""


class CalibrationNotAvailableError(RuntimeError):
    """Raised on hardware: there is no powered calibration routine on the tractor."""


class IMUCalibrationService:
    """Coordinate IMU calibration manoeuvres and telemetry sampling."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._last_result: dict[str, Any] | None = None

    async def run(self, sensor_manager=None) -> dict[str, Any]:
        """Execute the calibration routine and return a status payload."""
        if self._lock.locked():
            raise CalibrationInProgressError("Calibration already in progress")

        async with self._lock:
            result = await self._execute(sensor_manager)
            self._last_result = result
            return result

    async def _execute(self, sensor_manager=None) -> dict[str, Any]:
        # Short-circuit in simulation to avoid hardware requirements.
        if is_simulation_mode():
            await asyncio.sleep(0.5)
            ts = datetime.now(UTC).isoformat()
            return {
                "status": "simulated",
                "calibration_status": "fully_calibrated",
                "calibration_score": 3,
                "steps": [],
                "timestamp": ts,
                "notes": "SIM_MODE enabled; returning canned calibration result.",
            }

        # The only powered routine drove a spin/sweep pattern through the removed
        # push-mower drive controller. drivers/sensors/bno085_driver.py has no
        # calibration command (and no hardware read at all yet), so there is
        # nothing to run on the tractor: say so instead of faking a result.
        raise CalibrationNotAvailableError(
            "IMU calibration routine is not available on this platform: the BNO085 "
            "calibrates itself while the mower is driven. Read calibration_status from "
            "GET /api/v2/sensors/imu/status."
        )

    def last_result(self) -> dict[str, Any] | None:
        """Return the most recent result, if one exists."""
        return self._last_result

    def is_running(self) -> bool:
        """Return True if a calibration routine is currently executing."""
        return self._lock.locked()


imu_calibration_service = IMUCalibrationService()
