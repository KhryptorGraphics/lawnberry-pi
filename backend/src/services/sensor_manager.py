"""
SensorManager service for LawnBerry Pi v2
Hardware sensor interfaces with I2C/UART coordination and validation
"""

import asyncio
import logging
import math
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from ..core.simulation import is_simulation_mode
from ..models import (
    ComponentId,
    ComponentStatus,
    EnvironmentalReading,
    GPSData,
    GpsMode,
    GpsReading,
    HardwareTelemetryStream,
    IMUData,
    ImuReading,
    PowerData,
    PowerReading,
    RtkFixType,
    SensorData,
    SensorStatus,
    SensorType,
    ToFData,
    TofReading,
)

logger = logging.getLogger(__name__)

IMU_FIRST_SAMPLE_WAIT_S = 1.0  # start-up only: how long to wait for the IMU's first sample


def _sim() -> bool:
    return is_simulation_mode()


def _i2c_ack(bus: int | None, addresses: list[int]) -> bool:
    """Return True if any address ACKs on the I2C bus (device physically present).

    A read-only presence probe so sensor status reflects wired-and-responding
    hardware, not merely 'driver init did not raise'. In SIM_MODE this returns
    True (dev/CI stays green); if smbus2 or the bus is unavailable it returns
    False (report the device offline rather than fake online).
    """
    if _sim():
        return True
    try:
        from smbus2 import SMBus  # type: ignore
    except Exception:
        return False
    for addr in addresses:
        try:
            with SMBus(1 if bus is None else int(bus)) as smb:
                smb.read_byte(int(addr))
            return True
        except Exception:
            continue
    return False


class SensorCoordinator:
    """Coordinates access to shared I2C/UART resources"""

    def __init__(self):
        self._i2c_lock = asyncio.Lock()
        self._uart_locks = {
            "UART0": asyncio.Lock(),
            "UART1": asyncio.Lock(),
            "UART4": asyncio.Lock(),
        }
        self._active_sensors = set()

    @asynccontextmanager
    async def acquire_i2c(self, sensor_name: str):
        """Acquire I2C bus access"""
        async with self._i2c_lock:
            self._active_sensors.add(sensor_name)
            try:
                yield
            finally:
                self._active_sensors.discard(sensor_name)

    @asynccontextmanager
    async def acquire_uart(self, uart_port: str, sensor_name: str):
        """Acquire UART port access"""
        if uart_port not in self._uart_locks:
            raise ValueError(f"Unknown UART port: {uart_port}")

        async with self._uart_locks[uart_port]:
            self._active_sensors.add(sensor_name)
            try:
                yield
            finally:
                self._active_sensors.discard(sensor_name)


class GPSSensorInterface:
    """GPS sensor interface supporting multiple modules"""

    def __init__(self, gps_mode: GpsMode, coordinator: SensorCoordinator):
        self.gps_mode = gps_mode
        self.coordinator = coordinator
        self.last_reading: GpsReading | None = None
        self.status = SensorStatus.OFFLINE
        # Why there is no driver, when there is none. No driver is no receiver to read: the
        # GNSS stays OFFLINE with this as the reason, never a stand-in position.
        self.unavailable_reason: str | None = None
        try:
            from ..drivers.sensors.gps_driver import GPSDriver  # type: ignore

            self._driver = GPSDriver({"mode": gps_mode})
        except Exception as exc:
            self._driver = None
            self.unavailable_reason = f"GPS driver unavailable: {type(exc).__name__}: {exc}"
            logger.error("%s", self.unavailable_reason)

    async def initialize(self) -> bool:
        """Start the driver. Without one the GNSS is OFFLINE and ``unavailable_reason`` says why."""
        if self._driver is None:
            self.status = SensorStatus.OFFLINE
            return False
        try:
            await self._driver.initialize()
            await self._driver.start()
            self.status = SensorStatus.ONLINE
            return True

        except Exception as e:
            logger.error(f"Failed to initialize GPS: {e}")
            self.status = SensorStatus.ERROR
            return False

    async def shutdown(self) -> None:
        """Stop the driver: release the shared NMEA reader (and the port's exclusive lock).

        A throwaway manager must not keep the receiver's reader alive behind the long-lived
        one's back (audit GPS-04). After it ``read_gps()`` returns ``None``.
        """
        self.status = SensorStatus.OFFLINE
        self.last_reading = None
        driver = getattr(self, "_driver", None)
        if driver is not None:
            await driver.stop()

    def fix_status(self) -> dict[str, Any]:
        """fresh / stale / unavailable and the age of the driver's latest fix."""
        getter = getattr(getattr(self, "_driver", None), "fix_status", None)
        if callable(getter):
            return getter()
        return {"state": "unavailable", "age_s": None, "reason": self.unavailable_reason}

    def get_last_nmea(self) -> dict[str, str]:
        getter = getattr(getattr(self, "_driver", None), "get_last_nmea", None)
        return getter() if callable(getter) else {}

    async def read_gps(self) -> GpsReading | None:
        """The current fix, or None when there is none or it is stale.

        Never the previous reading: ``last_reading`` goes None with it, so a
        consumer of either cannot take an old position for the current one.
        """
        if self.status == SensorStatus.OFFLINE or getattr(self, "_driver", None) is None:
            return None

        try:
            reading = await self._driver.read_position()
            self.last_reading = reading
            self.status = SensorStatus.ONLINE
            return reading

        except Exception as e:
            logger.error(f"GPS reading failed: {e}")
            self.last_reading = None
            self.status = SensorStatus.ERROR  # not latched: the next read tries again
            return None


class IMUSensorInterface:
    """BNO085 IMU sensor interface.

    ``imu_config`` is the ``imu:`` section of config/hardware.yaml. Without it
    the driver opens nothing and (off SIM) there is no reading.
    """

    def __init__(self, coordinator: SensorCoordinator, imu_config: dict | None = None):
        self.coordinator = coordinator
        self.last_reading: ImuReading | None = None
        self.status = SensorStatus.OFFLINE
        try:
            from ..drivers.sensors.bno085_driver import BNO085Driver  # type: ignore

            self._driver = BNO085Driver(imu_config or {})
        except Exception:  # pragma: no cover
            logger.exception("BNO085 driver could not be created")
            self._driver = None

    def driver_status(self) -> dict[str, Any]:
        """The driver's own account: source real/simulated/unavailable, detail, age."""
        getter = getattr(self._driver, "status", None)
        if callable(getter):
            return getter()
        return {"source": "unavailable", "detail": "no IMU driver"}

    async def initialize(self) -> bool:
        """Start the driver. True only when a reading is available right now."""
        try:
            if self._driver is None:
                return False
            await self._driver.initialize()
            await self._driver.start()
            if _sim():
                self.status = SensorStatus.ONLINE
                return True
            # Give the reader its first sample, off the event loop. The driver logs why
            # there is none (once per cause); a manager with no IMU section stays silent.
            await asyncio.to_thread(self._driver.wait_settled, IMU_FIRST_SAMPLE_WAIT_S)
            return (await self.read_imu()) is not None

        except Exception as e:
            logger.error(f"Failed to initialize IMU: {e}")
            self.status = SensorStatus.ERROR
            return False

    async def read_imu(self) -> ImuReading | None:
        """A fresh sample, or None. Never the previous one: the tilt cutoff reads
        this, and a frozen roll/pitch would look like a level mower."""
        try:
            o = await self._driver.read_orientation() if self._driver is not None else None
        except Exception as e:
            logger.error(f"IMU reading failed: {e}")
            o = None
        if o is None:
            self.last_reading = None
            self.status = SensorStatus.OFFLINE
            return None
        accel = o.get("accel") or (None, None, None)
        reading = ImuReading(
            roll=o.get("roll"),
            pitch=o.get("pitch"),
            yaw=o.get("yaw"),  # None unless it is a real heading
            accel_x=accel[0],
            accel_y=accel[1],
            accel_z=accel[2],
            calibration_status=o.get("calibration_status"),
            source=o.get("source"),
            yaw_relative=o.get("yaw_relative"),
            heading_reference=o.get("heading_reference"),
            age_s=o.get("age_s"),
        )
        self.last_reading = reading
        self.status = SensorStatus.ONLINE
        return reading


def _tof_range_status(driver: Any, distance_mm: Any) -> str:
    """``valid`` for a fresh distance, ``stale`` for the previous value a failed read handed
    back (still shown, never trusted by the obstacle stop), ``unknown`` for no distance."""
    if not distance_mm:
        return "unknown"
    return "stale" if getattr(driver, "last_read_ok", True) is False else "valid"


class ToFSensorInterface:
    """VL53L0X Time-of-Flight sensor interface"""

    def __init__(self, coordinator: SensorCoordinator, tof_config: dict | None = None):
        self.coordinator = coordinator
        self.left_reading: TofReading | None = None
        self.right_reading: TofReading | None = None
        self.status = SensorStatus.OFFLINE
        cfg = tof_config or {}
        #: The block's own addressing, whether or not the pair is fitted: the pin checker and
        #: the commissioning CLI read these, and they are what the drivers get when it is.
        self.i2c_bus = cfg.get("bus")
        self.left_address = cfg.get("left_address")
        self.right_address = cfg.get("right_address")
        #: False until the pair is wired: no bus traffic, no XSHUT drive, and no error log.
        self.fitted = cfg.get("fitted", True) is not False
        #: Why the pair is not online, when that is a decision rather than a fault.
        self.unavailable_reason: str | None = None
        if not self.fitted:
            self._left = None
            self._right = None
            self.unavailable_reason = (
                "not fitted (config/hardware.yaml sensors.tof_config.fitted is false)"
            )
            return
        try:
            from ..drivers.sensors.vl53l0x_driver import VL53L0XDriver  # type: ignore

            left_cfg = {
                "bus": cfg.get("bus"),
                "address": cfg.get("left_address"),
                "shutdown_gpio": cfg.get("left_shutdown_gpio"),
                "ranging_mode": cfg.get("ranging_mode"),
            }
            right_cfg = {
                "bus": cfg.get("bus"),
                "address": cfg.get("right_address"),
                "shutdown_gpio": cfg.get("right_shutdown_gpio"),
                "ranging_mode": cfg.get("ranging_mode"),
            }
            self._left = VL53L0XDriver("left", left_cfg)
            self._right = VL53L0XDriver("right", right_cfg)
        except Exception:  # pragma: no cover
            self._left = None
            self._right = None

    async def initialize(self) -> bool:
        """Initialize VL53L0X sensors"""
        if not self.fitted:
            logger.info("ToF pair not fitted: nothing is opened (%s)", self.unavailable_reason)
            self.status = SensorStatus.OFFLINE
            return False
        try:
            if self._left is not None and self._right is not None:
                await self._left.initialize()
                await self._right.initialize()
                await self._left.start()
                await self._right.start()
                bus = getattr(self._left, "_i2c_bus", 1)
                addrs = [
                    getattr(self._left, "_i2c_address", 0x29),
                    getattr(self._right, "_i2c_address", 0x30),
                ]
                detected = _i2c_ack(bus, addrs)
            else:
                detected = _sim()
            self.status = SensorStatus.ONLINE if detected else SensorStatus.OFFLINE
            return detected

        except Exception as e:
            logger.error(f"Failed to initialize ToF sensors: {e}")
            self.status = SensorStatus.ERROR
            return False

    async def read_tof_sensors(self) -> tuple[TofReading | None, TofReading | None]:
        """Read both ToF sensors"""
        if self.status != SensorStatus.ONLINE:
            return None, None

        try:
            if self._left is not None and self._right is not None:
                # Coordinate I2C access across sensors
                async with self.coordinator.acquire_i2c("vl53l0x_pair"):
                    dl = await self._left.read_distance_mm()
                    dr = await self._right.read_distance_mm()
                left_reading = TofReading(
                    distance=float(dl) if dl is not None else None,
                    signal_strength=None,
                    range_status=_tof_range_status(self._left, dl),
                    sensor_side="left",
                )
                right_reading = TofReading(
                    distance=float(dr) if dr is not None else None,
                    signal_strength=None,
                    range_status=_tof_range_status(self._right, dr),
                    sensor_side="right",
                )
                self.left_reading = left_reading
                self.right_reading = right_reading
                return left_reading, right_reading
            else:
                return self.left_reading, self.right_reading

        except Exception as e:
            logger.error(f"ToF reading failed: {e}")
            self.status = SensorStatus.ERROR
            return None, None


class EnvironmentalSensorInterface:
    """BME280 environmental sensor interface"""

    def __init__(self, coordinator: SensorCoordinator, driver_config: dict[str, Any] | None = None):
        self.coordinator = coordinator
        self.last_reading: EnvironmentalReading | None = None
        self.status = SensorStatus.OFFLINE
        try:
            from ..drivers.sensors.bme280_driver import BME280Driver  # type: ignore

            # Its bus and address (config/hardware.yaml `bme280`); the driver's defaults otherwise.
            self._driver = BME280Driver(dict(driver_config or {}))
        except Exception:  # pragma: no cover
            self._driver = None

    async def initialize(self) -> bool:
        """Initialize BME280 sensor"""
        try:
            if self._driver is not None:
                await self._driver.initialize()
                await self._driver.start()
                bus = getattr(self._driver, "_bus_num", 1)
                addr = getattr(self._driver, "_address", 0x76)
                detected = _i2c_ack(bus, [addr, 0x77])
            else:
                detected = _sim()
            self.status = SensorStatus.ONLINE if detected else SensorStatus.OFFLINE
            return detected

        except Exception as e:
            logger.error(f"Failed to initialize BME280: {e}")
            self.status = SensorStatus.ERROR
            return False

    async def read_environmental(self) -> EnvironmentalReading | None:
        """Read environmental data"""
        if self.status != SensorStatus.ONLINE:
            return None

        try:
            if getattr(self, "_driver", None) is not None:
                env = await self._driver.read_environment()
                if env is not None:
                    reading = EnvironmentalReading(
                        temperature=env.get("temperature_celsius"),
                        humidity=env.get("humidity_percent"),
                        pressure=env.get("pressure_hpa"),
                        altitude=env.get("altitude_meters"),
                    )
                else:
                    reading = self.last_reading
            else:
                reading = self.last_reading

            if reading is not None:
                self.last_reading = reading
            return reading

        except Exception as e:
            logger.error(f"Environmental reading failed: {e}")
            self.status = SensorStatus.ERROR
            return None


class PowerSensorInterface:
    """Power monitoring interface (INA3221 battery channel)."""

    def __init__(self, coordinator: SensorCoordinator, driver_config: dict[str, Any] | None = None):
        self.coordinator = coordinator
        self.last_reading: PowerReading | None = None
        self.status = SensorStatus.OFFLINE
        self._driver_config = driver_config or {}
        self._ina_driver = None

        ina_cfg = self._extract_ina_config(self._driver_config)

        if ina_cfg is not None:
            try:
                from ..drivers.sensors.ina3221_driver import INA3221Driver  # type: ignore

                self._ina_driver = INA3221Driver(ina_cfg)
            except Exception as exc:  # pragma: no cover - hardware optional
                logger.warning("INA3221 driver unavailable: %s", exc)
                self._ina_driver = None

    async def initialize(self) -> bool:
        """Initialize INA3221 power monitor"""
        if self._ina_driver is None:
            self.status = SensorStatus.OFFLINE
            return False

        try:
            await self._ina_driver.initialize()
            await self._ina_driver.start()
        except Exception as exc:  # pragma: no cover - hardware dependent
            logger.error("Failed to initialize INA3221 power driver: %s", exc)

        # A missing INA3221 can be swallowed during init, so require it to ACK
        # on the bus.
        cfg = getattr(self._ina_driver, "_cfg", None)
        bus = getattr(cfg, "bus", 1)
        addr = getattr(cfg, "address", 0x40)
        detected = _i2c_ack(bus, [addr])
        self.status = SensorStatus.ONLINE if detected else SensorStatus.OFFLINE
        return detected

    async def read_power(self) -> PowerReading | None:
        """Read power monitoring data"""
        if self.status != SensorStatus.ONLINE:
            return None

        try:
            ina_payload: dict[str, Any] | None = None
            read_failed = False

            if self._ina_driver is not None:
                try:
                    ina_payload = await self._ina_driver.read_power()
                except Exception as exc:  # pragma: no cover - hardware dependent
                    logger.error("INA3221 read failed: %s", exc)
                    read_failed = True

            driver = self._ina_driver
            if read_failed or (driver is not None and not getattr(driver, "last_read_ok", True)):
                # The driver handed back its previous value: keep the reading we
                # already have, with its original timestamp, and flag it.
                if isinstance(self.last_reading, PowerReading):
                    self.last_reading.stale = True
                return self.last_reading

            reading = self._reading_from_payload(ina_payload)
            read_ts = getattr(driver, "_last_read_ts", None)
            if reading is not None and read_ts is not None:
                reading.timestamp = datetime.fromtimestamp(read_ts, UTC)  # when it was measured

            # A value this sample does not have stays None. Filled in from the reading before,
            # an old voltage would carry a new timestamp and say that the engine still runs.
            if reading is None:
                reading = self.last_reading

            self.last_reading = reading
            return reading

        except Exception as e:
            logger.error(f"Power reading failed: {e}")
            self.status = SensorStatus.ERROR
            return None

    @staticmethod
    def _extract_ina_config(config: dict[str, Any]) -> dict[str, Any] | None:
        if not config:
            return None
        direct_keys = {
            "address",
            "bus",
            "shunt_ohms_ch2",
            "shunt_ohms_ch3",
            "shunt_spec_ch2",
            "shunt_spec_ch3",
        }
        if any(key in config for key in direct_keys):
            return {k: config[k] for k in config if k in direct_keys or k.startswith("shunt_")}
        candidate = config.get("ina3221") or config.get("ina") or config.get("ina_config")
        if isinstance(candidate, dict):
            return candidate
        return None

    @staticmethod
    def _valid_number(value: Any) -> bool:
        if value is None:
            return False
        if isinstance(value, (int, float)):
            if isinstance(value, float) and math.isnan(value):
                return False
            return True
        return False

    @classmethod
    def _pick(cls, *values: Any, min_abs: float | None = None) -> float | None:
        for value in values:
            if cls._valid_number(value):
                numeric = float(value)
                if min_abs is not None and abs(numeric) < min_abs:
                    continue
                return numeric
        return None

    @classmethod
    def _reading_from_payload(cls, ina: dict[str, Any] | None) -> PowerReading | None:
        """Convert an INA3221 driver payload into a PowerReading."""
        if not ina:
            return None

        battery_voltage = cls._pick(ina.get("battery_voltage"), min_abs=0.05)
        battery_current = cls._pick(ina.get("battery_current"), ina.get("battery_current_amps"))
        battery_power = cls._pick(ina.get("battery_power_w"))
        if battery_voltage is None:
            battery_power = None  # the driver works it out from the voltage
        elif battery_power is None and battery_current is not None:
            battery_power = round(battery_voltage * battery_current, 3)

        return PowerReading(
            battery_voltage=battery_voltage,
            battery_current=battery_current,
            battery_power=battery_power,
        )


class StereoCameraSensorInterface:
    """ELP USB stereo camera (BEAD-050), read through the camera service.

    camera-stream.service is the camera's only owner (constitution): it opens the stereo
    camera, runs the Hailo detector on its left eye and answers ``stereo_status`` and
    ``get_stereo_frame`` on its socket. This process never opens the device.
    """

    _STATES = {"active": SensorStatus.ONLINE, "failed": SensorStatus.ERROR}

    def __init__(self, coordinator: SensorCoordinator, config: dict[str, Any] | None = None):
        self.coordinator = coordinator
        self.config = config or {}
        self.status = SensorStatus.OFFLINE
        self.enabled = self.config.get("enabled", True) is not False
        self.error: str | None = None

    async def _service_status(self) -> dict[str, Any] | None:
        """The camera service's ``stereo_status``; None (and ``error`` set) when unreachable."""
        from . import camera_ipc_client

        if not self.enabled:
            self.status = SensorStatus.OFFLINE
            self.error = "the stereo camera is not enabled in config/hardware.yaml"
            return None
        try:
            data = await camera_ipc_client.stereo_status()
        except camera_ipc_client.CameraServiceError as exc:
            self.status = SensorStatus.OFFLINE
            self.error = str(exc)
            return None
        self.status = self._STATES.get(data.get("state"), SensorStatus.OFFLINE)
        self.error = data.get("error")
        return data

    async def initialize(self) -> bool:
        """Ask the camera service for the stereo camera; True when it is delivering frames."""
        await self._service_status()
        return self.status == SensorStatus.ONLINE

    async def capture_metadata(self) -> dict[str, Any] | None:
        """Frame count and sizes of the newest stereo pair; None while there is none."""
        data = await self._service_status()
        if data is None or self.status != SensorStatus.ONLINE or data.get("width") is None:
            return None
        eye = (data["height"], data["eye_width"], 3)
        return {
            "frame_count": data.get("frame_count", 0),
            "width": data["width"],
            "height": data["height"],
            "left_shape": eye,
            "right_shape": eye,
            "age_s": data.get("last_frame_age_s"),
        }

    async def capture_frames(self) -> dict[str, Any] | None:
        """The newest stereo pair (``left``/``right`` BGR arrays, ``age_s``); None if none."""
        from . import camera_ipc_client

        if not self.enabled:
            return None
        try:
            return await camera_ipc_client.get_stereo_frame()
        except camera_ipc_client.CameraServiceError as exc:
            self.error = str(exc)
            return None


class SensorManager:
    """Main sensor manager coordinating all sensor interfaces"""

    def __init__(
        self,
        gps_mode: GpsMode = GpsMode.NEO8M_UART,
        tof_config: dict | None = None,
        power_config: dict | None = None,
        stereo_config: dict | None = None,
        imu_config: dict | None = None,
        env_config: dict | None = None,
    ):
        self.coordinator = SensorCoordinator()

        # Initialize sensor interfaces
        self.gps = GPSSensorInterface(gps_mode, self.coordinator)
        self.imu = IMUSensorInterface(self.coordinator, imu_config=imu_config)
        self.tof = ToFSensorInterface(self.coordinator, tof_config=tof_config)
        self.environmental = EnvironmentalSensorInterface(
            self.coordinator, driver_config=env_config
        )
        self.power = PowerSensorInterface(self.coordinator, driver_config=power_config)
        self.stereo_camera = StereoCameraSensorInterface(self.coordinator, config=stereo_config)

        self.initialized = False
        self._set_up = asyncio.Lock()
        self.validation_enabled = True

    async def initialize(self) -> bool:
        """Initialize all sensors, once. The telemetry loop does so at the start; who asks for it
        meanwhile (``/health``, the dashboard) waits for that instead of opening each one again."""
        async with self._set_up:
            return self.initialized or await self._initialize()

    async def _initialize(self) -> bool:
        logger.info("Initializing sensor manager")

        results = await asyncio.gather(
            self.gps.initialize(),
            self.imu.initialize(),
            self.tof.initialize(),
            self.environmental.initialize(),
            self.power.initialize(),
            self.stereo_camera.initialize(),
            return_exceptions=True,
        )

        # A sensor the configuration declares not fitted (`fitted: false`) is not a failure and
        # is not counted: "4/6" must not read as two broken sensors when one is on the bench.
        names = ("gps", "imu", "tof", "environmental", "power", "stereo_camera")
        unfitted = [name for name in names if getattr(getattr(self, name), "fitted", True) is False]
        counted = [
            result for name, result in zip(names, results, strict=True) if name not in unfitted
        ]
        success_count = sum(1 for result in counted if result is True)
        total_sensors = len(counted)
        not_fitted = f" ({', '.join(unfitted)} not fitted)" if unfitted else ""

        logger.info(
            f"Sensor initialization: {success_count}/{total_sensors} successful{not_fitted}"
        )

        # "initialized" means the manager ran its init sequence — every interface
        # now holds a definite status. Physical presence is reported per-sensor
        # (a wired count feeds nothing here). Gating on success_count>=3 would
        # flip to False when hardware is missing and make the /health probe
        # re-initialize (re-opening the camera) on every call → timeouts.
        self.initialized = True
        return self.initialized

    async def read_all_sensors(self) -> SensorData:
        """Read data from all sensors"""
        if not self.initialized:
            logger.warning("Sensor manager not initialized")
            return SensorData()

        # Read all sensors concurrently where possible
        tasks = [
            self.gps.read_gps(),
            self.imu.read_imu(),
            self.tof.read_tof_sensors(),
            self.environmental.read_environmental(),
            self.power.read_power(),
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        gps_data = results[0] if not isinstance(results[0], Exception) else None
        imu_data = results[1] if not isinstance(results[1], Exception) else None
        tof_data = results[2] if not isinstance(results[2], Exception) else (None, None)
        env_data = results[3] if not isinstance(results[3], Exception) else None
        power_data = results[4] if not isinstance(results[4], Exception) else None

        # Create sensor health status
        sensor_health = {
            SensorType.GPS: self.gps.status,
            SensorType.IMU: self.imu.status,
            SensorType.TOF_LEFT: self.tof.status,
            SensorType.TOF_RIGHT: self.tof.status,
            SensorType.ENVIRONMENTAL: self.environmental.status,
            SensorType.POWER: self.power.status,
            SensorType.STEREO_CAMERA: self.stereo_camera.status,
        }

        sensor_data = SensorData(
            gps=gps_data,
            imu=imu_data,
            tof_left=tof_data[0] if tof_data else None,
            tof_right=tof_data[1] if tof_data else None,
            environmental=env_data,
            power=power_data,
            sensor_health=sensor_health,
        )

        if self.validation_enabled:
            self._validate_sensor_data(sensor_data)

        return sensor_data

    def _validate_sensor_data(self, sensor_data: SensorData):
        """Validate sensor data for consistency and reasonable values"""
        # GPS validation
        if sensor_data.gps:
            gps = sensor_data.gps
            if gps.latitude and (gps.latitude < -90 or gps.latitude > 90):
                logger.warning(f"Invalid GPS latitude: {gps.latitude}")
            if gps.longitude and (gps.longitude < -180 or gps.longitude > 180):
                logger.warning(f"Invalid GPS longitude: {gps.longitude}")
            if gps.accuracy and gps.accuracy > 50.0:
                logger.warning(f"Poor GPS accuracy: {gps.accuracy}m")

        # Power validation
        if sensor_data.power:
            power = sensor_data.power
            if power.battery_voltage and power.battery_voltage < 9.0:
                logger.warning(f"Low battery voltage: {power.battery_voltage}V")
            if power.battery_voltage and power.battery_voltage > 16.0:
                logger.warning(f"High battery voltage: {power.battery_voltage}V")

        # Environmental validation
        if sensor_data.environmental:
            env = sensor_data.environmental
            if env.temperature and (env.temperature < -40 or env.temperature > 80):
                logger.warning(f"Extreme temperature: {env.temperature}°C")

    async def get_sensor_status(self) -> dict[str, Any]:
        """Get status of all sensors (``gps_reason``: why the GNSS has no driver, else None)"""
        return {
            "initialized": self.initialized,
            "gps_status": self.gps.status,
            "gps_reason": self.gps.unavailable_reason,
            "gps_mode": self.gps.gps_mode,
            "imu_status": self.imu.status,
            "tof_status": self.tof.status,
            "tof_reason": self.tof.unavailable_reason,
            "environmental_status": self.environmental.status,
            "power_status": self.power.status,
            "stereo_camera_status": self.stereo_camera.status,
            "active_sensors": list(self.coordinator._active_sensors),
            "validation_enabled": self.validation_enabled,
        }

    async def shutdown(self):
        """Shutdown sensor manager"""
        logger.info("Shutting down sensor manager")
        # The GNSS driver holds a share of the receiver's reader thread and its port: release it.
        try:
            await self.gps.shutdown()
        except Exception as exc:
            logger.warning("Shutting down the GPS interface failed: %r", exc)
        self.initialized = False

    async def generate_telemetry_streams(self) -> list[HardwareTelemetryStream]:
        """Generate HardwareTelemetryStream objects from current sensor readings"""
        if not self.initialized:
            logger.warning("Sensor manager not initialized")
            return []

        streams = []
        start_time = datetime.now(UTC)

        # Read all sensors
        sensor_data = await self.read_all_sensors()
        end_time = datetime.now(UTC)
        latency_ms = (end_time - start_time).total_seconds() * 1000

        # GPS stream
        if sensor_data.gps:
            gps_reading = sensor_data.gps
            gps_data = GPSData(
                latitude=gps_reading.latitude or 0.0,
                longitude=gps_reading.longitude or 0.0,
                altitude_m=gps_reading.altitude or 0.0,
                speed_mps=0.0,
                heading_deg=0.0,
                # Use true HDOP from the receiver if available; do NOT substitute
                # the estimated accuracy here. The UI displays both Accuracy and HDOP.
                hdop=gps_reading.hdop or 99.9,
                satellites=gps_reading.satellites or 0,
                fix_type=self._map_rtk_fix_type(gps_reading),
                rtk_status_message=self._get_rtk_status_message(gps_reading),
            )
            streams.append(
                HardwareTelemetryStream(
                    timestamp=start_time,
                    component_id=ComponentId.GPS,
                    value=f"{gps_data.latitude},{gps_data.longitude}",
                    status=self._map_sensor_status(sensor_data.sensor_health.get(SensorType.GPS)),
                    latency_ms=latency_ms,
                    gps_data=gps_data,
                )
            )

        # IMU stream
        if sensor_data.imu:
            imu_reading = sensor_data.imu
            imu_data = IMUData(
                roll_deg=imu_reading.roll,
                pitch_deg=imu_reading.pitch,
                # IMUData has no "unknown": a yaw that is not a heading is sent as the
                # relative yaw it is (see ImuReading.heading_reference).
                yaw_deg=imu_reading.yaw
                if imu_reading.yaw is not None
                else (imu_reading.yaw_relative or 0.0),
                accel_x=imu_reading.accel_x,
                accel_y=imu_reading.accel_y,
                accel_z=imu_reading.accel_z,
                gyro_x=imu_reading.gyro_x,
                gyro_y=imu_reading.gyro_y,
                gyro_z=imu_reading.gyro_z,
                calibration_sys=3 if imu_reading.calibration_status == "fully_calibrated" else 1,
            )
            streams.append(
                HardwareTelemetryStream(
                    timestamp=start_time,
                    component_id=ComponentId.IMU,
                    value=f"{imu_data.roll_deg:.2f},{imu_data.pitch_deg:.2f},{imu_data.yaw_deg:.2f}",
                    status=self._map_sensor_status(sensor_data.sensor_health.get(SensorType.IMU)),
                    latency_ms=latency_ms,
                    imu_data=imu_data,
                )
            )

        # Power stream: none without a voltage, which is not a flat battery
        if sensor_data.power and sensor_data.power.battery_voltage is not None:
            power_reading = sensor_data.power
            power_data = PowerData(
                battery_voltage=power_reading.battery_voltage,
                battery_current=power_reading.battery_current,
                battery_power=power_reading.battery_power,
                battery_soc_percent=self._estimate_battery_soc(power_reading.battery_voltage),
                battery_health=ComponentStatus.HEALTHY
                if power_reading.battery_voltage > 11.0
                else ComponentStatus.WARNING,
            )
            streams.append(
                HardwareTelemetryStream(
                    timestamp=start_time,
                    component_id=ComponentId.POWER,
                    value=power_data.battery_voltage,
                    status=power_data.battery_health,
                    latency_ms=latency_ms,
                    power_data=power_data,
                )
            )

        # ToF left stream
        if sensor_data.tof_left:
            tof_left = sensor_data.tof_left
            tof_data = ToFData(
                distance_mm=int(tof_left.distance),
                range_status=tof_left.range_status,
                signal_rate=tof_left.signal_strength,
            )
            streams.append(
                HardwareTelemetryStream(
                    timestamp=start_time,
                    component_id=ComponentId.TOF_LEFT,
                    value=tof_data.distance_mm,
                    status=self._map_sensor_status(
                        sensor_data.sensor_health.get(SensorType.TOF_LEFT)
                    ),
                    latency_ms=latency_ms,
                    tof_data=tof_data,
                )
            )

        # ToF right stream
        if sensor_data.tof_right:
            tof_right = sensor_data.tof_right
            tof_data = ToFData(
                distance_mm=int(tof_right.distance),
                range_status=tof_right.range_status,
                signal_rate=tof_right.signal_strength,
            )
            streams.append(
                HardwareTelemetryStream(
                    timestamp=start_time,
                    component_id=ComponentId.TOF_RIGHT,
                    value=tof_data.distance_mm,
                    status=self._map_sensor_status(
                        sensor_data.sensor_health.get(SensorType.TOF_RIGHT)
                    ),
                    latency_ms=latency_ms,
                    tof_data=tof_data,
                )
            )

        return streams

    def _map_rtk_fix_type(self, gps_reading: GpsReading) -> RtkFixType:
        """Map GPS reading to RTK fix type"""
        if hasattr(gps_reading, "rtk_status"):
            status = gps_reading.rtk_status.upper() if gps_reading.rtk_status else ""
            if "FIXED" in status or "RTK_FIXED" in status:
                return RtkFixType.RTK_FIXED
            elif "FLOAT" in status or "RTK_FLOAT" in status:
                return RtkFixType.RTK_FLOAT
            elif "DGPS" in status:
                return RtkFixType.DGPS_FIX

        # Fallback to satellites count
        if gps_reading.satellites and gps_reading.satellites >= 6:
            return RtkFixType.GPS_FIX
        return RtkFixType.NO_FIX

    def _get_rtk_status_message(self, gps_reading: GpsReading) -> str:
        """Generate human-readable RTK status message"""
        fix_type = self._map_rtk_fix_type(gps_reading)
        satellites = gps_reading.satellites or 0
        accuracy = gps_reading.accuracy or 99.9

        if fix_type == RtkFixType.RTK_FIXED:
            return f"RTK Fixed - {satellites} satellites, {accuracy:.1f}m accuracy"
        elif fix_type == RtkFixType.RTK_FLOAT:
            return f"RTK Float - {satellites} satellites, {accuracy:.1f}m accuracy"
        elif fix_type == RtkFixType.GPS_FIX:
            return f"GPS Fix - {satellites} satellites, {accuracy:.1f}m accuracy"
        elif fix_type == RtkFixType.DGPS_FIX:
            return f"DGPS Fix - {satellites} satellites, {accuracy:.1f}m accuracy"
        else:
            return f"No GPS fix - {satellites} satellites visible"

    def _map_sensor_status(self, status: SensorStatus | None) -> ComponentStatus:
        """Map SensorStatus to ComponentStatus"""
        if status == SensorStatus.ONLINE:
            return ComponentStatus.HEALTHY
        elif status == SensorStatus.ERROR:
            return ComponentStatus.FAULT
        else:
            return ComponentStatus.WARNING

    def _estimate_battery_soc(self, voltage: float | None) -> float | None:
        """Estimate battery state-of-charge using a clamped linear model."""
        if voltage is None:
            return None
        try:
            value = float(voltage)
        except (TypeError, ValueError):
            return None

        min_v = 11.5
        max_v = 13.0
        if value <= min_v:
            return 0.0
        if value >= max_v:
            return 100.0

        ratio = (value - min_v) / (max_v - min_v)
        return round(ratio * 100.0, 1)
