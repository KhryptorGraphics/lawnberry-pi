"""Pydantic models for config/hardware.yaml: GPS, IMU, ToF, INA3221 and BME280 settings."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field, field_validator


class Ina3221Config(BaseModel):
    address: int | None = Field(default=None, description="I2C address override for INA3221")
    bus: int | None = Field(default=None, ge=0, description="I2C bus override for INA3221")
    shunt_ohms_ch2: float | None = Field(
        default=None, description="Override shunt resistance for channel 2"
    )
    shunt_ohms_ch3: float | None = Field(
        default=None, description="Override shunt resistance for channel 3 (battery)"
    )
    shunt_spec_ch2: str | None = Field(
        default=None, description="Channel 2 shunt spec, e.g. '5A/50mV'"
    )
    shunt_spec_ch3: str | None = Field(
        default=None, description="Channel 3 shunt spec, e.g. '50A/75mV'"
    )


class Bme280Config(BaseModel):
    """The `bme280` block: where the environmental sensor answers (the driver's own defaults,
    bus 1 and 0x76, apply to a key left out)."""

    address: int | None = Field(default=None, ge=0x03, le=0x77, description="I2C address")
    bus: int | None = Field(default=None, ge=0, description="Linux I2C bus (/dev/i2c-<bus>)")


class GPSType(StrEnum):
    ZED_F9P_USB = "zed-f9p-usb"
    ZED_F9P_UART = "zed-f9p-uart"
    NEO_8M_UART = "neo-8m-uart"
    LC29H_DA = "lc29h-da"  # Quectel LC29H(DA) via UART with RTK support


class IMUType(StrEnum):
    BNO085_UART = "bno085-uart"
    LSM9DS1_I2C = "lsm9ds1-i2c"  # Raspberry Pi Sense HAT


class CameraDeviceConfig(BaseModel):
    type: str | None = None
    enabled: bool | None = None
    device_path: str | None = None
    width: int | None = None
    height: int | None = None
    framerate: int | None = None
    controls: dict[str, int] | None = Field(
        default=None,
        description=(
            "UVC picture controls (V4L2 names: gain, gamma, sharpness, contrast, saturation, "
            "brightness, hue, backlight_compensation, white_balance_automatic, auto_exposure) "
            "written when the owner opens the camera, so the picture never inherits what an "
            "earlier session left in it. Unset: nothing is written."
        ),
    )


class CameraConfig(BaseModel):
    primary: CameraDeviceConfig | None = None
    stereo: CameraDeviceConfig | None = None


class HardwareConfig(BaseModel):
    """Declares physical hardware modules present in the system.

    Loaded from config/hardware.yaml at startup (FR-003).
    """

    gps_type: GPSType | None = Field(default=None)
    gps_ntrip_enabled: bool = Field(default=False)
    imu_type: IMUType | None = Field(default=None)
    tof_sensors: list[str] = Field(
        default_factory=list, description="ToF sensor positions e.g. ['left','right']"
    )
    env_sensor: bool = Field(default=False, description="BME280 present")
    power_monitor: bool = Field(default=False, description="INA3221 present")
    camera_enabled: bool = Field(default=False)
    camera: CameraConfig = Field(default_factory=CameraConfig)
    # Optional typed ToF configuration (sensors.tof_config in hardware.yaml)
    tof_config: ToFConfig | None = Field(default=None)
    # Optional INA3221 configuration overrides (ina3221 block in hardware.yaml)
    ina3221_config: Ina3221Config | None = Field(default=None)
    # Optional BME280 placement (bme280 block in hardware.yaml)
    bme280_config: Bme280Config | None = Field(default=None)

    @field_validator("gps_ntrip_enabled")
    @classmethod
    def ntrip_requires_rtk_gps(cls, v: bool, info):
        if v:
            gps_type = info.data.get("gps_type")
            rtk_capable = {GPSType.ZED_F9P_USB, GPSType.ZED_F9P_UART, GPSType.LC29H_DA}
            if gps_type not in rtk_capable:
                raise ValueError("NTRIP corrections require RTK-capable GPS (ZED-F9P or LC29H-DA)")
        return v


class ToFConfig(BaseModel):
    bus: int | None = Field(default=1, ge=0)
    left_address: int | None = Field(default=0x29)
    right_address: int | None = Field(default=0x30)
    ranging_mode: str | None = Field(default="better_accuracy")
    left_shutdown_gpio: int | None = Field(default=None)
    right_shutdown_gpio: int | None = Field(default=None)
    timing_budget_us: int | None = Field(default=None)
    #: False until the pair is wired to the mower. A block that says ``fitted: false`` keeps
    #: every parameter here (so commissioning is one line) while nothing is opened on the bus,
    #: /health reports ``not_fitted`` instead of ``critical``, and the ToF obstacle stop reads
    #: "unknown" - which fails closed, so autonomy stays held.
    fitted: bool = Field(default=True)
