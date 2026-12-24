# LawnBerry Pi v2 - Hardware Integration Guide

This guide documents the computer-side wiring, pin assignments, and integration steps for the Raspberry Pi 5 (primary controller; Raspberry Pi 4B is listed as compatible). The mower is a Toro TimeCutter 77603 (60 in) zero-turn conversion; its actuation (drive levers, throttle, blade PTO, engine kill; there is no starter, R4) is described in `tractor-platform.md`, and the items not yet decided (the Alta's I2C bus and address, converter models, the relay coil supply, the blade engaging contact) are listed once in its "Open decisions" section. Always disconnect power before wiring. Refer to `spec/hardware.yaml` for canonical configuration. Nothing here has been validated on the mower.

## Platform Notes
- Operating system as deployed: Ubuntu 24.04 (64-bit) on the Pi 5
- Python 3.12 as deployed (the package supports >=3.11,<3.13)
- GPIO differences: Some UART pins differ between Pi 4B and Pi 5; use alternatives noted below.

## Pin Assignments (from spec/hardware.yaml)

### Mower actuation (not a Pi-GPIO blade driver)
The blade is the mower's electric PTO clutch, switched by relays, not a motor driver. The relays are
on GPIO 26 (blade PTO, header pin 37) and GPIO 20 (engine kill, header pin 38), owner ruling R23;
nothing is wired to them, and the wiring on record gives software no contact that can engage the
PTO (conflict C1 in `tractor-platform.md`). The earlier blade driver is listed under "Removed from
the design (D4)" below.

Safety:
- Failsafe is software-only (constitution 6.0.0): the Pi 5 and the Libre Alta monitor each other by
  heartbeat. There is no external hardware watchdog and no added physical E-stop.
- Software interlocks: tilt, watchdog and the interlocks in `tractor-platform.md`. With the tractor
  platform disabled (as shipped) the tilt monitor still runs and latches the E-stop; the watchdog
  and self-check do not.

### Time-of-Flight Sensors (VL53L0X x2)
- I2C bus 3 (`/dev/i2c-3`), a software `i2c-gpio` bus on GPIO 22 (SDA, header pin 15) and GPIO 23
  (SCL, header pin 16), owner ruling R22; the `dtoverlay` line is in `deployment-guide.md`,
  "Software I2C bus". The header's I2C1 stays off on the deployed Pi 5 (`dtparam=i2c_arm=off`,
  because GPIO 3 is the HaLow card's WAKE line). Nothing is connected to the bus yet.
- Left Sensor Address: 0x29
- Right Sensor Address: 0x30
- Optional shutdown pins (the shipped `config/hardware.yaml` names none until the ToF pair is
  fitted; they are commented there):
  - ToF Left Shutdown: GPIO 17 (header pin 11)
  - ToF Right Shutdown: GPIO 27 (header pin 13)
- No interrupt pins: no driver used them, and ruling R24 removed them from `spec/hardware.yaml`.

Driver behavior (backend/src/drivers/sensors/vl53l0x_driver.py):
- Uses Adafruit's `adafruit_vl53l0x` (the `[hardware]` extra), else a `VL53L0X` or `vl53l0x` module.
- On a failed read it hands back the previous value marked as not a measurement; the obstacle stop
  does not count it.
- Honors environment overrides:
  - TOF_BUS (default 1; the shipped `sensors.tof_config.bus` is 3 and wins over it)
  - TOF_LEFT_ADDR (default 0x29)
  - TOF_RIGHT_ADDR (default 0x30)
  - TOF_RANGING_MODE (short|better_accuracy|best_accuracy|long_range|high_speed; default better_accuracy)
- You can also set these in `config/hardware.yaml` under `sensors.tof_config`.

Verification steps (the pair is not fitted; with `fitted: false` nothing is opened, see
[`tof-commissioning.md`](tof-commissioning.md)):
1. Wire the pair, name the shutdown pins and set `fitted: true`; `SIM_MODE=0` in the unit.
2. `sudo i2cdetect -y -r 3` shows 0x29 before the XSHUT sequence, 0x29 and 0x30 after it.
3. Start the backend and open the dashboard; the ToF tiles should update with live distances.
4. If no readings appear, check journal logs for `vl53l0x` messages and verify the Python binding is installed.

### Environmental Sensor (BME280)
- I2C bus 3: Address 0x76 (`bme280.bus`, `bme280.address` in `config/hardware.yaml`); not fitted

### Power Monitor (INA3221)
- I2C bus 3: Address 0x40 (`ina3221.bus`, `ina3221.address` in `config/hardware.yaml`); not fitted
  (`power_monitor: false`), so there is no battery reading
- Channel mapping per spec:
  - CH1: Unused
  - CH2: Unused
  - CH3: Battery (50 A / 75 mV shunt, 0.0015 Ω, `shunt_ohms_ch3`)

### IMU: Raspberry Pi Sense HAT (LSM9DS1), on the Libre Alta
- The Sense HAT is on the Libre Alta (since 2026-12-07); the Alta streams the LSM9DS1's
  accelerometer and gyroscope to the Pi over the cable (`imu.transport: remote-udp` in
  `config/hardware.yaml`; `imu-on-the-alta.md`). Its magnetometer is not used.
- Read on the bench only: the HAT is not on the mower and its mounting is unmeasured; over the tilt
  limit the monitor latches the E-stop (`deployment-guide.md`; `tractor-platform.md`, open
  decision 9).

### IMU alternative: BNO085 on UART4 (not fitted)
- Preferred: UART4 at 3,000,000 baud
- Pi 5: /dev/ttyAMA4 → GPIO 12 (TXD4), GPIO 13 (RXD4).
- Pi 4B: `rpi4_alt_pin` is a header pin number: TXD4 on header pin 24 (GPIO 8), RXD4 on header pin 21 (GPIO 9), `dtoverlay=uart4`. Verify with `gpioinfo`. On this Pi 5 the HaLow card owns GPIO 8 and 9.

### GPS
- Receiver: Quectel LC29H-DA on UART (`/dev/ttyAMA0`, 115200 baud, as configured in `config/hardware.yaml`)
- Optional non-RTK alternative listed in `spec/hardware.yaml`: u-blox NEO-8M on UART0

#### RTK Positioning with NTRIP Corrections

For centimeter-level accuracy, configure RTK corrections via NTRIP. **See the comprehensive guide:**
- **[GPS RTK with NTRIP Configuration Guide](gps-ntrip-setup.md)** - Complete step-by-step instructions

**Quick Setup Summary:**

The deployed Pi forwards corrections with `rtk-corrections.service` (`systemd/rtk-rover/README.md`).
The backend can forward them itself instead, only on a Pi without `rtk-gps-bridge` (the bridge owns
`/dev/ttyAMA0`):

1. **Pi-Forwarded NTRIP**
   - Pi connects to NTRIP caster and forwards corrections to GPS
   - Set `gps_ntrip_enabled: true` in `config/hardware.yaml`
   - Add to the existing `.env` (never copy `.env.example` over it): `NTRIP_HOST`, `NTRIP_PORT`, `NTRIP_MOUNTPOINT`, `NTRIP_USERNAME`, `NTRIP_PASSWORD`, `NTRIP_SERIAL_DEVICE`
   - Restart backend: `sudo systemctl restart lawnberry-backend`

**Verification:**
```bash
# Check GPS status
curl http://localhost:8081/api/v2/sensors/gps/status | jq '.last_reading.rtk_status'

# "RTK_FIXED" (needed for autonomy) or "RTK_FLOAT"
# Target accuracy: < 0.05 meters (5cm)
```

### Drive levers, throttle, blade and engine kill
The mower's drive levers and throttle are moved by servos from the Pi's PCA9685 (I2C; the throttle
stays there, owner ruling R6), and the blade PTO and engine kill are relays; there is no starter. See
`tractor-platform.md` for the actuator table and the open items; the Pi's PCA9685 address is set in
`config/tractor.yaml` and checked by `scripts/check_hardware_pin_conflicts.py`.

## UART Configuration
1. Enable the UARTs (disable the login shell on serial)
2. For Pi 5 IMU on UART4:
   - Add to `/boot/firmware/config.txt`:
     ```
     dtoverlay=uart4-pi5
     ```
3. Reboot and verify devices:
   ```bash
   ls -l /dev/ttyAMA4 /dev/serial0 || true
   ```

## I2C Verification
```bash
sudo apt install -y i2c-tools
sudo i2cdetect -y -r 3
# Expect addresses: 0x29 (VL53L0X Left), 0x30 (VL53L0X Right, after the XSHUT sequence),
# 0x76 (BME280), 0x40 (INA3221), 0x41 (PCA9685); none while the boards are not connected
```

## Emergency Stop Wiring
- No physical E-stop is added (owner decision D3, constitution 6.0.0). The E-stop is the software
  path: blade off, levers to neutral, throttle to idle, with the engine left idling (D5); the
  engine is shut off only on a controller fault. As the code stands an E-stop also drops the
  engine-kill relay, which would stop the engine once it is wired (`tractor-platform.md`, open
  decision 22).
- The software stop path is the only stop path. `lawnberry-outputs-guard` writes the safe outputs
  for a hung or dead backend; a Pi that stops as a whole is caught only by its peer, which commands
  no output yet.
- The bench measurements of the stop and of the peer failsafe are in
  `tractor-acceptance-criteria.md` (sections 1 to 4).

## Testing Checklist
- Sensors health: GET /api/v2/sensors/health
- Telemetry: GET /api/v2/dashboard/telemetry (SIM_MODE=1 allowed)
- Mower state: GET /api/v2/tractor/state (SIM_MODE=1 allowed)
- E-stop: POST /api/v2/tractor/emergency-stop, then clear with POST /api/v2/tractor/clear-emergency;
  with the platform disabled (as shipped) that answers 503: use POST /api/v2/control/emergency_clear
  with `{"confirmation": true}`

## Troubleshooting
- No I2C devices: Check 3.3V and pull-ups; confirm `/dev/i2c-3` exists (the `i2c-gpio` overlay)
- UART not present: Ensure dtoverlay is set; verify no console on serial
- GPS not detected: Check the UART device and baud rate in `config/hardware.yaml`; check `dmesg`
- Blade doesn’t stop: check the software interlocks; the blade's electrical path is an open design item (conflict C1 in `tractor-platform.md`), so do not assume a relay stops it

## References
- spec/hardware.yaml (pin map and device list)
- docs/hardware-overview.md (system diagram)
- docs/OPERATIONS.md (operational procedures)
- docs/tractor-acceptance-criteria.md (bench sign-off)

## Removed from the design (D4)
Owner decision D4 (2026-11-21) removed the push-mower hardware. None of it is wired on this mower:
- The IBT-4 H-bridge blade driver (GPIO 24/25). GPIO 24 and 25 are no longer registered for it in
  `spec/hardware.yaml`; GPIO 25 is now listed for the HaLow card.
- The RoboHAT RP2040 drive controller with the Cytron MDDRC10, or an L298N fallback.
