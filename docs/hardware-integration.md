# LawnBerry Pi v2 - Hardware Integration Guide

This guide documents the computer-side wiring, pin assignments, and integration steps for the Raspberry Pi 5 (primary controller; Raspberry Pi 4B is listed as compatible). The mower is a Toro TimeCutter 77603 (60 in) zero-turn conversion; its actuation (drive levers, throttle, starter, blade) is described in `tractor-platform.md`, and the items not yet decided (relay GPIO pins, the Alta's I2C bus and address, converter models, the blade engaging contact) are listed once in its "Open decisions" section. Always disconnect power before wiring. Refer to `spec/hardware.yaml` for canonical configuration. Nothing here has been validated on the mower.

## Platform Notes
- Operating system as deployed: Ubuntu 24.04 (64-bit) on the Pi 5
- Python 3.12 as deployed (the package supports >=3.11,<3.13)
- GPIO differences: Some UART pins differ between Pi 4B and Pi 5; use alternatives noted below.

## Pin Assignments (from spec/hardware.yaml)

### Mower actuation (not a Pi-GPIO blade driver)
The blade is the mower's electric PTO clutch, switched by relays, not a motor driver. Relay GPIO
pins are an open decision, and the wiring on record gives software no contact that can engage the
PTO (conflict C1 in `tractor-platform.md`). The earlier blade driver is listed under "Removed from
the design (D4)" below.

Safety:
- Failsafe is software-only (constitution 6.0.0): the Pi 5 and the Libre Alta monitor each other by
  heartbeat. There is no external hardware watchdog and no added physical E-stop.
- Software interlocks: tilt, watchdog and the interlocks in `tractor-platform.md`.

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
- Uses Python VL53L0X bindings if present (modules: `VL53L0X` or `vl53l0x`).
- Falls back to previous reading if hardware access errors occur.
- Honors environment overrides:
  - TOF_BUS (default 1; the shipped `sensors.tof_config.bus` is 3 and wins over it)
  - TOF_LEFT_ADDR (default 0x29)
  - TOF_RIGHT_ADDR (default 0x30)
  - TOF_RANGING_MODE (short|better_accuracy|best_accuracy|long_range|high_speed; default better_accuracy)
- You can also set these in `config/hardware.yaml` under `sensors.tof_config`.

Verification steps:
1. Ensure SIM_MODE=0 in the systemd unit or shell.
2. `sudo i2cdetect -y -r 3` should show 0x29 and 0x30.
3. Start the backend and open the dashboard; the ToF tiles should update with live distances.
4. If no readings appear, check journal logs for `vl53l0x` messages and verify the Python binding is installed.

### Environmental Sensor (BME280)
- I2C bus 3: Address 0x76 (`bme280.bus`, `bme280.address` in `config/hardware.yaml`)

### Power Monitor (INA3221)
- I2C bus 3: Address 0x40 (`ina3221.bus`, `ina3221.address` in `config/hardware.yaml`)
- Channel mapping per spec:
  - CH1: Unused
  - CH2: Unused
  - CH3: Battery (50 A / 75 mV shunt, 0.0015 Ω, `shunt_ohms_ch3`)

### IMU: Raspberry Pi Sense HAT (LSM9DS1), fitted to the Pi 5
- The Sense HAT fitted on 2026-12-04 carries the IMU the backend reads: the LSM9DS1's
  accelerometer and gyroscope on I2C1 at 0x6A (`imu.transport: lsm9ds1-i2c` in
  `config/hardware.yaml`). Its magnetometer (0x1C) is not used.
- Read on the bench only: the HAT is not on the mower, its mounting is unmeasured, and the tilt
  cutoff has not run on the machine (`tractor-platform.md`, open decision 9; `imu-bno085.md`,
  "Sense HAT (LSM9DS1)").
- Its pins overlap the HaLow card's (GPIO 3, 8 and 25) and the ToF right shutdown (GPIO 23):
  open decision 18.

### IMU alternative: BNO085 on UART4 (not fitted)
- Preferred: UART4 at 3,000,000 baud
- Pi 5: /dev/ttyAMA4 → GPIO 12 (TXD4), GPIO 13 (RXD4).
- Pi 4B: Alternative pins may be required; map to rpi4_alt_pin as specified (e.g., TXD4 on GPIO 24, RXD4 on GPIO 21). Verify with `dtoverlay=uart4` and `gpioinfo`.

### GPS
- Receiver: Quectel LC29H-DA on UART (`/dev/ttyAMA0`, 115200 baud, as configured in `config/hardware.yaml`)
- Optional non-RTK alternative listed in `spec/hardware.yaml`: u-blox NEO-8M on UART0

#### RTK Positioning with NTRIP Corrections

For centimeter-level accuracy, configure RTK corrections via NTRIP. **See the comprehensive guide:**
- **[GPS RTK with NTRIP Configuration Guide](gps-ntrip-setup.md)** - Complete step-by-step instructions

**Quick Setup Summary:**

The Pi forwards corrections to the receiver (the method used with the LC29H-DA):

1. **Pi-Forwarded NTRIP**
   - Pi connects to NTRIP caster and forwards corrections to GPS
   - Set `gps_ntrip_enabled: true` in `config/hardware.yaml`
   - Configure `.env` with: `NTRIP_HOST`, `NTRIP_PORT`, `NTRIP_MOUNTPOINT`, `NTRIP_USERNAME`, `NTRIP_PASSWORD`, `NTRIP_SERIAL_DEVICE`
   - Restart backend: `sudo systemctl restart lawnberry-backend`

**Verification:**
```bash
# Check GPS status
curl http://localhost:8081/api/v2/sensors/health | jq '.gps'

# Look for fix_type: "RTK_FIXED" (best) or "RTK_FLOAT" (processing)
# Target accuracy: < 0.05 meters (5cm)
```

### Drive levers, throttle, starter and blade
The mower's drive levers are moved by two servos from the Pi's PCA9685 (I2C), the throttle servo
is designed for the Alta's PCA9685, and the starter and blade are relays. See
`tractor-platform.md` for the actuator table and the open items; the Pi's PCA9685 address is set in
`config/tractor.yaml` and checked by `scripts/check_hardware_pin_conflicts.py`.

## UART Configuration
1. Enable the UARTs (disable the login shell on serial)
2. For Pi 5 IMU on UART4:
   - Add to `/boot/firmware/config.txt`:
     ```
     dtoverlay=uart4
     ```
3. Reboot and verify devices:
   ```bash
   ls -l /dev/ttyAMA4 /dev/serial0 || true
   ```

## I2C Verification
```bash
sudo apt install -y i2c-tools
sudo i2cdetect -y -r 3
# Expect addresses: 0x29 (VL53L0X Left), 0x30 (VL53L0X Right), 0x76 (BME280), 0x40 (INA3221),
# 0x41 (PCA9685); none while the boards are not connected
```

## Emergency Stop Wiring
- No physical E-stop is added (owner decision D3, constitution 6.0.0). The E-stop is the software
  path: blade off, levers to neutral, throttle to idle, with the engine left idling (D5); the
  engine is shut off only on a controller fault.
- The software stop path is the only stop path; a hung controller is caught only by its peer.
- The bench measurements of the stop and of the peer failsafe are in
  `tractor-acceptance-criteria.md` (sections 1 to 4).

## Testing Checklist
- Sensors health: GET /api/v2/sensors/health
- Telemetry: GET /api/v2/dashboard/telemetry (SIM_MODE=1 allowed)
- Mower state: GET /api/v2/tractor/state (SIM_MODE=1 allowed)
- E-stop: POST /api/v2/tractor/emergency-stop, then clear-emergency

## Troubleshooting
- No I2C devices: Check 3.3V and pull-ups; confirm I2C enabled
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
