# Edge Deployment Guide - LawnBerry Pi

This guide covers deploying and running the LawnBerry Pi autonomous mowing system on the Raspberry Pi 5 with Hailo 8L accelerator.

## Prerequisites

### Hardware Requirements

| Component | Specification | Purpose |
|-----------|--------------|---------|
| Raspberry Pi 5 | 8GB+ RAM | Main compute platform |
| Hailo 8L | M.2 AI accelerator | Edge inference |
| Stereo Camera | ELP-USB960P2CAM-V90 | Depth perception |
| Pi Camera 2 | IMX219 | RGB vision |
| GPS Module | LC29H(DA) | RTK positioning |
| ToF | VL53L0X x2 (not fitted yet) | Obstacle detection |
| IMU | Raspberry Pi Sense HAT (LSM9DS1) on the Libre Alta, streamed to the Pi; BNO085 on UART4 is the alternative | Orientation sensing (roll, pitch) |

### Software Requirements

- Ubuntu 24.04 (64-bit), as deployed on the Pi 5
- Python 3.12 as deployed (3.11 and 3.12 supported)
- HailoRT 4.20.0+ (matching kernel driver version; the deployed Pi runs 4.24.0)

## Installation

### 1. System Setup

```bash
# Update system
sudo apt-get update && sudo apt-get upgrade -y

# Install system dependencies
sudo apt-get install -y \
    gpsd gpsd-clients \
    python3-picamera2 \
    python3-libcamera \
    libcamera-apps \
    i2c-tools

# Enable required interfaces
sudo raspi-config nonint do_serial 2      # serial port on, no login shell on it
# No do_i2c: it would turn on the header's I2C1 (GPIO2/GPIO3), and GPIO3 is the HaLow card's
# WAKE line. The mower's I2C devices are on a software bus: "Software I2C bus" below.
sudo raspi-config nonint do_spi 0
sudo raspi-config nonint do_camera 0

# Reboot to apply changes
sudo reboot
```

#### Software I2C bus

The Pi 5's I2C devices are on **`/dev/i2c-3`**, a bit-banged `i2c-gpio` bus on **GPIO22 (SDA,
header pin 15) and GPIO23 (SCL, header pin 16)** (owner ruling R22). The header's own I2C1 stays
off (`dtparam=i2c_arm=off` in `/boot/firmware/config.txt`): its SCL, GPIO3, is the HaLow card's
WAKE line.

| Device | Address | Configured in |
|---|---|---|
| PCA9685 servo board (levers, throttle) | 0x41 (A0 jumper bridged) | `config/tractor.yaml` `pca9685.bus: 3` |
| INA3221 power monitor | 0x40 | `config/hardware.yaml` `ina3221.bus: 3` |
| BME280 environmental sensor | 0x76 | `config/hardware.yaml` `bme280.bus: 3` |
| VL53L0X ToF pair | 0x29 left, 0x30 right | `config/hardware.yaml` `sensors.tof_config.bus: 3` |
| SSD1306 OLED (no driver) | 0x3C | registered in `spec/hardware.yaml` only |

Add this line to `/boot/firmware/config.txt` (back the file up first) and reboot once:

```
dtoverlay=i2c-gpio,bus=3,i2c_gpio_sda=22,i2c_gpio_scl=23
```

The bus then runs at about 100 kHz (the overlay's default clock delay). Check it after the reboot:

```bash
ls -l /dev/i2c-3
sudo i2cdetect -y -r 3    # empty until the boards are connected; then 0x29 0x30 0x3c 0x40 0x41 0x76
```

Until the line is in place, `/dev/i2c-3` does not exist and the backend says so: the tractor's
`servo_bus` interlock reads "I2C bus 3 is not enabled on this computer" and lever and throttle
commands are refused (neutral, idle and every stop are still accepted). With the bus present but
the servo board not answering at 0x41, the same interlock names the board instead.

Two things to settle on the bench before the boards are connected, neither done yet: GPIO22 and
GPIO23 are plain GPIO pins with no pull-up resistors on the Pi board, unlike GPIO2 and GPIO3, so
the bus needs the pull-ups of the boards on it (not checked on this Pi 5: measure SDA and SCL at
idle); and the ToF shutdown lines, GPIO17 (left) and GPIO27 (right), are registered in
`spec/hardware.yaml` but left out of `config/hardware.yaml` until the ToF pair is fitted, because
the backend drives a named shutdown pin at start-up.

`spec/hardware.yaml` (`pins.i2c_buses`) holds the same line, and `scripts/check_hardware_pin_conflicts.py`
(CI: hardware-guard) fails if the line's pins are not the bus's own `pins.gpio_used` rows, if a
relay or another role takes GPIO22 or GPIO23, or if `config/tractor.yaml` or `config/hardware.yaml`
puts a device on another bus than the registry does.

### 2. Python Environment

```bash
# Navigate to project directory
cd /apps/lawnberry-pi

# Create virtual environment (use system site-packages for libcamera)
python3 -m venv .venv --system-site-packages
source .venv/bin/activate

# Install project dependencies
pip install -e ".[hardware]"
```

### 3. Hailo Installation

The driver, firmware and runtime packages are in Raspberry Pi's archive, which stops at 4.20 for
bookworm. On Raspberry Pi OS `sudo apt-get install -y hailo-all` is enough. Ubuntu, as on the deployed
Pi, has to be given that archive, for these packages only (100 is below Ubuntu's own packages):

```bash
curl -fsSL https://archive.raspberrypi.com/debian/raspberrypi.gpg.key |
  sudo gpg --dearmor -o /etc/apt/keyrings/raspberrypi.gpg
gpg --show-keys /etc/apt/keyrings/raspberrypi.gpg     # CF8A1AF502A2AA2D763BAE7E82B129927FA3303E
echo 'deb [signed-by=/etc/apt/keyrings/raspberrypi.gpg] https://archive.raspberrypi.com/debian/ bookworm main' |
  sudo tee /etc/apt/sources.list.d/raspberrypi.list
printf 'Package: *\nPin: origin archive.raspberrypi.com\nPin-Priority: 100\n' |
  sudo tee /etc/apt/preferences.d/raspberrypi
sudo apt-get update
sudo apt-get install -y hailort=4.20.0-1 hailofw=4.20.0-1 hailo-dkms=4.20.0-1
sudo apt-mark hold hailort hailofw hailo-dkms
```

```bash
# Verify installation
hailortcli fw-control identify
# Expected: Hailo-8L device detected

# Check version compatibility
hailortcli --version
# Should match kernel module version
```

The deployed Pi runs HailoRT 4.24.0 over these packages: built from Hailo's public sources with
`scripts/pi_build_hailort.sh`, installed with `scripts/pi_install_hailort.sh` (it replaces the 4.20
package's kernel module and stops without one), and `scripts/pi_install_hailo_python.sh` puts the
Python binding into `.venv`. Read the install script's header first: it stops the backend and needs
physical access to the Pi.

**Version Compatibility Note**: The kernel driver and userspace library must match. If you see version mismatch errors:

1. Check current versions:
   ```bash
   dmesg | grep hailo
   dpkg -l | grep hailo
   ```

2. Resolution options:
   - Build the matching version (the two scripts above)
   - Use simulation mode for testing

### 4. Model Deployment

Two models, both Hailo HEFs compiled for `hailo8l`. The camera's object detector is
`data/hailo/detector.hef` (a link) with its `detector.json`;
`.venv/bin/python scripts/pi_detector_ctl.py reload` re-reads it. The drive (VLA) model is
`data/models/lawnmower_vla.hef`, and none is deployed today:

```bash
# Create models directory if needed
mkdir -p /apps/lawnberry-pi/data/models

# Copy the drive model (from the Thor training server)
cp /path/to/lawnmower_vla.hef /apps/lawnberry-pi/data/models/
```

## Configuration

A deploy replaces the tracked files in `config/`. What differs per property or per mower goes into
files it keeps:

- `/etc/lawnberry/site.env`, the same on every machine of one property: its addresses, the
  mower's and the GPU machine's names ([`config/site.env.example`](../config/site.env.example)).
- `config/limits.local.yaml`: this mower's size and antenna, over `limits.yaml`
  ([`coverage-and-fence.md`](coverage-and-fence.md)). It holds only those measurements; any other
  key holds the mower platform off.
- `config/stereo.local.yaml` (the `mount` block) and `config/thor_link.local.yaml`, over the
  tracked files; `scripts/stereo_geometry.py` writes the camera mount into both.
- `config/hardware.local.yaml` and `config/tractor.local.yaml`, below and in
  [`runbooks/bench-bring-up.md`](runbooks/bench-bring-up.md).

A second property: [`second-mower.md`](second-mower.md).

### Hardware Configuration

A deploy replaces `config/hardware.yaml`; put this Pi's own changes in
`config/hardware.local.yaml`, which overlays it. The shipped file reads (in part):

```yaml
# GPS Configuration
gps:
  type: LC29H-DA
  uart_device: /dev/ttyAMA0
  baudrate: 115200

# Camera Configuration
camera:
  # Primary dimensions and framerate are applied at camera-service startup.
  primary:
    type: picamera2
    width: 1920
    height: 1080
    framerate: 30
  stereo:
    enabled: true
    type: usb-stereo
    device_path: /dev/v4l/by-id/usb-3D_USB_Camera_3D_USB_Camera-video-index0
    width: 2560
    height: 960
    framerate: 30
    # UVC picture controls written whenever the camera service opens the camera
    # (config/hardware.yaml has the full list; docs/stereo-depth.md says why).
    controls:
      auto_exposure: 3
      gain: 1
      gamma: 100
```

### NTRIP Configuration (for RTK GPS)

On the deployed Pi, corrections come from `rtk-corrections.service`, set up in
`/etc/default/rtk-ntrip` ([`systemd/rtk-rover/README.md`](../systemd/rtk-rover/README.md)); leave
`NTRIP_HOST` unset there, because `rtk-gps-bridge` owns `/dev/ttyAMA0`.

On a Pi without those units the backend forwards corrections itself. Create `.env` once
(`cp -n .env.example .env`; never copy over an existing one, it holds the link key and the auth
secret) and set:

```env
NTRIP_HOST=your_caster.com
NTRIP_PORT=2101
NTRIP_MOUNTPOINT=your_mountpoint
NTRIP_USERNAME=your_username
NTRIP_PASSWORD=your_password
NTRIP_SERIAL_DEVICE=/dev/ttyAMA0
NTRIP_SERIAL_BAUD=115200
```

## Running the System

### Development Mode

On a development machine:

```bash
# Activate virtual environment
source .venv/bin/activate

# Run in simulation mode (for testing)
SIM_MODE=1 python -m uvicorn backend.src.main:app --host 0.0.0.0 --port 8081
```

Without `SIM_MODE=1` the backend drives the real hardware. On the mower it runs as
`lawnberry-backend`: never start a second one beside it.

### Production Deployment

The services are systemd units installed by `systemd/install_services.sh`. On a new Pi:

```bash
cd /apps/lawnberry-pi
(cd frontend && npm ci && npm run build)          # the pages the UI server on :3000 serves
sudo bash systemd/install_services.sh --user kp   # installs and enables; starts nothing
sudo systemctl start lawnberry-backend lawnberry-camera lawnberry-frontend
systemctl status lawnberry-backend
```

A new version or changed units on an installed Pi: [`runbooks/deploy.md`](runbooks/deploy.md)
(deploy a tag; a full installer run also enables units that are off on purpose).

### Enabling AI Control

Via REST API:

```bash
# Start AI navigation: "success" says whether it started, "message" why not
curl -X POST http://localhost:8081/api/v2/ai/enable

# Check status, stop
curl http://localhost:8081/api/v2/ai/status
curl -X POST http://localhost:8081/api/v2/ai/disable
```

It passes every gate a mission start passes and needs a deployed drive model, so today it refuses.
In the web interface (`http://your-pi-ip:3000`) the same is **Enable AI** on the **AI** page.

## Monitoring

### Real-time Telemetry

Access WebSocket telemetry at:
- `ws://localhost:8081/api/v2/ws/telemetry`

### Performance Metrics

```bash
# Get AI inference metrics
curl http://localhost:8081/api/v2/ai/metrics
```

Key metrics to monitor:
- `avg_inference_time_ms` - Should be < 50ms
- `inferences_per_second` - Target: 10+ FPS
- `success_rate` - Should be > 0.95
- `safety_overrides` - Track safety interventions

### Health Checks

```bash
# Overall system health
curl http://localhost:8081/api/v2/health

# AI-specific health
curl http://localhost:8081/api/v2/ai/health

# Sensor status
curl http://localhost:8081/api/v2/sensors/health
```

## Troubleshooting

### Hailo Not Detected

```bash
# Check PCIe connection
lspci | grep Hailo

# Check kernel module
lsmod | grep hailo

# Check device node
ls -la /dev/hailo*

# View kernel messages
dmesg | grep hailo
```

### Camera Issues

```bash
# The camera service owns both cameras: ask it
curl -s http://127.0.0.1:8081/api/v2/camera/status
curl -s http://127.0.0.1:8081/api/v2/camera/stereo/status

# List video devices
v4l2-ctl --list-devices

# Open the stereo camera directly (stop the service first)
sudo systemctl stop lawnberry-camera
.venv/bin/python scripts/test_stereo_camera.py
sudo systemctl start lawnberry-camera
```

The Pi camera uses a local libcamera build ([`pi5-csi-camera-libcamera-status.md`](pi5-csi-camera-libcamera-status.md));
`rpicam-hello` is not installed.

### GPS Not Getting Fix

```bash
# The receiver belongs to rtk-gps-bridge; rtk-corrections feeds it
systemctl status rtk-gps-bridge rtk-corrections

# NMEA from the bridge (shows your position): the sixth field after $..GGA is the fix,
# 4 = RTK fixed, 5 = float
timeout 5 nc 127.0.0.1 5015 | grep GGA

curl -s http://127.0.0.1:8081/api/v2/sensors/gps/rtk/diagnostics

# Without the bridge: the port itself, with no login shell on it
ls -la /dev/ttyAMA0
systemctl is-enabled serial-getty@ttyAMA0    # masked or disabled
```

### AI Inference Slow

1. Verify Hailo hardware is being used:
   ```bash
   curl http://localhost:8081/api/v2/ai/status | jq .using_hardware
   ```

2. Check model is loaded:
   ```bash
   curl http://localhost:8081/api/v2/ai/status | jq .model_loaded
   ```

3. Review metrics:
   ```bash
   curl http://localhost:8081/api/v2/ai/metrics | jq .avg_inference_time_ms
   ```

## Safety Considerations

### Pre-flight Checklist

Before autonomous operation:

1. [ ] Dashboard E-STOP reachable on the operator's device (there is no physical E-stop, D3)
2. [ ] Boundary geofence configured
3. [ ] Obstacle detection verified (the ToF pair fitted and reading)
4. [ ] RTK fixed GPS (autonomy refuses anything less, `autonomy_min_fix`)
5. [ ] Mower 12V battery voltage above the `config/limits.yaml` low threshold (12.0 V; critical 11.5 V, owner ruling R13; measured values still owed)
6. [ ] Clear weather conditions
7. [ ] Safety observer present; a person starts the engine with the key (R4) and attests the area is clear

Autonomy cannot be run on the mower today: the tractor platform is disabled, the ToF pair is not
fitted, and the attestation distance and engine-running voltage are not set. The full
preconditions: [`runbooks/field-trials.md`](runbooks/field-trials.md).

### Safety Interlocks

What the documents require, and what is known about it on this branch:
- ToF detects an obstacle inside the configured distance (`tof_obstacle_distance_meters`). The
  obstacle guard (`safety/obstacle_stop.py`) acts on the live ToF readings and holds autonomous
  motion while a required reading is missing; no ToF is fitted yet.
- IMU tilt at or above `tilt_threshold_degrees` (30° in `config/limits.yaml`) must cut the blade
  within 200 ms. The 200 ms has not been measured on the mower; the tests are simulation tests
  and assert no latency. What runs while the platform is disabled (the shipped default, and the
  deployed Pi) is described under "Tilt on the default platform" below.
- Loss of heading or position: the mission holds neutral, then safe-stops and pauses after
  `sensor_loss_grace_s` (2 s in `config/limits.yaml`).
- AI: a tick without a fresh, confident prediction commands neutral; `ai_no_prediction_stop_s`
  (2 s) of them ends AI mode, blade off.
- Battery: 12.0 V warns; 11.5 V for 10 s latches the low-battery stop (R13). The INA3221 is not
  fitted, so nothing reads the battery today.

#### Tilt on the default platform

As of `main` at `cca58921` (2026-12-24). The tilt monitor (`TractorSafetyMonitor`) starts whether
or not the tractor platform is enabled. With `enabled: false` (the shipped default) `main.py` runs
it without the watchdog and without the actuation self-check. It reads the IMU through the sensor
manager and waits 50 ms between two checks; nothing watches this loop on this platform, so a read
that hangs stops the checks (after 1 s the state reads protection inactive). A reading with
`|roll|` or `|pitch|` at or above `tilt_threshold_degrees` activates the `tilt_detected`
interlock, which latches the shared E-stop (reason `interlock:tilt_detected`, written to the
database, so the backend comes up latched after a restart) and runs the tractor's stop. Level
again does not release it: the interlock moves to cleared-pending-acknowledgement and the latch
waits for an operator clear, which is refused while the reading is still over the limit. A
missing, NaN or infinite reading latches nothing and leaves protection **inactive**:
`tilt_protection_active` is false, the tilt gate reads inactive with "tilt sensor not reading —
tilt protection inactive", and the backend logs `Tilt sensor is not reading: tilt protection is
INACTIVE` once per start. The monitor sends a blade-off only when the tractor service reports the
blade engaged, and with the platform disabled the loss of a reading that was present revokes and
stops nothing; the stop on a lost Alta (R36) does not act then either. The IMU mounting is still
the identity placeholder ([`imu-on-the-alta.md`](imu-on-the-alta.md)), so the angles are the
HAT's own pose and not the mower's: a stream that reads over the limit latches the E-stop wherever
the HAT sits. Tests (simulation only): `tests/unit/test_tilt_default_platform_monitor.py` and
`tests/integration/test_tilt_default_platform_lifespan.py`.

### Emergency Stop

Methods to stop the mower:
1. The dashboard E-STOP control
2. API: `POST /api/v2/tractor/emergency-stop` or `POST /api/v2/control/emergency-stop`

With the Thor link enabled (`config/thor_link.yaml`, off as shipped), losing the Thor revokes the
authorisation and stops the mower (safe hold). Losing the Alta stops the mower too
(`interlocks.stop_on_peer_loss` in `config/tractor.yaml`, owner ruling R36). Without a configured heartbeat the platform does not enable. After every restart of the
backend or of the Alta's agent a person re-arms: [`controller-link-setup.md`](controller-link-setup.md).

There is no physical e-stop button (owner decision D3, constitution 6.0.0). On an E-stop the engine
keeps idling (D5); it is shut off only on a controller fault. (The E-stop also drops the
engine-kill relay, which would stop the engine once wired: `tractor-platform.md`, open decision 22.) The bench checks are in
`tractor-acceptance-criteria.md`; none has been run.

## Updating the System

### Software Updates

Deploy a tag as [`runbooks/deploy.md`](runbooks/deploy.md) says: check first, check out the tag,
build the pages, install changed units, restart, re-arm both controllers, and how to undo.

### Model Updates

```bash
# Replace the drive model file
cp /path/to/new_model.hef /apps/lawnberry-pi/data/models/lawnmower_vla.hef

# Restart the backend (the camera service restarts with it). With the platform enabled, re-arm
# both controllers afterwards (runbooks/deploy.md, step 6)
sudo systemctl restart lawnberry-backend

# Verify new model loaded ("model_loaded": true)
curl http://localhost:8081/api/v2/ai/health
```

## Performance Tuning

### Memory Management

```bash
# Monitor memory usage
free -h

# Check Python memory
ps aux | grep python

# View GPU memory (if applicable)
vcgencmd get_mem gpu
```

## Logs and Debugging

### Log Locations

- Application logs: `journalctl -u lawnberry-backend`, `-u lawnberry-camera`, `-u lawnberry-frontend`
- Hailo logs: `/apps/lawnberry-pi/hailort.log` (the camera service's folder), `dmesg | grep hailo`
- System logs: `/var/log/syslog`

### Debug Mode

Set `log_level: DEBUG` in `config/logging.yaml` and restart `lawnberry-backend`; put it back after
(the file is tracked, so a deploy replaces it).

### Common Log Patterns

```bash
# View AI inference logs
journalctl -u lawnberry-backend -u lawnberry-camera | grep -i "ai\|inference\|hailo"

# View safety events
journalctl -u lawnberry-backend | grep -i "safety\|emergency\|interlock"

# View sensor errors
journalctl -u lawnberry-backend -u lawnberry-camera | grep -i "sensor\|gps\|camera"
```
