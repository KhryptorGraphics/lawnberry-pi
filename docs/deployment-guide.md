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
| ToF | VL53L0X x2 | Obstacle detection |
| IMU | Raspberry Pi Sense HAT (LSM9DS1), fitted to the Pi 5; BNO085 on UART4 is the alternative | Orientation sensing (roll, pitch) |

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
sudo raspi-config nonint do_serial_hw 0
sudo raspi-config nonint do_serial_cons 1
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

```bash
# Install Hailo runtime from Raspberry Pi repository
sudo apt-get install -y hailo-all

# Verify installation
hailortcli fw-control identify
# Expected: Hailo-8L device detected

# Check version compatibility
hailortcli --version
# Should match kernel module version
```

**Version Compatibility Note**: The kernel driver and userspace library must match. If you see version mismatch errors:

1. Check current versions:
   ```bash
   dmesg | grep hailo
   dpkg -l | grep hailo
   ```

2. Resolution options:
   - Wait for Pi repo update
   - Download matching version from Hailo Developer Zone
   - Use simulation mode for testing

### 4. Model Deployment

Place trained models in the models directory:

```bash
# Create models directory if needed
mkdir -p /apps/lawnberry-pi/data/models

# Copy model files (from Thor training server or pre-trained)
# Models must be in Hailo HEF format
cp /path/to/lawnmower_vla.hef /apps/lawnberry-pi/data/models/
```

## Configuration

### Hardware Configuration

Edit `config/hardware.yaml`:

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

# AI Configuration
ai:
  # Optional -- defaults to $LAWNBERRY_DATA_DIR/models/lawnmower_vla.hef
  model_path: /apps/lawnberry-pi/data/models/lawnmower_vla.hef
  target_fps: 10
  min_confidence: 0.5
  safety_threshold: 0.7
```

### NTRIP Configuration (for RTK GPS)

Create `.env` file from template:

```bash
cp .env.example .env
```

Edit `.env` with your NTRIP credentials:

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

```bash
# Activate virtual environment
source .venv/bin/activate

# Run in simulation mode (for testing)
SIM_MODE=1 python -m uvicorn backend.src.main:app --host 0.0.0.0 --port 8000

# Run with hardware
python -m uvicorn backend.src.main:app --host 0.0.0.0 --port 8000
```

### Production Deployment

Use systemd for automatic startup:

```bash
# Copy service file
sudo cp systemd/lawnberry.service /etc/systemd/system/

# Enable and start service
sudo systemctl enable lawnberry
sudo systemctl start lawnberry

# Check status
sudo systemctl status lawnberry
```

### Enabling AI Control

Via REST API:

```bash
# Enable AI autonomous mode
curl -X POST http://localhost:8000/api/v2/ai/enable \
  -H "Content-Type: application/json" \
  -d '{"mode": "ai_autonomous"}'

# Check status
curl http://localhost:8000/api/v2/ai/status
```

Via Web Interface:
1. Navigate to http://your-pi-ip:8000
2. Go to Control Panel
3. Select "AI Autonomous" mode
4. Click "Start"

## Monitoring

### Real-time Telemetry

Access WebSocket telemetry at:
- `ws://localhost:8000/ws/telemetry`

### Performance Metrics

```bash
# Get AI inference metrics
curl http://localhost:8000/api/v2/ai/metrics
```

Key metrics to monitor:
- `avg_inference_time_ms` - Should be < 50ms
- `inferences_per_second` - Target: 10+ FPS
- `success_rate` - Should be > 0.95
- `safety_overrides` - Track safety interventions

### Health Checks

```bash
# Overall system health
curl http://localhost:8000/api/v2/health

# AI-specific health
curl http://localhost:8000/api/v2/ai/health

# Sensor status
curl http://localhost:8000/api/v2/sensors/status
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
# List video devices
v4l2-ctl --list-devices

# Test stereo camera
python scripts/test_stereo_camera.py

# Test Pi camera
rpicam-hello --list-cameras
```

### GPS Not Getting Fix

```bash
# Check serial port
ls -la /dev/ttyAMA0

# Test NMEA output
sudo minicom -D /dev/ttyAMA0 -b 115200

# Check if serial-getty is disabled
sudo systemctl status serial-getty@ttyAMA0
```

### AI Inference Slow

1. Verify Hailo hardware is being used:
   ```bash
   curl http://localhost:8000/api/v2/ai/status | jq .using_hardware
   ```

2. Check model is loaded:
   ```bash
   curl http://localhost:8000/api/v2/ai/status | jq .model_loaded
   ```

3. Review metrics:
   ```bash
   curl http://localhost:8000/api/v2/ai/metrics | jq .avg_inference_time_ms
   ```

## Safety Considerations

### Pre-flight Checklist

Before autonomous operation:

1. [ ] Dashboard E-STOP reachable on the operator's device (there is no physical E-stop, D3)
2. [ ] Boundary geofence configured
3. [ ] Obstacle detection verified
4. [ ] GPS fix obtained (RTK preferred)
5. [ ] Mower 12V battery voltage above the `config/limits.yaml` low threshold (its 10.0 V / 9.5 V values were written alongside the removed LiFePO4 pack and are not yet reviewed for a starting battery; register C-29)
6. [ ] Clear weather conditions
7. [ ] Safety observer present; a person starts the engine (D6) and attests the area is clear

### Safety Interlocks

What the documents require, and what is known about it on this branch:
- ToF detects an obstacle inside the configured distance (`tof_obstacle_distance_meters`). The
  obstacle stop is triggered only from a simulation debug route (`tractor-platform.md`, open
  decision 12).
- IMU tilt at or above `tilt_threshold_degrees` (30° in `config/limits.yaml`) must cut the blade
  within 200 ms. The 200 ms has not been measured on the mower; the tests are simulation tests
  and assert no latency. What runs while the platform is disabled (the shipped default, and the
  deployed Pi) is described under "Tilt on the default platform" below.
- Loss of heading or position: the mission holds neutral, then safe-stops and pauses after
  `sensor_loss_grace_s` (2 s in `config/limits.yaml`).
- AI confidence below threshold and critical battery voltage: not verified for this guide.

#### Tilt on the default platform

As of `main` at `8df0369d` (2026-12-13). The tilt monitor (`TractorSafetyMonitor`) starts whether
or not the tractor platform is enabled. With `enabled: false` (the shipped default) `main.py` runs
it without the watchdog and without the actuation self-check. It reads the IMU through the sensor
manager every 50 ms (20 Hz). A reading with `|roll|` or `|pitch|` at or above
`tilt_threshold_degrees` activates the `tilt_detected` interlock, which latches the shared E-stop
(reason `interlock:tilt_detected`, written to the database, so the backend comes up latched after
a restart) and runs the tractor's stop. Level again does not release it: the interlock moves to
cleared-pending-acknowledgement and the latch waits for an operator clear, which is refused while
the reading is still over the limit. A missing, NaN or infinite reading latches nothing and leaves
protection **inactive**: `tilt_protection_active` is false, the tilt gate reads inactive with "tilt
sensor not reading — tilt protection inactive", and the backend logs `Tilt sensor is not reading:
tilt protection is INACTIVE` once per start. The monitor sends a blade-off only when the tractor
service reports the blade engaged, and with the platform disabled the loss of a reading that was
present revokes and stops nothing. The IMU mounting is still the identity placeholder
([`imu-on-the-alta.md`](imu-on-the-alta.md)), so the angles are the HAT's own pose and not
the mower's: a stream that reads over the limit latches the E-stop wherever the HAT sits. Tests
(simulation only): `tests/unit/test_tilt_default_platform_monitor.py` and
`tests/integration/test_tilt_default_platform_lifespan.py`.

### Emergency Stop

Methods to stop the mower:
1. The dashboard E-STOP control
2. API: `POST /api/v2/tractor/emergency-stop` or `POST /api/v2/control/emergency-stop`

Loss of a link is not a stop on this branch: the Thor-link safe hold is not wired into `main.py`,
and the Pi-Alta peer heartbeat is observe-only (it acts on nothing when the peer is lost).

There is no physical e-stop button (owner decision D3, constitution 6.0.0). On an E-stop the engine
keeps idling (D5); it is shut off only on a controller fault. The bench checks are in
`tractor-acceptance-criteria.md`; none has been run.

## Updating the System

### Software Updates

```bash
# Pull latest code
cd /apps/lawnberry-pi
git pull

# Update dependencies
pip install -e ".[hardware]"

# Restart service
sudo systemctl restart lawnberry
```

### Model Updates

```bash
# Stop service
sudo systemctl stop lawnberry

# Replace model file
cp /path/to/new_model.hef /apps/lawnberry-pi/data/models/lawnmower_vla.hef

# Start service
sudo systemctl start lawnberry

# Verify new model loaded
curl http://localhost:8000/api/v2/ai/health
```

## Performance Tuning

### Optimizing Inference

1. **Reduce input resolution**: Smaller images = faster inference
2. **Batch processing**: Group sensor updates for efficiency
3. **Async operations**: Use non-blocking I/O throughout

### Memory Management

```bash
# Monitor memory usage
free -h

# Check Python memory
ps aux | grep python

# View GPU memory (if applicable)
vcgencmd get_mem gpu
```

### Power Management

For battery-powered operation:
- Reduce camera resolution when not needed
- Lower inference FPS during idle
- Disable unused sensors
- Use governor: `cpufreq-set -g powersave`

## Logs and Debugging

### Log Locations

- Application logs: `journalctl -u lawnberry`
- Hailo logs: `/var/log/hailort.log`
- System logs: `/var/log/syslog`

### Debug Mode

```bash
# Run with debug logging
LOG_LEVEL=DEBUG python -m uvicorn backend.src.main:app --host 0.0.0.0 --port 8000
```

### Common Log Patterns

```bash
# View AI inference logs
journalctl -u lawnberry | grep -i "ai\|inference\|hailo"

# View safety events
journalctl -u lawnberry | grep -i "safety\|emergency\|interlock"

# View sensor errors
journalctl -u lawnberry | grep -i "sensor\|gps\|camera"
```
