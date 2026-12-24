# LawnBerry Pi v2 - Complete Setup & Installation Guide

This comprehensive guide covers the complete setup process for LawnBerry Pi v2, from hardware assembly to advanced configuration.

## Table of Contents

1. [Hardware Requirements](#hardware-requirements)
2. [Initial Setup](#initial-setup)
3. [Software Installation](#software-installation)
4. [Basic Configuration](#basic-configuration)
5. [Advanced Features](#advanced-features)
6. [Troubleshooting](#troubleshooting)
7. [Migration from v1](#migration-from-v1)

## Hardware Requirements

### Primary Platform
- **Raspberry Pi 5** (4GB/8GB/16GB)
- **Ubuntu 24.04 64-bit** (as deployed on the Pi 5)
- **MicroSD Card**: 32GB minimum, Class 10 or better
- **Power Supply**: Official Pi 5 27W USB-C power adapter

### Compatible Platform
- **Raspberry Pi 4B** (4GB or 8GB RAM)
- **64-bit Ubuntu**
- **MicroSD Card**: 32GB minimum, Class 10 or better
- **Power Supply**: Official Pi 4 15W USB-C power adapter

### Required Sensors & Hardware (reference spec/hardware.yaml)

#### Navigation & Positioning
- **GPS Module**: GPIO UART module
   - Baseline: Quectel LC29H-DA via UART (`/dev/ttyAMA0`, 115200 baud)
   - Alternative listed in `spec/hardware.yaml`: u-blox NEO-8M via UART (non-RTK)
- **IMU**: Raspberry Pi Sense HAT, fitted to the deployed Pi 5: its LSM9DS1 on I2C1 at 0x6A
  (`imu.transport: lsm9ds1-i2c`); its pins overlap the HaLow card's (`tractor-platform.md`, open
  decision 18). Alternative, not fitted: BNO085 on UART4 (`/dev/ttyAMA4`). See `imu-bno085.md`.

#### Camera System
- **Pi Camera Module v2** (baseline primary)
- **Camera Cable**: 15-pin to 22-pin adapter if needed

#### Proximity & Safety
- No physical E-stop is added (owner decision, constitution 6.0.0): the E-stop is the software path

#### Motor & Power
- **Mower actuation**: PCA9685 servo drivers and relays on a Toro TimeCutter 77603 zero-turn conversion; see `tractor-platform.md`
- **Battery**: the mower's own 12V starting battery
- **Power**: battery-to-USB-C converters for the controllers; makes and models are an open decision (`tractor-platform.md`, "Open decisions")

#### Not in baseline
Mentioned by earlier versions of this guide; none is supported, and each would need a
`spec/hardware.yaml` entry first: USB GPS dongles (for example BU-353S4), the u-blox NEO-9M
(kept only as a doc-level suggestion), and the BNO055 and MPU-9250 IMUs as backups (check code
support before use). The LSM9DS1 recommendation is withdrawn.

#### Removed from the design (D4)
The push-mower drive and blade hardware (RoboHAT / Cytron / L298N drive, IBT-4 blade driver, drive
motors and encoders) is removed; it is not part of this build.

## Initial Setup

### 1. Prepare the operating system (64-bit Ubuntu 24.04 as deployed)

1. **Download and Flash OS**
   ```bash
   # Download Raspberry Pi Imager
   # Flash 64-bit Ubuntu 24.04 to SD card
   # Enable SSH and set user credentials during flash
   ```

2. **Boot and Initial Config**
   ```bash
   # Boot Pi and connect via SSH
   ssh pi@<pi-ip-address>
   
   # Update system
   sudo apt update && sudo apt upgrade -y
   
   # Enable required interfaces
   sudo raspi-config
   # Enable: Camera, I2C, SPI, Serial (login shell disabled)
   ```

3. **Install Dependencies**
   ```bash
   # Install system dependencies
   sudo apt install -y python3-pip python3-venv git nginx sqlite3 \
                       build-essential cmake pkg-config libjpeg-dev \
                       libtiff5-dev libpng-dev libavcodec-dev \
                       libavformat-dev libswscale-dev libgtk2.0-dev \
                       libcanberra-gtk-module libatlas-base-dev \
                       gfortran libhdf5-dev libhdf5-serial-dev \
                       python3-dev
   
   # Install Node.js for frontend (if building UI locally)
   curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash -
   sudo apt install -y nodejs
   ```

### 2. Hardware Assembly (Pi 4B/5 compatible)

1. **Mount Sensors**
   - Connect the GPS module on the GPIO UART
   - The IMU is planned on UART4 (BNO085); none is fitted to the deployed Pi
   - Install camera module (Pi Camera v2)

2. **Power System**
   - Feed each controller from its own battery-to-USB-C converter off the mower's 12V battery
   - Fuse every added branch; servo power never runs through the PCA9685 `V+` terminal

3. **Mower Actuation**
   - Fit the lever servos, throttle servo and relays as described in `tractor-platform.md`
   - Nothing here is validated on the mower; the bench checks are in `tractor-acceptance-criteria.md`

## Software Installation

### 1. Clone Repository
```bash
cd /home/pi
git clone https://github.com/acredsfan/lawnberry_pi.git lawnberry
cd lawnberry
```

### 2. Backend Setup (Python 3.12 as deployed; >=3.11,<3.13 supported)
```bash
# Use uv for reproducible installs (preferred)
uv sync

# Optional: create venv manually
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 3. Frontend Setup (optional on headless Pi)
```bash
cd ../frontend
npm install
npm run build
```

### 4. Install systemd Services
```bash
cd systemd
sudo bash install_services.sh
```

### 5. Automatic HTTPS (Zero-Touch)

HTTPS is configured automatically during setup with a self-signed certificate, and seamlessly upgrades to a valid Let's Encrypt certificate when you provide your domain and email in `.env`.

1) Self-signed baseline (automatic):
   - `scripts/setup.sh` installs nginx (if missing), creates a self-signed cert under `/etc/lawnberry/certs/selfsigned`, configures HTTP→HTTPS redirect, ACME challenge path, and WebSocket proxying.
   - The site becomes reachable at `https://<pi-ip>/` immediately (your browser will warn about the self-signed certificate until a valid one is installed).

2) Zero-touch Let’s Encrypt (recommended):
   - Edit `./.env` and set:
     - `LB_DOMAIN=your.domain`
     - `LETSENCRYPT_EMAIL=you@domain.com`
     - Optional: `ALT_DOMAINS=www.your.domain,api.your.domain`
     - Optional (for DNS-01 and wildcards): `CLOUDFLARE_API_TOKEN=cf_...`
   - Re-run `scripts/setup.sh` or reboot. The setup will provision a valid cert automatically and migrate nginx to use it.

3) Auto-renewal, validation, and fallback:
   - A daily systemd timer (`lawnberry-cert-renewal.timer`) runs `scripts/renew_certificates.sh` to renew LE certs, validate expiry, and reload nginx.
   - If renewal fails or the certificate is near expiry, the script falls back to a self-signed certificate automatically to maintain HTTPS availability.
   - Logs are written to syslog with the tag `lawnberry-cert`.

Check status and logs:
```bash
systemctl list-timers | grep lawnberry-cert-renewal
journalctl -u lawnberry-cert-renewal.service -n 100 --no-pager
```

Validate HTTPS/ACME locally (no real cert required):
```bash
# Run safe validation (installs nginx if needed when flag provided)
./scripts/validate_https_setup.sh --install-nginx

# What it checks
# - nginx syntax and service status
# - ACME challenge path served on http://127.0.0.1/.well-known/acme-challenge
# - TLS handshake + HTTP response on https://127.0.0.1/
```

## Basic Configuration

> **Note (2026-12-04):** the package installs no `lawnberry-pi` command (`pyproject.toml` has no
> console script). The `lawnberry-pi ...` commands in the rest of this guide do not exist; use the
> dashboard, `config/*.yaml` and `.env` instead.

### 1. Initial System Config
```bash
# Start configuration wizard
sudo lawnberry-pi config --setup-wizard

# This will guide you through:
# - Network configuration
# - Basic authentication setup
# - Hardware calibration
# - Safety settings
```

### 2. Test Installation
```bash
# Enable and start services
sudo systemctl enable --now lawnberry-backend lawnberry-health lawnberry-sensors

# Check service status
sudo systemctl status lawnberry-backend

# Test API (port 8081)
curl http://localhost:8081/health

# Access web interface (if running frontend)
# Open browser to http://<pi-ip>:3000
```

3. **Hardware Calibration**

1. **GPS Calibration & RTK Configuration**
   
   For high-precision RTK GPS with NTRIP corrections, see the comprehensive guide:
   - **[GPS RTK with NTRIP Configuration Guide](gps-ntrip-setup.md)** - Complete instructions for cm-level accuracy
   
   Basic GPS testing:
   ```bash
   # Test GPS acquisition
   lawnberry-pi calibrate gps --test-acquisition
   
   # Set home position
   lawnberry-pi calibrate gps --set-home-position
   ```

2. **IMU Calibration**
   ```bash
   # Calibrate magnetometer (follow on-screen instructions)
   lawnberry-pi calibrate imu --magnetometer
   
   # Calibrate accelerometer and gyroscope
   lawnberry-pi calibrate imu --accel-gyro
   ```

3. **Lever and Throttle Calibration**
   At the mower, with the engine off: step 5 of [`runbooks/bench-bring-up.md`](runbooks/bench-bring-up.md).
   The command stores the values in `config/tractor.local.yaml`, which a deploy leaves alone. Without
   them the platform stays off on real hardware.

## Advanced Features

For detailed configuration of advanced features, see the dedicated guides:

- **[GPS RTK with NTRIP Configuration](gps-ntrip-setup.md)** - RTK GPS with centimeter-level accuracy
- **[Remote Access Setup](remote-access-setup.md)** - Cloudflare tunnels, ngrok, custom domains
- **[Authentication Configuration](authentication-config.md)** - Multi-factor auth, OAuth integration
- **[Maps API Setup](maps-api-setup.md)** - Google Maps, OpenStreetMap configuration

### Quick Links to Advanced Setup

1. **Remote Access** (Recommended)
   ```bash
   # Configure Cloudflare tunnel (most secure)
   lawnberry-pi config remote-access --setup-cloudflare
   
   # Alternative: ngrok setup
   lawnberry-pi config remote-access --setup-ngrok
   ```

2. **Enhanced Authentication**
   ```bash
   # Enable TOTP two-factor authentication
   lawnberry-pi config auth --level totp --setup-totp
   
   # Configure Google OAuth
   lawnberry-pi config auth --level google --setup-oauth
   ```

3. **Maps & Navigation**
   ```bash
   # Configure Google Maps API
   lawnberry-pi config maps --provider google --api-key YOUR_KEY
   
   # Set up OpenStreetMap fallback
   lawnberry-pi config maps --provider osm --enable-fallback
   ```

## Troubleshooting

### Common Issues

1. **GPS Not Working**
   ```bash
   # Check GPS device
   lsusb | grep GPS
   dmesg | grep tty
   
   # Test GPS directly
   sudo cat /dev/ttyACM0  # or /dev/ttyUSB0
   
   # Check permissions
   sudo usermod -a -G dialout pi
   ```

2. **Camera Issues**
   ```bash
   # Test camera
   libcamera-hello --display 0
   
   # Check camera interface
   sudo raspi-config  # Enable camera
   
   # Verify camera detection
   libcamera-hello --list-cameras
   ```

3. **I2C Sensor Issues**
   ```bash
   # Check I2C devices
   sudo i2cdetect -y 1
   
   # Test IMU communication
   lawnberry-pi test imu --verbose
   ```

4. **Network Connectivity**
   ```bash
   # Check network status
   ping -c 4 8.8.8.8
   
   # Test API endpoints
   curl http://localhost:8081/api/v1/health/readiness
   
   # Check service logs
   sudo journalctl -u lawnberry-backend -f
   ```

### Performance Optimization (Pi 4B vs Pi 5)

1. **System Performance**
   ```bash
   # Optimize Pi performance
   echo 'gpu_mem=128' | sudo tee -a /boot/config.txt
   echo 'dtoverlay=disable-bt' | sudo tee -a /boot/config.txt
   
   # Enable performance governor
   echo 'performance' | sudo tee /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
   ```

2. **Database Optimization**
   ```bash
   # Optimize SQLite for Pi
   lawnberry-pi optimize database --vacuum --reindex
   ```

## Migration from v1

### Backup v1 Data
```bash
# Create backup of v1 system
sudo systemctl stop lawnberry-v1
cp -r .-v1/data .-v1-backup/
```

### Import Configuration
```bash
# Import v1 settings to v2
lawnberry-pi migrate from-v1 --config-path .-v1/config.json

# Import zone definitions
lawnberry-pi migrate zones --from-v1-db .-v1/data/zones.db

# Import job history (optional)
lawnberry-pi migrate jobs --from-v1-db .-v1/data/jobs.db
```

### Verification
```bash
# Verify migration
lawnberry-pi verify migration --check-zones --check-config

# Test basic functionality
lawnberry-pi test --all
```

## Next Steps

After completing the basic setup:

1. **Configure Remote Access** - Set up secure remote connectivity
2. **Set Up Maps Integration** - Configure mapping providers
3. **Enable Advanced Authentication** - Add multi-factor security
4. **Configure AI Training** - Set up machine learning features
5. **Create Mowing Zones** - Define cutting areas and patterns
6. **Schedule Automated Jobs** - Set up recurring mowing schedules

## Support & Resources

- **Documentation**: `./docs/`
- **Configuration**: `lawnberry-pi config --help`
- **Logs**: `sudo journalctl -u lawnberry-backend -f`
- **Web Interface**: `http://<pi-ip>:3000`
- **API Documentation**: `http://<pi-ip>:8081/docs`

For additional help, consult the troubleshooting guides or check system logs for detailed error information.