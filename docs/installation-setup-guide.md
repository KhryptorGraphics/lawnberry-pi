# LawnBerry Pi v2 - Setup & Installation Guide

This guide covers the setup process for LawnBerry Pi v2, from hardware to first start.

## Table of Contents

1. [Hardware Requirements](#hardware-requirements)
2. [Initial Setup](#initial-setup)
3. [Software Installation](#software-installation)
4. [Basic Configuration](#basic-configuration)
5. [Branding assets](#branding-assets)
6. [Advanced Features](#advanced-features)
7. [Troubleshooting](#troubleshooting)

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
- **IMU**: Raspberry Pi Sense HAT on the Libre Alta; the Pi reads its LSM9DS1 as a stream over the
  cable (`imu.transport: remote-udp`, `imu-on-the-alta.md`). Alternative, not fitted: BNO085 on
  UART4 (`/dev/ttyAMA4`). See `imu-bno085.md`.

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

### 1. Operating system

1. Flash 64-bit Ubuntu Server 24.04 with Raspberry Pi Imager; set a user and enable SSH.
2. Update it and install what the build needs:
   ```bash
   sudo apt update && sudo apt upgrade -y
   sudo apt install -y git curl build-essential python3-dev libcap-dev i2c-tools nodejs npm
   curl -LsSf https://astral.sh/uv/install.sh | sh     # uv, the Python package manager
   ```
3. The GPS on the header UART needs `enable_uart=1` in `/boot/firmware/config.txt` and no serial
   console in `cmdline.txt`. The mower's I2C devices are on bus 3 (GPIO22/23), which needs the
   overlay line in [`tractor-platform.md`](tractor-platform.md).

### 2. Hardware assembly

1. **Mount Sensors**
   - Connect the GPS module on the GPIO UART
   - The IMU is the Sense HAT on the Libre Alta; no IMU is wired to the Pi ([`imu-on-the-alta.md`](imu-on-the-alta.md))
   - Install camera module (Pi Camera v2)

2. **Power System**
   - Feed each controller from its own battery-to-USB-C converter off the mower's 12V battery
   - Fuse every added branch; servo power never runs through the PCA9685 `V+` terminal

3. **Mower Actuation**
   - Fit the lever servos, throttle servo and relays as described in `tractor-platform.md`
   - Nothing here is validated on the mower; the bench checks are in `tractor-acceptance-criteria.md`

## Software Installation

### 1. Clone and build
```bash
sudo install -d -o "$USER" /apps/lawnberry-pi
git clone https://github.com/KhryptorGraphics/lawnberry-pi.git /apps/lawnberry-pi
cd /apps/lawnberry-pi
uv sync --frozen --all-extras --dev                  # .venv with the locked dependencies
(cd frontend && npm ci && npm run build)             # the dashboard, served from frontend/dist
cp .env.example .env && chmod 600 .env               # then edit it
```

The Pi Camera (CSI) on Ubuntu needs an extra libcamera build:
[`pi5-csi-camera-libcamera-status.md`](pi5-csi-camera-libcamera-status.md). The Hailo accelerator needs
its driver and runtime: [`deployment-guide.md`](deployment-guide.md), "Hailo Installation".

### 2. Install the services
```bash
sudo bash systemd/install_services.sh --dry-run      # shows what it would do
sudo bash systemd/install_services.sh
sudo systemctl start lawnberry-database lawnberry-backend lawnberry-health \
    lawnberry-frontend lawnberry-camera lawnberry-remote-access
sudo systemctl start lawnberry-cert-renewal.timer lawnberry-backup.timer
```

Updating an installed Pi is a different job: [`runbooks/deploy.md`](runbooks/deploy.md).

### 3. HTTPS (optional)

The installer does not set up HTTPS. `sudo bash scripts/setup_https.sh` installs nginx with a
self-signed certificate in front of the UI and the API; [`lets-encrypt.md`](lets-encrypt.md) swaps in
a real certificate. `lawnberry-cert-renewal.timer` checks the certificate daily and falls back to a
self-signed one.

## Basic Configuration

- `config/hardware.yaml`, `config/limits.yaml` and `config/tractor.yaml` are tracked in git: a
  deploy overwrites local edits. `.env`, `config/secrets.json` and the `config/*.local.yaml` files stay.
- At another property than the first, start with [`second-mower.md`](second-mower.md): it gives the
  order, and the one file (`/etc/lawnberry/site.env`) that holds this property's addresses and names.
- The dashboard is on `http://<pi-ip>:3000`, the API on port 8081 with its reference at
  `http://<pi-ip>:8081/docs`. Login is off ([`authentication-config.md`](authentication-config.md)).
- Check the backend: `curl http://localhost:8081/health`.
- **GPS and RTK corrections**: [`gps-ntrip-setup.md`](gps-ntrip-setup.md). The deployed Pi reads its
  receiver through the RTK rover services (`sudo bash systemd/install_services.sh --role rtk-rover`,
  [`runbooks/rtk-base.md`](runbooks/rtk-base.md)).
- **IMU**: on the Libre Alta ([`imu-on-the-alta.md`](imu-on-the-alta.md)).
- **Levers and throttle**: at the mower, with the engine off, step 5 of
  [`runbooks/bench-bring-up.md`](runbooks/bench-bring-up.md). The command stores the values in
  `config/tractor.local.yaml`, which a deploy leaves alone. Without them the platform stays off on
  real hardware.

## Branding assets

The settings profile keeps the SHA-256 of `branding/LawnBerryPi_logo.png` (`branding_checksum`).
`PUT /api/v2/settings` refuses a different value (422 `BRANDING_ASSET_MISMATCH`): leave the field
out, or send the one `GET /api/v2/settings` reports.

## Advanced Features

- **[GPS RTK with NTRIP](gps-ntrip-setup.md)** - RTK corrections
- **[Remote Access](remote-access-setup.md)** - Cloudflare tunnel, ngrok, own domain
- **[Authentication](authentication-config.md)** - login, the auth switch, getting back in
- **[Maps](maps-api-setup.md)** - open map sources, imagery download, GPS policy

## Troubleshooting

```bash
systemctl status lawnberry-backend lawnberry-camera lawnberry-frontend
sudo journalctl -u lawnberry-backend -f
curl http://localhost:8081/health
```

- **GPS**: `ls -l /dev/ttyAMA0`, `curl http://localhost:8081/api/v2/sensors/gps/status`, or the RTK
  page.
- **Camera**: `curl http://localhost:8081/api/v2/camera/status`.
- **IMU**: `curl http://localhost:8081/api/v2/sensors/imu/status`; no reading means the Alta's stream
  is missing ([`runbooks/imu-stream.md`](runbooks/imu-stream.md)).
- **I2C**: `sudo i2cdetect -y 3` scans the mower's bus.
- A board that does not answer: [`runbooks/recovery.md`](runbooks/recovery.md).
