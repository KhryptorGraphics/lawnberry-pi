# LawnBerryPi Hardware Feature Matrix

**Version:** 1.0  
**Purpose:** Comprehensive hardware configuration guide and capability matrix  
**Last Updated:** December 2026 (documentation reconciliation, constitution 7.0.0)

## Overview

This document provides a matrix of hardware components, their capabilities, configuration options, and compatibility information for the mower: a Toro TimeCutter MAX Havoc MyRIDE 60 in zero-turn, model 77603, with a Raspberry Pi 5 primary controller and a Libre Alta backup controller. Hardware removed by owner decisions D4 and D7 is listed only in "Removed from the design (D4/D7)"; hardware outside the baseline is listed only in "Not in baseline". A status mark in this document means the component or code exists in the project; **nothing here has been validated on the mower**. Items not yet decided are listed once in `tractor-platform.md` ("Open decisions"); the bench checks are in `tractor-acceptance-criteria.md`.

---

## Core Processing Platform

### Raspberry Pi 5 Configuration

| Component | Specification | Status | Notes |
|-----------|---------------|--------|-------|
| **CPU** | ARM Cortex-A76 Quad-core 2.4GHz | ✅ Implemented | Sufficient for all processing needs |
| **RAM** | 8GB LPDDR4X | ✅ Implemented | Supports advanced computer vision |
| **Storage** | MicroSD 64GB+ Class 10 | ✅ Implemented | High-speed card recommended |
| **GPIO** | 40-pin header | ⚠️ Used | The HaLow card owns eight pins; GPIO22/23 are the software I2C bus 3, GPIO 26 and 20 the blade PTO and engine-kill relays; the Sense HAT is on the Libre Alta |
| **Camera Interface** | CSI connector | ✅ Implemented | 1920x1080@30fps capability |
| **USB Ports** | 2x USB 3.0, 2x USB 2.0 | ✅ Utilized | Stereo camera, external devices |
| **Network** | Gigabit Ethernet + WiFi | ✅ Implemented | Dual connectivity options |

**Performance Capabilities:**
- Separate systemd units (backend, camera, frontend, outputs guard, RTK bridge and corrections, remote access, timers)
- Real-time computer vision at 30fps
- WebSocket streaming to multiple clients
- Complex mowing pattern calculations
- The EKF behind `GET /api/v2/fusion/state` advances only when that route is called

---

## Navigation and Positioning Systems

### GPS/GNSS Configuration

| Component | Model | Interface | Status | Accuracy | Features |
|-----------|-------|-----------|--------|----------|----------|
| **Primary GPS** | Quectel LC29H-DA | UART (/dev/ttyAMA0, 115200) | ✅ Implemented | RTK with corrections | Real-time corrections |
| **RTK Corrections** | NTRIP caster (configured in `.env`) | Internet | ⚠️ Configured per deployment | RTK | Forwarded by the Pi |
| **Backup GPS** | u-blox NEO-8M (non-RTK) | UART | ⚠️ Optional, listed in `spec/hardware.yaml` | 3-5m | Not fitted |

**GPS Feature Matrix:**
- ✅ Real-time positioning
- ✅ RTK correction integration  
- ✅ Multi-constellation support (GPS, GLONASS, Galileo)
- ✅ Autonomous fix acquisition
- ✅ Position accuracy monitoring
- ⚠️ Backup GPS configuration (optional)

### Inertial Measurement Unit (IMU)

| Component | Model | Interface | Status | Capabilities |
|-----------|-------|-----------|--------|--------------|
| **IMU** | Sense HAT (LSM9DS1) on the Libre Alta | Alta I2C1, 0x6A; streamed to the Pi (`imu.transport: remote-udp`) | ⚠️ Live on the Pi from the bench; not mounted on the mower | Roll and pitch; a yaw relative to start-up, not a heading |
| **Accelerometer** | LSM9DS1 (Sense HAT) | Alta I2C1 | ⚠️ Bench only | ±2 g by default (`alta_imu`, settable); gravity direction for roll and pitch |
| **Gyroscope** | LSM9DS1 (Sense HAT) | Alta I2C1 | ⚠️ Bench only | ±245°/s by default (settable); zero-rate offset learned while still |
| **Magnetometer** | LSM9DS1 (Sense HAT, 0x1C) | Alta I2C1 | ❌ Not used | No compass heading |
| **IMU (alternative)** | BNO085 9-DOF | UART (/dev/ttyAMA4) | ❌ Not fitted | Full orientation (when fitted) |

**IMU Capabilities** (designed; the Pi gets roll and pitch only. Over `tilt_threshold_degrees` the
tilt monitor latches the E-stop, on the disabled platform too: `deployment-guide.md`, "Tilt on the
default platform". Not validated on the mower):
- ⚠️ Tilt and slope detection (tilt cutoff)
- ⚠️ Collision impact detection
- ⚠️ Heading determination
- ⚠️ Motion detection
- ⚠️ Stability monitoring
- ⚠️ Drop detection

---

## Sensor Systems

### Obstacle Detection Sensors

| Sensor Type | Model | Interface | Range | Status | Use Case |
|-------------|-------|-----------|-------|--------|----------|
| **ToF Left** | VL53L0X | I2C bus 3 (0x29) | 30-2000mm | ⚠️ Code exists; not fitted (`fitted: false`) | Left side obstacles |
| **ToF Right** | VL53L0X | I2C bus 3 (0x30) | 30-2000mm | ⚠️ Code exists; not fitted | Right side obstacles |
| **Mono Vision** | Raspberry Pi Camera 2 | CSI | Visual range | ✅ Implemented | RGB scene capture |
| **Stereo Vision** | ELP-USB960P2CAM-V90 | USB | Visual range with depth cues | ⚠️ Relative depth view only | Operator's colour disparity view of the unrectified eyes (`docs/stereo-depth.md`); no calibration, so no metric depth or obstacle distance; left eye feeds the Hailo detector |

**Sensor Fusion Matrix:**
- ✅ Obstacle stop from the ToF pair (`safety/obstacle_stop.py`); a camera speed cap and hold from the Thor's stereo layer, for autonomy only and never run
- ❌ Cross-validation between sensors
- ✅ Confidence scoring (detector boxes)
- ✅ Real-time processing
- ❌ Environmental adaptation

### Environmental Monitoring

| Parameter | Sensor | Interface | Range | Status | Purpose |
|-----------|--------|-----------|-------|--------|---------|
| **Temperature** | BME280 | I2C bus 3 (0x76) | -40°C to +85°C | ⚠️ Driver exists; no reading on the Pi | Operating limits |
| **Humidity** | BME280 | I2C bus 3 (0x76) | 0-100% RH | ⚠️ Driver exists; no reading on the Pi | Moisture detection |
| **Pressure** | BME280 | I2C bus 3 (0x76) | 300-1100 hPa | ⚠️ Driver exists; no reading on the Pi | Weather prediction |

---

## Vision and AI Systems

### Camera Configuration

| Component | Specification | Status | Capabilities |
|-----------|---------------|--------|--------------|
| **Mono Camera** | Raspberry Pi Camera 2 8MP | ✅ Implemented | RGB capture and operator video |
| **Stereo Camera** | ELP-USB960P2CAM-V90 | ✅ Implemented | Left/right synchronized capture |
| **Lens** | Fixed focus | ✅ Standard | Baseline field of view |

**Vision Processing Capabilities:**
- ✅ Real-time object detection
- ✅ Obstacle identification
- ❌ Edge detection for boundaries
- ❌ Color-based grass detection
- ✅ Hailo-8L inference (installed on the Pi 5)

### AI Acceleration

| Component | Model | Interface | Status | Performance Gain |
|-----------|-------|-----------|--------|------------------|
| **Hailo-8L** | M.2 AI accelerator | PCIe/M.2 | ✅ Installed on the deployed Pi 5 | Measured on HailoRT 4.24.0: YOLO26s 41.7 FPS, YOLO26m 20.6 FPS; HEFs compiled for `hailo8l` |
| **Google Coral TPU** | USB Accelerator | USB 3.0 | ❌ Listed in spec; no Coral code | pycoral is banned from the main environment |

**AI Enhancement Matrix:**
- ✅ Object detection on the Hailo-8L (benchmarked, not validated on the mower)
- ❌ TPU-accelerated object detection (no Coral fitted)
- ⚠️ Cut-line (mown/unmown) segmentation code on the Libre Alta; no model deployed
- ❌ Custom lawn-specific AI models (trained on the Thor; none deployed)
- ❌ CPU inference fallback for the detector

---

## Power Management System

### Battery Configuration

| Component | Specification | Status | Capabilities |
|-----------|---------------|--------|--------------|
| **Primary Battery** | The mower's own 12V nominal starting battery | Mower component | Charging and cranking transients; chemistry and capacity not recorded |

**Battery Monitoring Features:**
- ⚠️ Voltage/current monitoring code (INA3221 channel 3); the part is not fitted (`power_monitor: false`)
- ⚠️ Low-voltage thresholds in `config/limits.yaml`: warning below 12.0 V, critical below 11.5 V held for 10 s (owner ruling R13); measured values still owed

### Power Monitoring

| Channel | Monitor Point | Sensor | Status | Purpose |
|---------|---------------|--------|--------|---------|
| **Channel 1** | Unused | INA3221 | ⚠️ Available | Not connected |
| **Channel 2** | Unused | INA3221 | ⚠️ Available | Not connected |
| **Channel 3** | Battery | INA3221 | ⚠️ Not fitted | Consumption monitoring (50 A / 75 mV shunt, 0.0015 Ω) |

---

## Mower Actuation (Toro 77603 conversion)

The mower is a converted Toro TimeCutter MAX Havoc MyRIDE 60 in zero-turn (gas engine, twin-lever
hydrostatic drive). There is no steering, gas pedal, clutch, or gear selector — each drive lever's
position sets that side's speed/direction directly. Enabled via `config/tractor.yaml`
`enabled: true`; see `docs/tractor-platform.md`. Acceptance criteria are in
`docs/tractor-acceptance-criteria.md`; none is met.

| Component | Specification | Status | Notes |
|-----------|---------------|--------|-------|
| **left_lever** | Positional, Pi PCA9685 I2C PWM (ch 0), through the servo multiplexer | ⚠️ Code exists; not validated on the mower | −1 (full reverse)..0 (neutral)..+1 (full forward) |
| **throttle** | Positional, Pi PCA9685 I2C PWM (ch 1) | ⚠️ Code exists; not validated on the mower | 0 (idle)..1 (full RPM); stays on the Pi's board (owner ruling R6) |
| **right_lever** | Positional, Pi PCA9685 I2C PWM (ch 2), through the servo multiplexer | ⚠️ Code exists; not validated on the mower | −1 (full reverse)..0 (neutral)..+1 (full forward) |
| **Starter** | None: removed (owner ruling R4) | — | Software cannot crank; a person starts the engine with the key |
| **Engine kill** | Energise-to-run GPIO relay (GPIO 20) | ⚠️ Every stop drops it; nothing energises it yet | `tractor-platform.md`, open decision 22 |
| **Blade (PTO)** | Software on/off requirement; relay on GPIO 26 (R23) | ❌ No engaging contact designed (conflict C1) | The carrier wires two permission contacts in series |
| **Tilt cutoff** | Sense HAT LSM9DS1 IMU on the Libre Alta | ⚠️ Runs with the platform enabled or not: over the limit latches the E-stop; not validated on the mower | 200 ms not measured on the mower (Constitution Principle VI) |

**Known gaps** (verified, not speculative): the actuation transport is PCA9685 I2C PWM; the earlier
serial RC-PWM transport is gone. `tractor_service.py` drives the levers, the throttle and the PTO
relay and drops the engine-kill relay on a stop; there is no starter. The software-only
peer heartbeat runs on the Pi 5 and the Libre Alta. Losing the Alta stops the mower (owner ruling
R36); the Alta commands no output and only reports. Do not treat lever actuation as field-ready: every item in `docs/tractor-acceptance-criteria.md` is
unchecked and nothing has been tested on the mower.

---

## Communication Systems

### Primary Communication

| Interface | Protocol | Status | Usage |
|-----------|----------|--------|-------|
| **WiFi** | 802.11n/ac | ✅ Implemented | Primary connectivity |
| **Ethernet** | Gigabit | ✅ Available | Backup/setup |
| **Bluetooth** | 5.0 | ⚠️ Available | Maintenance only |
| **Wi-Fi HaLow** | 802.11ah | ⚠️ Per controller; `GET /api/v2/halow/link` reports the Pi 5's | The Pi 5 is a station of the Orange Pi 4 Pro's access point, the Alta of the Pi Zero 2 W's with the Orange Pi as its fallback (`halow-topology.md`) |

### Internal Communication

| Interface | Protocol | Devices | Status |
|-----------|----------|---------|--------|
| **I2C Bus** | `i2c-gpio` bus 3 (GPIO22 SDA, GPIO23 SCL) | ToF, INA3221, BME280, PCA9685, OLED (spec) | ⚠️ I2C1 is off (`dtparam=i2c_arm=off`): GPIO3 is the HaLow card's WAKE. Nothing answered at 0x29, 0x30, 0x40 or 0x76 on bus 3 (2026-12-10) |
| **UART** | Various baud | GPS; BNO085 (alternative IMU, not fitted) | ✅ GPS implemented |
| **USB** | USB 3.0 | Stereo camera | ✅ Implemented |
| **GPIO** | Digital I/O | Relays, switches | ✅ Implemented |

---

## Display and User Interface

### On-Board Display

| Component | Specification | Status | Capabilities |
|-----------|---------------|--------|--------------|
| **OLED Display** | SSD1306 128x64 | ❌ No driver in the repository; fitting not recorded | Status information |
| **Interface** | I2C bus 3 (0x3c) | ⚠️ Listed in spec | Real-time updates |
| **Backlight** | None (OLED) | ✅ Self-lit | Day/night readable |

**Display Information:**
- ❌ Nothing drives the display today

### Remote Interface

| Interface | Type | Status | Capabilities |
|-----------|------|--------|--------------|
| **Web UI** | Responsive web app | ✅ Implemented | Full system control |
| **Mobile App** | Web app manifest (no service worker) | ✅ Available | Touch-optimized |
| **API Access** | REST + WebSocket | ✅ Implemented | Developer integration |

---

## Not in baseline

None of the following is part of the baseline, implemented or supported. Each would need a
`spec/hardware.yaml` entry and an owner decision first. Not validated for the Pi 5.

| Component | Interface | Status | Note |
|-----------|-----------|--------|------|
| **RC receiver** (PPM/PWM manual override) | PPM/PWM | ❌ Not in baseline | Changes the control and safety model |
| **Emergency remote / handset E-stop** | 2.4GHz | ❌ Not in baseline | Owner decision D3: no added physical E-stop; the E-stop is the software path |
| **LiDAR** | USB/Serial | ❌ Not in baseline | Model unspecified |
| **Radar** | GPIO/SPI | ❌ Not in baseline | — |
| **Ground sensors** (soil moisture, pH) | I2C/ADC | ❌ Not in baseline | — |
| **Physical weather station** | I2C/1-Wire | ❌ Not in baseline | No external weather source is configured; the BME280 is the only environmental sensor in the spec |
| **Light-level sensor** | I2C/ADC | ❌ Not in baseline | — |
| **Backup battery** (12V SLA) | — | ❌ Not in baseline | The mower's own starting battery is the only supply |
| **Night-vision IR camera, pan/tilt mount** | — | ❌ Not in baseline | — |
| **Intel Movidius Neural Compute Stick** | USB 3.0 | ❌ Not in baseline | Not supported |
| **NVIDIA Jetson Nano** | GPIO/USB | ❌ Not in baseline | Not supported |

---

## Hardware Configuration Matrix

### Standard Configuration (Current Implementation)

| System | Components | Status | Capability Level |
|--------|------------|--------|------------------|
| **Processing** | Pi 5 8GB | ✅ Complete | Professional |
| **Navigation** | RTK GPS + Sense HAT IMU (on the Alta) | ⚠️ On the Pi 5 bench: RTK float and fixed; the IMU gives roll and pitch, no heading | RTK when corrections are received |
| **Sensors** | ToF + Camera + Environmental | ⚠️ Cameras work; ToF not fitted, no BME280 reading | Comprehensive once fitted |
| **Power** | Mower 12V starting battery | Mower component | Chemistry and capacity not recorded |
| **Communication** | WiFi + I2C + UART | ✅ Complete | Fully connected |
| **Safety** | Software chain only (D3) | ⚠️ Not validated on the mower | See `tractor-acceptance-criteria.md` |

### Enhanced Configuration (With Optional Components)

| System | Additional Components | Status | Capability Gain |
|--------|----------------------|--------|-----------------|
| **AI Processing** | Google Coral TPU (isolated venv) | ❌ No code | Alternate accelerator; the Hailo-8L is already installed |
| **Advanced Sensors** | Additional ToF only | ⚠️ Compatible | Per spec |

### Minimal Configuration (Cost-Optimized)

| System | Reduced Components | Impact | Cost Savings |
|--------|-------------------|--------|--------------|
| **Processing** | Pi 5 8GB | Moderate | 20% reduction |
| **GPS** | Standard GPS (no RTK) | Reduced accuracy | 40% GPS cost |
| **Sensors** | Single ToF sensor | Reduced safety | 30% sensor cost |

---

## Pin Usage and Expansion Capabilities

### GPIO Pin Allocation

| Physical Pin | GPIO | Function | Device | Status |
|--------------|------|----------|--------|--------|
| 15 | 22 | SDA | I2C bus 3 (`i2c-gpio`, ruling R22) | ✅ Used |
| 16 | 23 | SCL | I2C bus 3 (`i2c-gpio`, ruling R22) | ✅ Used |
| 11 | 17 | Output | Left ToF Shutdown | ⚠️ Registered; the shipped config names no shutdown pin |
| 13 | 27 | Output | Right ToF Shutdown | ⚠️ Registered; the shipped config names no shutdown pin |
| 37 | 26 | Output | Blade PTO relay (ruling R23) | ⚠️ `config/tractor.yaml`; relay not wired |
| 38 | 20 | Output | Engine-kill relay (ruling R23) | ⚠️ `config/tractor.yaml`; relay not wired |
| 32 | 12 | TX | BNO085 TX (UART4) | ⚠️ Alternative IMU; not fitted |
| 33 | 13 | RX | BNO085 RX (UART4) | ⚠️ Alternative IMU; not fitted |
| 3 | 2 | - | Free on the Pi (I2C1 is off) | ⚠️ Free |
| 5 | 3 | - | HaLow card WAKE | ✅ Used |
| 7 | 4 | - | HaLow card | ✅ Used |
| 29 | 5 | - | HaLow card RESET | ✅ Used (never a relay pin) |
| 21 | 9 | - | HaLow card SPI0 MISO | ✅ Used |
| 19 | 10 | - | HaLow card SPI0 MOSI | ✅ Used |
| 23 | 11 | - | HaLow card SPI0 SCLK | ✅ Used |
| 24 | 8 | - | HaLow card SPI0 CE0 | ✅ Used |
| 22 | 25 | - | HaLow card | ✅ Used |
| 18 | 24 | - | Free on the Pi | ⚠️ Free |
| 31 | 6 | - | **Available** (its ToF interrupt row was removed, ruling R24) | ⚠️ Free |
| 26 | 7 | - | **Available** | ⚠️ Free |

Relay pins (owner ruling R23): blade PTO GPIO 26, engine kill GPIO 20 (`config/tractor.yaml`); there
is no starter relay. They must pass `scripts/check_hardware_pin_conflicts.py`.

### I2C Device Addresses

| Address | Device | Status | Notes |
|---------|--------|--------|-------|
| 0x29 | Left ToF Sensor (Pi bus 3) | ⚠️ Not fitted | Default address |
| 0x30 | Right ToF Sensor (Pi bus 3) | ⚠️ Not fitted | Reprogrammed address |
| 0x3c | OLED Display (Pi bus 3) | ⚠️ In spec; fitting not recorded | Standard SSD1306 |
| 0x40 | Power Monitor (Pi bus 3) | ⚠️ Not fitted | INA3221 |
| 0x41 | Pi PCA9685 (bus 3) | ⚠️ Configured | Set in `config/tractor.yaml`; the Alta's board is not yet registered |
| 0x76 | Environmental Sensor (Pi bus 3) | ⚠️ No reading | BME280 |
| 0x1c | Sense HAT LSM9DS1 magnetometer (Alta I2C1) | ✅ On the Alta | Not used by the backend |
| 0x46 | Sense HAT LED matrix and joystick (Alta I2C1) | ✅ On the Alta | Not used by the backend |
| 0x5c | Sense HAT LPS25H pressure (Alta I2C1) | ✅ On the Alta | Not used by the backend |
| 0x5f | Sense HAT HTS221 humidity (Alta I2C1) | ✅ On the Alta | Not used by the backend |
| 0x6a | Sense HAT LSM9DS1 accelerometer and gyroscope (Alta I2C1) | ✅ Streamed to the Pi | The IMU (`imu.transport: remote-udp`) |
| 0x48 | **Available** | ⚠️ Free | ADC expansion |
| 0x50 | Not identified | ⚠️ Answered on the Pi 5's bus 1 (2026-12-04) | Not in `spec/hardware.yaml` |
| 0x51-0x57 | **Available** | ⚠️ Free | EEPROM range |

### Expansion Capabilities

**Available Interfaces:**
- Free GPIO pins: see the table above (the HaLow card owns GPIO 3, 4, 5, 8, 9, 10, 11 and 25; bus 3 GPIO22/23; relays GPIO 26 and 20; ToF shutdown GPIO17/27)
- USB ports (two 3.0, two 2.0)
- SPI interface available
- Additional UART via GPIO

**Potential Expansions:**
- Additional ToF sensors (front/rear)
- Soil moisture sensors
- Advanced lighting systems
- Security cameras
- Emergency beacons

---

## Installation and Configuration Guide

### Hardware Setup Sequence

1. **Core Assembly:**
   - Mount the Raspberry Pi 5 and the Libre Alta (computer-box carrier, `hardware/mounts/carrier_77603`)
   - Install sensors per pin mapping
   - Connect power distribution

2. **Sensor Installation:**
   - Mount ToF sensors at front corners
   - Mount the Libre Alta's Sense HAT and set `imu.mounting` to match
   - Mount camera with clear field of view
   - Install environmental sensor

3. **Power System:**
   - The mower's own starting battery (no added pack)
   - Connect power monitoring

4. **Verification:**
   - Test all sensor connections
   - Verify power system operation
   - Confirm GPIO pin assignments
   - Validate communication interfaces

### Configuration Requirements

**Software Configuration:**
- Hardware configuration in `config/hardware.yaml`
- Pin mapping verification required
- Sensor calibration recommended
- Power thresholds adjustment

**Hardware Configuration:**
- GPS antenna positioning for sky view
- Camera angle and focus adjustment
- Sensor mounting and protection

---

## Troubleshooting Matrix

### Common Hardware Issues

| Symptom | Possible Cause | Hardware Check | Solution |
|---------|----------------|----------------|----------|
| **No GPS fix** | Antenna obstruction | Sky view clearance | Relocate antenna |
| **ToF sensor errors** | Dirty sensor face | Visual inspection | Clean sensor lens |
| **Power issues** | Connection problems | Voltage measurements | Check all connections |
| **Camera not working** | Cable/connection | CSI cable check | Reseat camera cable |
| **I2C device missing** | Address conflict | I2C scan | Check address assignment |

### Diagnostic Tools

**Hardware Tests:**
- GPIO test scripts
- I2C device scanning
- Sensor individual testing
- Power system monitoring
- Communication verification

**Built-in Diagnostics:**
- System health dashboard
- Sensor status monitoring
- Power consumption tracking
- Error logging and analysis

---

## Maintenance Schedule

### Hardware Maintenance Matrix

| Component | Frequency | Maintenance Task | Tools Required |
|-----------|-----------|------------------|----------------|
| **Camera** | Weekly | Clean lens | Soft cloth |
| **ToF Sensors** | Weekly | Clean sensor face | Cotton swabs |
| **Connections** | Monthly | Inspect and tighten | Screwdrivers |
| **Battery** | Quarterly | Performance test | Multimeter |
| **Mechanical** | Seasonally | Lubricate, inspect | Lubricants |

### Replacement Schedule

| Component | Expected Life | Replacement Indicator |
|-----------|---------------|----------------------|
| **MicroSD Card** | 2-3 years | Performance degradation |
| **Battery** | 5-8 years | Capacity < 80% |
| **Camera** | 3-5 years | Image quality decline |
| **Sensors** | 5-10 years | Accuracy drift |
| **Motors** | 3-5 years | Performance issues |

---

## Specifications Summary

### System Capabilities Matrix

| Capability | Current Implementation | Optional Enhancement | Future Potential |
|------------|----------------------|---------------------|------------------|
| **Positioning Accuracy** | <10cm RTK | <2cm with base station | mm-level precision |
| **Obstacle Detection** | 0.03-2m ToF + vision | — | — |
| **Operation Time** | Not recorded (petrol mower) | — | — |
| **AI Processing** | Hailo-8L (benchmarked) | Coral USB (isolated) | Edge AI integration |
| **Connectivity** | WiFi primary | — | — |
| **Weather Resistance** | Not rated (printed enclosure, see `hardware.md`) | Rated commercial enclosure | — |

**Performance Benchmarks:**
- Sensor rates, navigation accuracy, power draw and network latency: not measured on the mower
- Safety response time: E-stop latency is tiered by actuator class (constitution Principle VI); not measured on the mower

---

## Software Integration Features (V2 API)

### Backend Services

| Service | Purpose | Status | Key Features |
|---------|---------|--------|--------------|
| **WebSocketHub** | Telemetry broadcast | ✅ Implemented | WebSocket topics |
| **SensorManager** | Hardware sensor coordination | ✅ Implemented | Sensor reads and status |
| **TractorControlService** | Mower actuation (levers, throttle, blade, engine kill) | ⚠️ Disabled by default; not validated on the mower | Safety interlocks, authorization, E-stop |
| **Map routes** (`api/routers/maps.py`) | Map configuration | ✅ Implemented | Stored as JSON, fallback support |
| **Settings routes** (`api/routers/settings.py`) | Configuration management | ✅ Implemented | Profile versioning, validation |

### Frontend Components

| Component | Purpose | Status | Capabilities |
|-----------|---------|--------|--------------|
| **SystemStore** | Telemetry state management | ✅ Implemented | Real-time updates, error handling |
| **TractorStore** | Tractor state and commands | ✅ Implemented | Interlocks, command queuing |
| **MapStore** | Map configuration state | ✅ Implemented | Boundary editing, marker management |
| **DashboardView** | System overview UI | ✅ Implemented | Telemetry display, status cards |
| **MapsView** | Interactive map UI | ✅ Implemented | Boundary editor, zone management |
| **SettingsView** | Configuration UI | ✅ Implemented | Profile management, validation |
| **DocsHubView** | Documentation browser | ✅ Implemented | Offline bundle support |

### API Endpoints (V2)

| Endpoint Category | Count | Status | Features |
|------------------|-------|--------|----------|
| **Telemetry** | 3 | ✅ Complete | Stream, export, ping |
| **Maps** | 8 | ✅ Complete | Configuration, zones, locations, imagery |
| **Settings** | 13 | ✅ Complete | Profile, maps, security, system, GPS policy, remote access |
| **Documentation** | 5 | ✅ Complete | List, read, bundle, checksums, freshness |
| **Planning** | 4 (schedules: 12) | ✅ Complete | Job management, schedules as reminders |
| **AI** | 10 | ✅ Complete | Detectors, cut line, model, metrics, Thor stereo results |

### WebSocket Topics

| Topic | Purpose | Update Rate | Status |
|-------|---------|-------------|--------|
| **telemetry/updates**, **telemetry.{power,navigation,system,weather,tractor}** | Sensor and platform data | 5Hz default and constitutional minimum (7.0.0); a client may request 5-10Hz | ✅ Active |
| **telemetry.controllers**, **telemetry.detections** | Controller link, camera detections | 5Hz | ✅ Active |
| **jobs.progress** | Job progress | On event | ✅ Active |
| **system.{connectivity,health,performance}** | System state | With telemetry | ✅ Active |

### Data Models

| Model Category | Models | Status | Validation |
|----------------|--------|--------|------------|
| **Telemetry** | 8 models | ✅ Complete | Pydantic v2 |
| **Control** | 4 models | ✅ Complete | Pydantic v2 |
| **Maps** | 5 models | ✅ Complete | GeoJSON + Shapely |
| **Settings** | 9 models | ✅ Complete | Branding checksums |
| **Planning** | 3 models | ✅ Complete | Pydantic v2 |

### Constitutional Compliance

| Requirement | Implementation | Status | Validation Method |
|-------------|----------------|--------|-------------------|
| **Latency Targets** | ≤250ms | ⚠️ Reported: the dashboard telemetry adds a remediation note above it | `tests/integration/test_telemetry_perf.py` |
| **Audit Logging** | E-stop, tractor commands, attestation and settings changes | ⚠️ Not every state change | Audit trail verification |
| **Remediation Links** | Some errors carry docs links | ⚠️ Not all errors | Error response inspection |
| **Branding Validation** | Checksum verification | ✅ Implemented | Settings validation |
| **SIM Mode Coverage** | All hardware operations | ✅ Implemented | Test suite verification |
| **Offline Documentation** | Bundle generation | ✅ Implemented | Archive creation script |

## Removed from the design (D4/D7)

Owner decisions D4 and D7 (2026-11-21) removed the earlier push-mower platform and the panel
charging hardware. Listed here so older references can be recognized; none is a feature.

| Item | What it was | Status |
|------|-------------|--------|
| RoboHAT RP2040 drive controller, Cytron MDDRC10, L298N fallback, Hall encoders, worm-gear drive motors | Push-mower differential drive | Removed (D4) |
| IBT-4 H-bridge blade driver (GPIO 24/25) and 997 blade motor | Push-mower blade | Removed (D4) |
| HC-SR04 ultrasonic sensors (and the later four-JSN-SR04T target) | Obstacle sensing | Removed (D4) |
| RoboHATService / MotorService | Push-mower drive bridge | Removed (D4); code scheduled for deletion |
| ControlView (`/control` joystick page) | Push-mower control page | Removed (D4); `/control` redirects to `/tractor` |
| `/api/v2/control/drive`, `/api/v2/control/blade` | Push-mower control endpoints | Removed (D4) |
| 24V servo power (ASMC-04B, 12V-to-24V boost) | Superseded lever-servo supply | Removed |
| LiFePO4 30 Ah pack, solar panel, Victron charge controller | Push-mower energy system | Removed (D7, constitution 5.0.0) |
| u-blox ZED-F9P as the rover receiver | GNSS | Not in baseline: the LC29H-DA is the rover receiver; a ZED-F9P is only a base-station comparison candidate (register D-11) |

---

**Document Version:** 2.2  
**Last Updated:** December 2026 (documentation reconciliation, constitution 7.0.0)

This hardware feature matrix provides comprehensive information for planning, deploying, and maintaining LawnBerryPi systems across different hardware configurations and use cases. For V2 API details and operational procedures, see [OPERATIONS.md](OPERATIONS.md).
