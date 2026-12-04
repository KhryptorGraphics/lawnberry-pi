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
| **GPIO** | 40-pin header | ⚠️ Used | Header pin 32 has two claimed roles (open decision 16); the HaLow card owns seven pins |
| **Camera Interface** | CSI connector | ✅ Implemented | 1920x1080@30fps capability |
| **USB Ports** | 4x USB 3.0 | ✅ Utilized | Stereo camera, external devices |
| **Network** | Gigabit Ethernet + WiFi | ✅ Implemented | Dual connectivity options |

**Performance Capabilities:**
- Concurrent processing of 11 microservices
- Real-time computer vision at 30fps
- WebSocket streaming to multiple clients
- Complex mowing pattern calculations
- Sensor fusion processing at 100Hz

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
| **IMU** | BNO085 9-DOF | UART (/dev/ttyAMA4) | ❌ Not fitted to the deployed Pi; driver returns no reading off simulation | Full orientation (when fitted) |
| **Accelerometer** | Built-in 3-axis | Hardware | ❌ Not fitted | ±16g range |
| **Gyroscope** | Built-in 3-axis | Hardware | ❌ Not fitted | ±2000°/s |
| **Magnetometer** | Built-in 3-axis | Hardware | ❌ Not fitted | Compass heading |

**IMU Capabilities** (designed; none active on the deployed Pi, `tractor-platform.md` open
decisions 9 and 16):
- ⚠️ Tilt and slope detection (the tilt cutoff cannot trip without a reading)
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
| **ToF Left** | VL53L0X | I2C (0x29) | 30-2000mm | ✅ Implemented | Left side obstacles |
| **ToF Right** | VL53L0X | I2C (0x30) | 30-2000mm | ✅ Implemented | Right side obstacles |
| **Mono Vision** | Raspberry Pi Camera 2 | CSI | Visual range | ✅ Implemented | RGB scene capture |
| **Stereo Vision** | ELP-USB960P2CAM-V90 | USB | Visual range with depth cues | ✅ Implemented | Stereo depth and recording |

**Sensor Fusion Matrix:**
- ✅ Multi-sensor obstacle detection
- ✅ Cross-validation between sensors
- ✅ Confidence scoring
- ✅ Real-time processing
- ✅ Environmental adaptation

### Environmental Monitoring

| Parameter | Sensor | Interface | Range | Status | Purpose |
|-----------|--------|-----------|-------|--------|---------|
| **Temperature** | BME280 | I2C (0x76) | -40°C to +85°C | ✅ Implemented | Operating limits |
| **Humidity** | BME280 | I2C (0x76) | 0-100% RH | ✅ Implemented | Moisture detection |
| **Pressure** | BME280 | I2C (0x76) | 300-1100 hPa | ✅ Implemented | Weather prediction |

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
- ✅ Edge detection for boundaries
- ✅ Color-based grass detection
- ✅ Hailo-8L inference (installed on the Pi 5)

### AI Acceleration

| Component | Model | Interface | Status | Performance Gain |
|-----------|-------|-----------|--------|------------------|
| **Hailo-8L** | M.2 AI accelerator | PCIe/M.2 | ✅ Installed on the deployed Pi 5 | Measured on HailoRT 4.24.0: YOLO26s 41.7 FPS, YOLO26m 20.6 FPS; HEFs compiled for `hailo8l` |
| **Google Coral TPU** | USB Accelerator | USB 3.0 | ⚠️ Optional, isolated venv-coral only | Alternate edge acceleration |

**AI Enhancement Matrix:**
- ✅ Object detection on the Hailo-8L (benchmarked, not validated on the mower)
- ❌ TPU-accelerated object detection (no Coral fitted)
- ❌ Real-time semantic segmentation
- ❌ Custom lawn-specific AI models (trained on the Thor; none deployed)
- ✅ CPU-based OpenCV processing (fallback)

---

## Power Management System

### Battery Configuration

| Component | Specification | Status | Capabilities |
|-----------|---------------|--------|--------------|
| **Primary Battery** | The mower's own 12V nominal starting battery | Mower component | Charging and cranking transients; chemistry and capacity not recorded |

**Battery Monitoring Features:**
- ✅ Real-time voltage/current monitoring (INA3221 channel 3)
- ⚠️ Low-voltage thresholds in `config/limits.yaml` (10.0 V / 9.5 V); they were written alongside the removed LiFePO4 pack and are not yet reviewed for a starting battery with cranking dips (register C-29)

### Power Monitoring

| Channel | Monitor Point | Sensor | Status | Purpose |
|---------|---------------|--------|--------|---------|
| **Channel 1** | Unused | INA3221 | ⚠️ Available | Not connected |
| **Channel 2** | Unused | INA3221 | ⚠️ Available | Not connected |
| **Channel 3** | Battery | INA3221 | ✅ Active | Consumption monitoring (50 A / 75 mV shunt, 0.0015 Ω) |

---

## Mower Actuation (Toro 77603 conversion)

The mower is a converted Toro TimeCutter MAX Havoc MyRIDE 60 in zero-turn (gas engine, twin-lever
hydrostatic drive). There is no steering, gas pedal, clutch, or gear selector — each drive lever's
position sets that side's speed/direction directly. Enabled via `config/tractor.yaml`
`enabled: true`; see `docs/tractor-platform.md`. Acceptance criteria are in
`docs/tractor-acceptance-criteria.md`; none is met.

| Component | Specification | Status | Notes |
|-----------|---------------|--------|-------|
| **left_lever** | Positional, Pi PCA9685 I2C PWM (ch 0), through the servo multiplexer | ⚠️ Code exists; actuation logic in rework; not validated on the mower | −1 (full reverse)..0 (neutral)..+1 (full forward) |
| **throttle** | Positional, **Alta** PCA9685 I2C PWM (ch 1) | ⚠️ Code exists; actuation logic in rework; not validated on the mower | 0 (idle)..1 (full RPM); `config/tractor.yaml` still puts it on the Pi |
| **right_lever** | Positional, Pi PCA9685 I2C PWM (ch 2), through the servo multiplexer | ⚠️ Code exists; actuation logic in rework; not validated on the mower | −1 (full reverse)..0 (neutral)..+1 (full forward) |
| **Starter** | Momentary GPIO relay, press-and-hold with a maximum crank time | ⚠️ Code and config exist; not validated on the mower | Stops on release or link loss; needs a person at the mower (OEM PARK interlock); relay GPIO pin is an open decision |
| **Blade (PTO)** | Software on/off requirement | ❌ No engaging contact designed (conflict C1) | The carrier wires two permission contacts in series; the relay GPIO is an open decision |
| **Tilt cutoff** | BNO085 IMU | ❌ Inactive: no IMU fitted to the deployed Pi; not wired to the mower's actuator service | Constitution Principle VI open gap |

**Known gaps** (verified, not speculative): the actuation transport is PCA9685 I2C PWM; the earlier
serial RC-PWM transport is gone. `tractor_service.py`'s actuator logic is still being reworked from
the superseded 7-actuator set to the 5-actuator
(`left_lever`/`throttle`/`right_lever`/`starter`/`blade_pto`) set described here. The software-only
peer heartbeat (Pi 5 and Libre Alta) is observe-only in the backend and absent on the Alta. Do not
treat lever actuation as field-ready: every item in `docs/tractor-acceptance-criteria.md` is
unchecked and nothing has been tested on the mower.

---

## Communication Systems

### Primary Communication

| Interface | Protocol | Status | Usage |
|-----------|----------|--------|-------|
| **WiFi** | 802.11n/ac | ✅ Implemented | Primary connectivity |
| **Ethernet** | Gigabit | ✅ Available | Backup/setup |
| **Bluetooth** | 5.0 | ⚠️ Available | Maintenance only |
| **Wi-Fi HaLow** | 802.11ah | ⚠️ Per controller; link API on a separate branch | The Pi 5 and the Alta each have their own link to an access point (both on the Pi Zero access point today; a second access point on a different channel is planned) |

### Internal Communication

| Interface | Protocol | Devices | Status |
|-----------|----------|---------|--------|
| **I2C Bus** | 400kHz | Sensors, Display, PCA9685 | ⚠️ Configured on bus 1, which is switched off on the deployed Pi (`tractor-platform.md`, open decision 17) |
| **UART** | Various baud | GPS (IMU planned) | ✅ GPS implemented |
| **USB** | USB 3.0 | Stereo camera | ✅ Implemented |
| **GPIO** | Digital I/O | Relays, switches | ✅ Implemented |

---

## Display and User Interface

### On-Board Display

| Component | Specification | Status | Capabilities |
|-----------|---------------|--------|--------------|
| **OLED Display** | SSD1306 128x64 | ⚠️ Driver exists; fitting on the mower not recorded | Status information |
| **Interface** | I2C (0x3c) | ⚠️ Listed in spec; not on a reachable bus on the deployed Pi | Real-time updates |
| **Backlight** | None (OLED) | ✅ Self-lit | Day/night readable |

**Display Information:**
- ✅ System status
- ✅ Battery level
- ✅ GPS status
- ✅ Current operation mode
- ✅ Error messages
- ✅ Network connectivity

### Remote Interface

| Interface | Type | Status | Capabilities |
|-----------|------|--------|--------------|
| **Web UI** | Responsive web app | ✅ Implemented | Full system control |
| **Mobile App** | Progressive web app | ✅ Available | Touch-optimized |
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
| **Physical weather station** | I2C/1-Wire | ❌ Not in baseline | Weather comes from the weather API service; the BME280 is the only environmental sensor in the spec |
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
| **Navigation** | RTK GPS (IMU not fitted) | ⚠️ GPS only on the deployed Pi | RTK when corrections are received |
| **Sensors** | ToF + Camera + Environmental | ✅ Complete | Comprehensive |
| **Power** | Mower 12V starting battery | Mower component | Chemistry and capacity not recorded |
| **Communication** | WiFi + I2C + UART | ✅ Complete | Fully connected |
| **Safety** | Software chain only (D3) | ⚠️ Not validated on the mower | See `tractor-acceptance-criteria.md` |

### Enhanced Configuration (With Optional Components)

| System | Additional Components | Status | Capability Gain |
|--------|----------------------|--------|-----------------|
| **AI Processing** | Google Coral TPU (isolated venv) | ⚠️ Optional | Alternate accelerator; the Hailo-8L is already installed |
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
| 15 | 22 | Output | Left ToF Shutdown | ✅ Used |
| 16 | 23 | Output | Right ToF Shutdown | ✅ Used |
| 31 | 6 | Input | Left ToF Interrupt | ✅ Used |
| 32 | 12 | Input / TX | Right ToF Interrupt **and** BNO085 TX (UART4) | ⚠️ Two claimed roles; nothing may be wired (open decision 16) |
| 33 | 13 | RX | BNO085 RX (UART4) | ⚠️ Planned; IMU not fitted |
| 5 | 3 | - | HaLow card WAKE (also SCL1: I2C1 switched off) | ✅ Used |
| 7 | 4 | - | HaLow card | ✅ Used |
| 29 | 5 | - | HaLow card RESET | ✅ Used (never a relay pin) |
| 21 | 9 | - | HaLow card SPI0 MISO | ✅ Used |
| 19 | 10 | - | HaLow card SPI0 MOSI | ✅ Used |
| 23 | 11 | - | HaLow card SPI0 SCLK | ✅ Used |
| 22 | 25 | - | HaLow card | ✅ Used |
| 18 | 24 | - | **Available** | ⚠️ Free |
| 26 | 7 | - | **Available** | ⚠️ Free |

Relay GPIO pins (starter, blade PTO) are unassigned; they are an open decision
(`tractor-platform.md`, open decision 5) and must pass `scripts/check_hardware_pin_conflicts.py`.

### I2C Device Addresses

| Address | Device | Status | Notes |
|---------|--------|--------|-------|
| 0x29 | Left ToF Sensor | ✅ Used | Default address |
| 0x30 | Right ToF Sensor | ✅ Used | Reprogrammed address |
| 0x3c | OLED Display | ⚠️ In spec; fitting not recorded | Standard SSD1306 |
| 0x40 | Power Monitor | ✅ Used | INA3221 |
| 0x41 | Pi PCA9685 | ✅ Used | Set in `config/tractor.yaml`; the Alta's board is not yet registered |
| 0x76 | Environmental Sensor | ✅ Used | BME280 |
| 0x48 | **Available** | ⚠️ Free | ADC expansion |
| 0x50-0x57 | **Available** | ⚠️ Free | EEPROM range |

### Expansion Capabilities

**Available Interfaces:**
- Free GPIO pins: see the table above (the HaLow card owns GPIO 3, 4, 5, 9, 10, 11 and 25)
- 3x I2C addresses available  
- 2x USB 3.0 ports available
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
   - Install IMU with proper orientation
   - Mount camera with clear field of view
   - Install environmental sensor

3. **Power System:**
   - Install battery in weatherproof enclosure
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
- Sensor processing: 100Hz update rate
- Vision processing: 30fps real-time
- Navigation accuracy: Sub-centimeter positioning
- Power efficiency: 45-60W typical consumption
- Communication latency: <50ms local network
- Safety response time: E-stop latency is tiered by actuator class (constitution Principle VI); not measured on the mower

---

## Software Integration Features (V2 API)

### Backend Services

| Service | Purpose | Status | Key Features |
|---------|---------|--------|--------------|
| **TelemetryHub** | Real-time data aggregation | ✅ Implemented | WebSocket streaming, persistence, export |
| **SensorManager** | Hardware sensor coordination | ✅ Implemented | Multi-sensor fusion, calibration |
| **TractorService** | Mower actuation (levers, throttle, starter, blade) | ⚠️ In rework; not validated on the mower | Safety interlocks, authorization, E-stop |
| **MapsService** | Map provider management | ✅ Implemented | GeoJSON validation, fallback support |
| **SettingsService** | Configuration management | ✅ Implemented | Profile versioning, validation |

### Frontend Components

| Component | Purpose | Status | Capabilities |
|-----------|---------|--------|--------------|
| **SystemStore** | Telemetry state management | ✅ Implemented | Real-time updates, error handling |
| **ControlStore** | Control command management | ✅ Implemented | Lockout handling, command queuing |
| **MapStore** | Map configuration state | ✅ Implemented | Boundary editing, marker management |
| **DashboardView** | System overview UI | ✅ Implemented | Telemetry display, status cards |
| **MapView** | Interactive map UI | ✅ Implemented | Boundary editor, zone management |
| **SettingsView** | Configuration UI | ✅ Implemented | Profile management, validation |
| **DocsHubView** | Documentation browser | ✅ Implemented | Offline bundle support |

### API Endpoints (V2)

| Endpoint Category | Count | Status | Features |
|------------------|-------|--------|----------|
| **Telemetry** | 3 | ✅ Complete | Stream, export, subscribe |
| **Maps** | 4 | ✅ Complete | Configuration CRUD, fallback |
| **Settings** | 2 | ✅ Complete | Profile GET/PUT, validation |
| **Documentation** | 2 | ✅ Complete | Bundle generation, artifacts |
| **Planning** | 3 | ✅ Complete | Job management, scheduling |
| **AI** | 2 | ✅ Complete | Dataset management, export |

### WebSocket Topics

| Topic | Purpose | Update Rate | Status |
|-------|---------|-------------|--------|
| **telemetry** | Sensor data streaming | 5Hz default and constitutional minimum (7.0.0); a client may request 1-10Hz | ✅ Active |
| **control** | Command echoes, lockouts | On event | ✅ Active |
| **maps** | Map updates | On change | ✅ Active |
| **ai** | Processing results | On completion | ✅ Active |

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
| **Latency Targets** | ≤250ms | ✅ Enforced | Performance tests |
| **Audit Logging** | All state changes logged | ✅ Implemented | Audit trail verification |
| **Remediation Links** | All errors include docs links | ✅ Implemented | Error response inspection |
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
