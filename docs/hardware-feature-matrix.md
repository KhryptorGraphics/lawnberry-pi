# LawnBerryPi Hardware Feature Matrix

**Version:** 1.0  
**Purpose:** Comprehensive hardware configuration guide and capability matrix  
**Last Updated:** November 2026 (alignment pass)

## Overview

This document provides a matrix of hardware components, their capabilities, configuration options, and compatibility information for the mower: a Toro TimeCutter MAX Havoc MyRIDE 60 in zero-turn, model 77603, with a Raspberry Pi 5 primary controller and a Libre Alta backup controller. The earlier push-mower hardware (RoboHAT RP2040, Cytron MDDRC10, IBT-4 blade driver, ultrasonic sensors) is removed from the design and is not listed as current hardware. A status mark in this document means the component or code exists in the project; **nothing here has been validated on the mower**. Items not yet decided are listed once in `tractor-platform.md` ("Open decisions").

---

## Core Processing Platform

### Raspberry Pi 5 Configuration

| Component | Specification | Status | Notes |
|-----------|---------------|--------|-------|
| **CPU** | ARM Cortex-A76 Quad-core 2.4GHz | ✅ Implemented | Sufficient for all processing needs |
| **RAM** | 8GB LPDDR4X | ✅ Implemented | Supports advanced computer vision |
| **Storage** | MicroSD 64GB+ Class 10 | ✅ Implemented | High-speed card recommended |
| **GPIO** | 40-pin header | ✅ Fully Utilized | Pin mapping 100% compliant |
| **Camera Interface** | CSI connector | ✅ Implemented | 1920x1080@30fps capability |
| **USB Ports** | 4x USB 3.0 | ✅ Utilized | GPS, TPU, external devices |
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
| **Backup GPS** | Pi Hat GPS (optional) | GPIO UART | ⚠️ Optional | 3-5m | Fallback capability |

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
| **IMU** | BNO085 9-DOF | UART (/dev/ttyAMA4) | ✅ Implemented | Full orientation |
| **Accelerometer** | Built-in 3-axis | Hardware | ✅ Active | ±16g range |
| **Gyroscope** | Built-in 3-axis | Hardware | ✅ Active | ±2000°/s |
| **Magnetometer** | Built-in 3-axis | Hardware | ✅ Active | Compass heading |

**IMU Capabilities:**
- ✅ Tilt and slope detection
- ✅ Collision impact detection
- ✅ Heading determination
- ✅ Motion detection
- ✅ Stability monitoring
- ✅ Drop detection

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
| **Light Level** | Optional sensor | I2C/ADC | Variable | ⚠️ Optional | Dawn/dusk detection |

---

## Vision and AI Systems

### Camera Configuration

| Component | Specification | Status | Capabilities |
|-----------|---------------|--------|--------------|
| **Mono Camera** | Raspberry Pi Camera 2 8MP | ✅ Implemented | RGB capture and operator video |
| **Stereo Camera** | ELP-USB960P2CAM-V90 | ✅ Implemented | Left/right synchronized capture |
| **Lens** | Fixed focus | ✅ Standard | Baseline field of view |
| **Night Vision / Pan-Tilt** | Not in baseline | ❌ Not in Baseline | Future work only if spec changes |

**Vision Processing Capabilities:**
- ✅ Real-time object detection
- ✅ Obstacle identification
- ✅ Edge detection for boundaries
- ✅ Color-based grass detection
- ⚠️ Advanced AI with TPU (optional)

### AI Acceleration (Optional)

| Component | Model | Interface | Status | Performance Gain |
|-----------|-------|-----------|--------|------------------|
| **Hailo-8L** | M.2 AI accelerator | PCIe/M.2 | ⚠️ Optional Baseline | Edge inference target |
| **Google Coral TPU** | USB Accelerator | USB 3.0 | ⚠️ Optional Baseline | Alternate edge acceleration |
| **Neural Compute Stick** | Intel Movidius | USB 3.0 | ❌ Not in Baseline | Not supported |
| **Jetson Nano** | NVIDIA | GPIO/USB | ❌ Not in Baseline | Not supported |

**AI Enhancement Matrix:**
- ❌ TPU-accelerated object detection
- ❌ Advanced computer vision models  
- ❌ Real-time semantic segmentation
- ❌ Custom lawn-specific AI models
- ✅ CPU-based OpenCV processing (current)

---

## Power Management System

### Battery Configuration

| Component | Specification | Status | Capabilities |
|-----------|---------------|--------|--------------|
| **Primary Battery** | The mower's own 12V nominal starting battery | Mower component | Charging and cranking transients; chemistry and capacity not recorded |
| **Backup Battery** | Optional 12V SLA | ⚠️ Optional | Emergency power |

**Battery Monitoring Features:**
- ✅ Real-time voltage/current monitoring (INA3221 channel 3)
- ✅ Low-voltage thresholds in `config/limits.yaml`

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
`enabled: true`; see `docs/tractor-platform.md`. Acceptance criteria for this platform are not yet
written (`tractor-platform.md`, "Open decisions").

| Component | Specification | Status | Notes |
|-----------|---------------|--------|-------|
| **left_lever** | Positional, Pi PCA9685 I2C PWM (ch 0), through the servo multiplexer | ⚠️ Code exists; actuation logic in rework; not validated on the mower | −1 (full reverse)..0 (neutral)..+1 (full forward) |
| **throttle** | Positional, **Alta** PCA9685 I2C PWM (ch 1) | ⚠️ Code exists; actuation logic in rework; not validated on the mower | 0 (idle)..1 (full RPM); `config/tractor.yaml` still puts it on the Pi |
| **right_lever** | Positional, Pi PCA9685 I2C PWM (ch 2), through the servo multiplexer | ⚠️ Code exists; actuation logic in rework; not validated on the mower | −1 (full reverse)..0 (neutral)..+1 (full forward) |
| **Starter** | Momentary GPIO relay, press-and-hold with a maximum crank time | ⚠️ Code and config exist; not validated on the mower | Stops on release or link loss; needs a person at the mower (OEM PARK interlock); relay GPIO pin is an open decision |
| **Blade (PTO)** | Software on/off requirement | ❌ No engaging contact designed (conflict C1) | The carrier wires two permission contacts in series; the relay GPIO is an open decision |
| **Tilt cutoff** | BNO085 IMU | ⚠️ Not wired to the mower's actuator service | Constitution Principle VI open gap |

**Known gaps** (verified, not speculative): the actuation transport is PCA9685 I2C PWM; the old
RoboHAT RC-PWM transport is gone. `tractor_service.py`'s actuator logic is still being reworked from
the superseded 7-actuator set to the 5-actuator
(`left_lever`/`throttle`/`right_lever`/`starter`/`blade_pto`) set described here. The software-only
peer heartbeat (Pi 5 and Libre Alta) is a design, not implemented. Do not treat lever actuation as
field-ready: acceptance criteria are not yet written and nothing has been tested on the mower.

---

## Communication Systems

### Primary Communication

| Interface | Protocol | Status | Usage |
|-----------|----------|--------|-------|
| **WiFi** | 802.11n/ac | ✅ Implemented | Primary connectivity |
| **Ethernet** | Gigabit | ✅ Available | Backup/setup |
| **Bluetooth** | 5.0 | ⚠️ Available | Optional RC/maintenance |
| **Wi-Fi HaLow** | 802.11ah | ⚠️ Per controller; link API on a separate branch | The Pi 5 and the Alta each have their own link to an access point (both on the Pi Zero access point today; a second access point on a different channel is planned) |

### Internal Communication

| Interface | Protocol | Devices | Status |
|-----------|----------|---------|--------|
| **I2C Bus** | 400kHz | Sensors, Display | ✅ Implemented |
| **UART** | Various baud | GPS, IMU | ✅ Implemented |
| **USB** | USB 3.0 | GPS, TPU | ✅ Implemented |
| **GPIO** | Digital I/O | Relays, switches | ✅ Implemented |

---

## Display and User Interface

### On-Board Display

| Component | Specification | Status | Capabilities |
|-----------|---------------|--------|--------------|
| **OLED Display** | SSD1306 128x64 | ⚠️ Driver exists; fitting on the mower not recorded | Status information |
| **Interface** | I2C (0x3c) | ✅ Active | Real-time updates |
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

## Optional and Future Hardware

### Remote Control (Optional)

| Component | Interface | Status | Capabilities |
|-----------|-----------|--------|--------------|
| **RC Receiver** | PPM/PWM | ❌ Not in Baseline | Not implemented |
| **Emergency Remote** | 2.4GHz | ⚠️ Optional | Safety backup |
| **Range** | 100-500m | ⚠️ Dependent | Line of sight |

### Advanced Sensors (Optional)

| Sensor Type | Purpose | Interface | Status |
|-------------|---------|-----------|--------|
| **LiDAR** | 360° obstacle detection | USB/Serial | ❌ Not in Baseline |
| **Radar** | Weather-resistant detection | GPIO/SPI | ⚠️ Compatible |
| **Ground sensors** | Soil moisture, pH | I2C/ADC | ⚠️ Expandable |
| **Weather station** | Local micro-climate | I2C/1-Wire | ⚠️ Compatible |

---

## Hardware Configuration Matrix

### Standard Configuration (Current Implementation)

| System | Components | Status | Capability Level |
|--------|------------|--------|------------------|
| **Processing** | Pi 5 8GB | ✅ Complete | Professional |
| **Navigation** | RTK GPS + IMU | ✅ Complete | Sub-centimeter |
| **Sensors** | ToF + Camera + Environmental | ✅ Complete | Comprehensive |
| **Power** | Mower 12V starting battery | Mower component | Chemistry and capacity not recorded |
| **Communication** | WiFi + I2C + UART | ✅ Complete | Fully connected |
| **Safety** | Multi-sensor fusion | ✅ Complete | Professional grade |

### Enhanced Configuration (With Optional Components)

| System | Additional Components | Status | Capability Gain |
|--------|----------------------|--------|-----------------|
| **AI Processing** | Google Coral TPU | ❌ Available | 10x vision performance |
| **Remote Control** | RC receiver system | ❌ Not in Baseline | Not implemented |
| **Advanced Sensors** | Additional ToF only | ⚠️ Compatible | Per spec |
| **Power Expansion** | Backup battery | ⚠️ Compatible | Extended operation |
| **Weather Station** | Local sensors | ⚠️ Compatible | Micro-climate data |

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
| 32 | 12 | Input | Right ToF Interrupt | ✅ Used |
| 19 | 10 | - | **Available** | ⚠️ Free |
| 23 | 11 | - | **Available** | ⚠️ Free |
| 26 | 7 | - | **Available** | ⚠️ Free |
| 29 | 5 | - | **Available** (also a placeholder in `config/tractor.yaml`; relay pins are an open decision) | ⚠️ Free |
| 18 | 24 | - | **Available** (the removed IBT-4 blade driver used it) | ⚠️ Free |
| 22 | 25 | - | **Available** (the removed IBT-4 blade driver used it) | ⚠️ Free |

### I2C Device Addresses

| Address | Device | Status | Notes |
|---------|--------|--------|-------|
| 0x29 | Left ToF Sensor | ✅ Used | Default address |
| 0x30 | Right ToF Sensor | ✅ Used | Reprogrammed address |
| 0x3c | OLED Display | ✅ Used | Standard SSD1306 |
| 0x40 | Power Monitor | ✅ Used | INA3221 |
| 0x41 | Pi PCA9685 | ✅ Used | Set in `config/tractor.yaml`; the Alta's board is not yet registered |
| 0x76 | Environmental Sensor | ✅ Used | BME280 |
| 0x48 | **Available** | ⚠️ Free | ADC expansion |
| 0x50-0x57 | **Available** | ⚠️ Free | EEPROM range |

### Expansion Capabilities

**Available Interfaces:**
- 5x GPIO pins available for expansion
- 3x I2C addresses available  
- 2x USB 3.0 ports available
- SPI interface available
- Additional UART via GPIO

**Potential Expansions:**
- Additional ToF sensors (front/rear)
- Soil moisture sensors
- Weather station integration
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
| **AI Processing** | CPU OpenCV | TPU acceleration | Edge AI integration |
| **Connectivity** | WiFi primary | — | — |
| **Weather Resistance** | IP54 rating | IP67 upgrade | Extreme weather |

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
| **RoboHATService / MotorService** | Push-mower drive bridge | Legacy: scheduled for deletion | Not a feature of this mower |
| **MapsService** | Map provider management | ✅ Implemented | GeoJSON validation, fallback support |
| **SettingsService** | Configuration management | ✅ Implemented | Profile versioning, validation |

### Frontend Components

| Component | Purpose | Status | Capabilities |
|-----------|---------|--------|--------------|
| **SystemStore** | Telemetry state management | ✅ Implemented | Real-time updates, error handling |
| **ControlStore** | Control command management | ✅ Implemented | Lockout handling, command queuing |
| **MapStore** | Map configuration state | ✅ Implemented | Boundary editing, marker management |
| **DashboardView** | System overview UI | ✅ Implemented | Telemetry display, status cards |
| **ControlView** | Push-mower control page | Legacy: scheduled for deletion; `/control` is to redirect to `/tractor` | Not a feature of this mower |
| **MapView** | Interactive map UI | ✅ Implemented | Boundary editor, zone management |
| **SettingsView** | Configuration UI | ✅ Implemented | Profile management, validation |
| **DocsHubView** | Documentation browser | ✅ Implemented | Offline bundle support |

### API Endpoints (V2)

| Endpoint Category | Count | Status | Features |
|------------------|-------|--------|----------|
| **Telemetry** | 3 | ✅ Complete | Stream, export, subscribe |
| **Control** | 4 | Legacy push-mower surface: scheduled for deletion | Drive, blade, stop, status |
| **Maps** | 4 | ✅ Complete | Configuration CRUD, fallback |
| **Settings** | 2 | ✅ Complete | Profile GET/PUT, validation |
| **Documentation** | 2 | ✅ Complete | Bundle generation, artifacts |
| **Planning** | 3 | ✅ Complete | Job management, scheduling |
| **AI** | 2 | ✅ Complete | Dataset management, export |

### WebSocket Topics

| Topic | Purpose | Update Rate | Status |
|-------|---------|-------------|--------|
| **telemetry** | Sensor data streaming | 1-10Hz | ✅ Active |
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

---

**Document Version:** 2.1  
**Last Updated:** November 2026 (alignment pass)

This hardware feature matrix provides comprehensive information for planning, deploying, and maintaining LawnBerryPi systems across different hardware configurations and use cases. For V2 API details and operational procedures, see [OPERATIONS.md](OPERATIONS.md).
