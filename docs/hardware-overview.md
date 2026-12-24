# LawnBerryPi Hardware Overview

This guide provides an overview of the LawnBerryPi hardware components and their functions. The mower is a Toro TimeCutter MAX Havoc MyRIDE 60 in zero-turn, model 77603, controlled by a Raspberry Pi 5 (primary) and a Libre Alta (backup). The earlier push-mower hardware is removed from the design and is listed only under "Removed from the design (D4/D7)" near the end. **Nothing here has been validated on the mower**; items not yet decided are listed once in `tractor-platform.md` ("Open decisions"), and the bench checks are in `tractor-acceptance-criteria.md`.

## System Architecture Diagram

```
                    LawnBerryPi Hardware Architecture (Toro 77603 conversion)

    ┌──────────────────────────────────────────────────────────────┐
    │  POWER: mower 12V starting battery (INA3221 ch3 monitors it)  │
    │   ├─ battery-to-USB-C converter ─► Raspberry Pi 5            │
    │   ├─ battery-to-USB-C converter ─► Libre Alta                │
    │   └─ 2 steering converters ─► 2 steering servos (own supply) │
    └──────────────────────────────────────────────────────────────┘

    ┌────────────────────────┐   peer heartbeat    ┌───────────────────────┐
    │ Raspberry Pi 5 (primary)│◄──(software only)─►│ Libre Alta (backup)    │
    │  own HaLow link         │                    │  own HaLow link        │
    │  PCA9685: ch0, ch1, ch2 │                    │  multiplexer select    │
    │  relays GPIO 26 and 20  │                    │  (no output built yet) │
    └───────────┬─────────────┘                    └───────────┬────────────┘
                │ lever PWM                                    │ neutral-only PWM + select
                └──────────► Pololu #2806 servo multiplexer ◄───┘
                                      │
                                      ▼  two lever servos push/pull the OEM drive levers

    I2C (3.3V):  VL53L0X ToF 0x29 / 0x30, BME280 0x76, INA3221 0x40, SSD1306 0x3C,
                 Pi PCA9685 0x41, all on the Pi's software bus 3 (GPIO22 SDA, GPIO23 SCL;
                 nothing connected yet; deployment-guide.md "Software I2C bus"). The Sense HAT
                 (LSM9DS1 IMU 0x6A, 0x1C, 0x5C, 0x5F, 0x46) is on the Libre Alta's bus 1
    Serial/UART: LC29H-DA GPS /dev/ttyAMA0; BNO085 IMU (alternative, not fitted) /dev/ttyAMA4
    Camera:      Pi Camera (CSI), ELP stereo camera (USB)
    Relays:      blade PTO permission (GPIO 26; see tractor-platform.md, C1), engine kill (GPIO 20)
```

## Core Components

### Raspberry Pi 5 (8GB RAM, as deployed)
**Function**: Main computing platform running all software systems
**Specifications**:
- Broadcom BCM2712 quad-core Arm Cortex A76 processor @ 2.4GHz
- 8GB LPDDR4X RAM on the deployed unit (Ubuntu 24.04.5, Python 3.12.3)
- WiFi 802.11ac and Gigabit Ethernet
- Multiple I2C, SPI, UART, and GPIO interfaces
- 2 × 4-lane MIPI camera/display transceivers

**Key Responsibilities**:
- Web interface hosting and API services
- GPS processing and navigation algorithms
- Computer vision and obstacle detection
- Weather monitoring and schedule management  
- Safety system coordination and emergency response

### Libre Alta (backup controller)
**Function**: A second, running controller that watches the Pi 5
**Specifications and role (owner-selected design, not implemented or validated)**:
- Monitors the Pi 5 by a bidirectional software heartbeat; the Pi monitors the Alta the same way
- Designed to drive the multiplexer select line (the throttle stays on the Pi, owner ruling R6); its I2C bus and address are not decided
- Has its own HaLow link to an access point
- Never takes over mowing; on a Pi fault it revokes authorization and commands its own outputs to stop

**Safety limits**: the software stop path is the only stop path (no external hardware watchdog, no added physical E-stop). See `tractor-platform.md` and the constitution (Principle VI, 6.0.0).

## Navigation and Positioning

### Quectel LC29H-DA GNSS receiver
**Function**: High-precision positioning for accurate navigation
**Specifications**:
- Quectel LC29H-DA (see the LC29H(DA) section below for the interface and device)
- Multi-constellation GNSS with RTK corrections forwarded by the Pi (`rtk-corrections.service`)
- External antenna for optimal satellite reception

**Accuracy Levels**:
- **Standard GPS**: 3-5 meter accuracy
- **With RTK corrections**: centimeter-level accuracy

### Raspberry Pi Sense HAT: LSM9DS1 IMU (on the Libre Alta since 2026-12-07)
**Function**: roll and pitch for the tilt cutoff, and a yaw relative to start-up (not a heading)
**Status**: the Alta streams it to the Pi (`imu.transport: remote-udp`, `imu-on-the-alta.md`); not yet on the mower, its mounting is unmeasured, and the tilt cutoff has not run on the machine (`tractor-platform.md`, open decision 9). Details: `imu-bno085.md`, "Sense HAT (LSM9DS1)".

### BNO085 9-Axis IMU (alternative; not fitted)
**Function**: Orientation sensing and compass heading
**Status**: not fitted; the alternative to the Sense HAT, on UART4. The specifications below are the part's, not a measurement.
**Specifications**:
- 3-axis accelerometer, gyroscope, and magnetometer
- Built-in sensor fusion algorithms
- UART interface for high-speed data (3,000,000 baud typical)
- Calibration storage in internal flash

**Capabilities**:
- Absolute orientation (pitch, roll, yaw)
- Linear acceleration measurement
- Rotation vector and quaternion output
- Compass heading with magnetic declination correction

Note: On Raspberry Pi 5 the IMU is typically wired to UART4 on GPIO12 (TXD4) and GPIO13 (RXD4), exposed as `/dev/ttyAMA4`.

## Environmental Sensing

### BME280 Environmental Sensor
**Function**: Weather monitoring for intelligent scheduling
**Specifications**:
- Temperature measurement: ±1.0°C accuracy
- Humidity measurement: ±3% relative humidity
- Barometric pressure: ±1 hPa accuracy
- I2C interface with 0x76 address

**Status**: not fitted (nothing answers on bus 3).

**Applications**:
- Temperature and humidity for the planning advice (there is no rain or wind source)
- High temperature: from 80 C for 10 s a run is refused or ended (`high_temperature_celsius`)

### VL53L0X Time-of-Flight Distance Sensors (2x)
**Function**: Obstacle detection and avoidance
**Specifications**:
- Laser-based distance measurement
- Range: 30mm to 2000mm
- Accuracy: ±3% at distances up to 1200mm
- Independent I2C addresses (0x29, 0x30)
- Shutdown (XSHUT) pins GPIO 17 and 27; no interrupt pins (R24)

**Status**: not fitted (`tof-commissioning.md`). They are the obstacle stop's sensors; without
them autonomous motion is held.

**Mounting Configuration**:
- **Left sensor**: Front-left of mower for left-side obstacles
- **Right sensor**: Front-right of mower for right-side obstacles
- **Detection pattern**: 25° cone angle per sensor
- **Timing budget**: 200 ms configured (`tof_config.timing_budget_us`)

## Power and Monitoring Systems

### Mower 12 V starting battery
**Function**: Power source for the controllers, servos and relays
**Specifications**:
- The mower's own 12V nominal starting battery, with real charging and cranking transients
- Each added branch needs its own fusing, grounding and load protection
- Chemistry and capacity are not recorded here

### INA3221 Triple-Channel Power Monitor
**Function**: Battery voltage and current monitoring (not fitted: `power_monitor: false`)
**Specifications**:
- Three independent current/voltage channels
- Current range set by the shunt (50 A / 75 mV on channel 3)
- 26V maximum voltage measurement
- I2C interface with 0x40 address

**Monitoring Channels**:
- **Channel 1**: Not used
- **Channel 2**: Not used
- **Channel 3**: Main battery voltage and total current (50 A / 75 mV shunt, 0.0015 Ω, `shunt_ohms_ch3`)

## Actuation

**Function**: A converted Toro TimeCutter MAX Havoc MyRIDE 60 in zero-turn mower (ZTR), model 77603 — gas
engine, twin-lever hydrostatic drive — operated through four actuators and an engine-kill relay. There is no
steering wheel, gas pedal, clutch, or gear selector; each drive lever's own position sets that
side's speed and direction. See `docs/tractor-platform.md` for the full actuator table, the API
surface and the open items. The acceptance criteria are written
(`tractor-acceptance-criteria.md`); none is met. Selected via `config/tractor.yaml`'s
`enabled: true` flag (it ships `false`).

**Components**:
- **3 positional actuators** (`left_lever`, `throttle`, `right_lever`) — PCA9685
  I2C PWM channels, bench-calibrated per channel. The two lever servos (owner-reported "150 kg-class",
  make and ratings still to be inspected) physically push/pull the mower's existing lap-bar drive
  levers; the engine and hydrostatic transaxles are otherwise stock. The throttle servo (MG995) is on
  the Pi's PCA9685 too (owner ruling R6).
- **2 relay functions** (blade PTO, engine kill); there is no starter relay (R4). The blade is to be
  engaged and disengaged by software, but the wiring on record
  (two permission contacts in series) cannot engage the PTO; that is conflict C1 in `tractor-platform.md`.
- **Standard lawn-tractor safety interlocks** (ANSI/OPEI-style): a person starts
  the engine with the key (R4); blade/PTO engages only with the engine running and not in
  reverse; reverse is defined as **both** levers negative (one lever negative
  is a pivot turn, not reverse) and auto-disengages the blade (Reverse
  Operation System); emergency stop disengages the blade, returns both levers
  to neutral, and idles the throttle while the engine keeps running (the engine is shut off only on
  a controller fault; the E-stop also drops the engine-kill relay, which would stop the engine once
  it is wired: open decision 22).

**Power**: the mower's 12V starting battery feeds one battery-to-USB-C converter for each controller
and one converter for each steering servo; the relay modules need a regulated 5V supply whose source is
undecided. Converter makes and models are not on record. The earlier 24V servo power design (12V to 24V
boost converter, ASMC-04B servos) is superseded and must not be applied to the 12V servos.

**Wiring constraint (hardware-damage risk if skipped)**: servo power never runs through the PCA9685
breakout's `V+` terminal or through the multiplexer — that terminal is a passive pass-through bussed
to every servo header and is not rated for servo current. Servo power runs from its own converter to
each servo; only the PWM signal wire goes to the PCA9685 or the multiplexer; ground must be common.

**Hardware status note**: the actuation transport is PCA9685 I2C PWM. A PCA9685 holds its last pulse
if its host or the I2C bus is lost. There is no external hardware watchdog (owner decision):
`lawnberry-outputs-guard` writes the safe outputs for a hung or dead backend; a lost bus, or a Pi
that stops as a whole, leaves the last pulse (the Alta commands no output). Nothing has been built or
validated on the mower; see `docs/hardware-feature-matrix.md`'s tractor section and
`tractor-platform.md`.

## Camera and Vision System

### Raspberry Pi Camera Module
**Function**: Object detection, monitoring, and documentation
**Specifications**:
- 8MP Sony IMX219 sensor
- 1080p video at 30fps
- Fixed focus lens with 62.2° field of view
- Camera Serial Interface (CSI) connection

**Applications**:
- Live monitoring via web interface
- Image collection for AI training
- Its frames feed the Libre Alta's object detector (`docs/alta-npu-detections.md`); detections are
  advisory, never a stop source

## Display and User Interface

### SSD1306 OLED Display
**Function**: Local status display and diagnostics
**Specifications**:
- 128x64 pixel monochrome display
- I2C interface with 0x3C address
- Fitting on the mower is not recorded
- High contrast for outdoor visibility

**Software**: none. The backend has no display driver; `spec/hardware.yaml` only registers the
address.

## Physical Design and Enclosures

**Sensor Protection**:
- Individual weatherproof housings for exposed sensors
- UV-resistant materials for long-term outdoor exposure
- Easy access for cleaning and maintenance
- Secure mounting to prevent vibration damage

### Mechanical Platform
**Chassis Design**:
- The mower's own chassis, with printed mounts and a computer box (`hardware/mounts/`)
- Servo linkage actuates the drive levers fore/aft only (see `tractor-platform.md`)
- Integrated cable management and routing

## Connectivity and Communication

### Wireless Communications
**WiFi Connectivity**:
- 802.11ac dual-band (2.4GHz and 5GHz)
- WPA2/WPA3 security support
- Falls back to HaLow when Wi-Fi is dead (`halow-failover.service`)

**Wi-Fi HaLow**: two access points, both bridged into the house LAN. The Orange Pi 4 Pro serves the
Pi 5; the Pi Zero 2 W serves the Libre Alta, which falls back to the Orange Pi while the Pi Zero is
away. Each station reports its own link. Addresses and names: `docs/halow-topology.md`. The Pi 5 and
the Alta are also joined by a direct Ethernet cable (`systemd/controller-link/`, 10.73.56.0/30).

### Wired Interfaces
**Available Ports**:
- USB: the stereo camera. The Coral accelerator and high-gain Wi-Fi adapter that `spec/hardware.yaml`
  lists are not plugged in (2026-12-24), and no code uses a Coral
- HDMI for direct display connection
- MicroSD card for system storage and logging

## Expansion and Customization

### Expansion Possibilities
**Sensor Additions**:
- Additional ToF sensors for expanded coverage (within baseline)

**Actuator Additions**:
- Horn or alarm for safety alerts
- Additional motors for specialized attachments

## Maintenance Access Points

### Regular Maintenance Access
**Daily/Weekly Access**:
- Battery voltage and connection points
- Blade inspection and replacement area
- Camera lens and sensor cleaning points
- Display and control interface

**Monthly/Seasonal Access**:
- Electrical connection inspection
- Software and firmware update access

### Diagnostic and Service Access
**Professional Service Points**:
- Diagnostic port access for testing
- Component replacement access
- Calibration and alignment references

## Safety Systems Integration

### Hardware Safety Features
**Mechanical Safety**:
- The mower's OEM guards and interlocks (PARK, seat, PTO), which are not bypassed
- Tilt sensing (the Sense HAT's LSM9DS1 on the Libre Alta) for rollover protection: over the limit latches the E-stop, with the platform disabled too (`deployment-guide.md`, "Tilt on the default platform"); not tested on the mower
- No added physical E-stop and no external hardware watchdog (owner decision, constitution 6.0.0)

**Electrical Safety**:
- Fusing and load protection on every added branch off the 12V battery
- Overcurrent and ground-fault protection on new branches are part of the open electrical design

### Software Safety Integration
**Sensor Monitoring**:
- Continuous health checking of all sensors
- Fault detection and response

**Communication Safety**:
- Software watchdog and actuation self-check on motor control (tractor platform enabled only);
  `lawnberry-outputs-guard` for a hung backend
- Peer heartbeat between the Pi 5 and the Libre Alta (losing the Alta stops the mower, owner ruling R36; the Alta commands no output)
- Dashboard E-STOP (software); there is no physical or remote-handset E-stop (owner decision D3)

## Telemetry and Monitoring

### Real-Time Telemetry System
The LawnBerryPi v2 system includes a comprehensive telemetry hub that aggregates data from all sensors and subsystems:

**Telemetry Channels**:
- **GPS/Position**: Latitude, longitude, altitude, accuracy, satellite count, RTK status
- **IMU/Orientation**: Roll, pitch, a relative yaw and acceleration (from the Alta)
- **Environmental**: Temperature, humidity, barometric pressure (BME280, not fitted)
- **Power**: Battery voltage and current (INA3221, not fitted)
- **Obstacle Detection**: ToF sensor distances (left/right; not fitted)
- **Actuator Status**: Lever, throttle, blade and engine state, interlock reason
- **System Health**: CPU usage, memory usage, disk space, network connectivity

**Data Access**:
- REST API: GET /api/v2/dashboard/telemetry for a JSON snapshot
- WebSocket: Real-time streaming, default 5Hz (the constitution's minimum, 7.0.0); a client can request 5-10Hz (the hub clamps to that range)
- Export: GET /api/v2/telemetry/export (JSON/CSV) reads a diagnostic table that only simulation
  fills; record a run with POST /api/v2/capture/start and /stop

### Map Configuration System
Operators can define working boundaries, exclusion zones, and point-of-interest markers through the map interface:

**Map sources** (Leaflet): USGS aerial imagery (NAIP areas can be downloaded to the mower),
OpenStreetMap and OpenTopoMap. Google Maps is not loaded (owner decision 2026-11-22).

**Configuration Features**:
- GeoJSON-based boundary definitions
- Boundaries may not overlap; exclusion and mowing zones must lie inside them
- Validation with Shapely geometry checks
- Real-time boundary visualization

### Settings Management
Settings are saved as JSON files under `data/` and served at `/api/v2/settings`: the system
profile, security level, maps, GPS-loss policy and remote access. `GET /api/v2/settings/schema`
lists every field and whether it takes effect or is only stored.

**Profile Management**:
- Version conflict detection (409)
- Constitutional branding checksum validation
- Some changes are written to the audit log

---

## AI and Advanced Sensor Hardware

### Hailo-8L AI Accelerator (installed on the deployed Pi 5)
**Function**: Edge AI inference for autonomous mowing control
**Specifications**:
- 13 TOPS INT8 compute performance
- PCIe/M.2 interface
- Power consumption: < 5W
- Supports HEF model format

**Key Responsibilities**:
- The camera's object detector (advisory, never a stop source)
- Vision-Language-Action (VLA) steering/throttle model, when one is deployed (none is)
- Target inference time: < 50ms (measured on HailoRT 4.24.0: YOLO26s 41.7 FPS, YOLO26m 20.6 FPS; HEFs must be compiled for `hailo8l`)

### ELP USB Stereo Camera (ELP-USB960P2CAM-V90)
**Function**: Depth perception and stereo vision for obstacle detection
**Specifications**:
- Resolution: 2560x960 combined (1280x960 per eye)
- Interface: USB 2.0 UVC
- Vendor ID: 32e4, Product ID: 9750
- Synchronized shutters (< 1ms difference)
- Frame rate: Up to 60fps

**Key Responsibilities**:
- Left eye feeds the Hailo detector (`docs/ai-architecture.md`)
- Relative depth view for the operator: a colourised disparity map of the unrectified eyes
  (`docs/stereo-depth.md`). It is not metric; the Thor computes metric depth once a stereo
  calibration exists (none does, `docs/stereo-thor-perception.md`)
- Training data collection

**Picture controls**: the camera keeps its UVC gain, gamma, sharpness and exposure settings until it
loses power. `camera.stereo.controls` in `config/hardware.yaml` is written to it each time the camera
service opens it, so the picture does not inherit an earlier session's extremes.

### Pi Camera 2 (IMX219)
**Function**: High-resolution RGB imaging for lawn analysis
**Specifications**:
- Sensor: Sony IMX219 8MP
- Max resolution: 3280x2464 @ 21fps
- HD mode: 1920x1080 @ 47fps
- Interface: CSI

**Key Responsibilities**:
- HD video streaming
- Training data capture

### LC29H(DA) GPS/RTK Module
**Function**: Centimeter-accurate positioning via RTK corrections
**Specifications**:
- Interface: UART at 115200 baud
- Protocol: NMEA + PQTM/PAIR proprietary
- RTK accuracy: < 1cm with corrections
- Device: /dev/ttyAMA0 (Pi 5)

**Key Responsibilities**:
- Real-time position tracking
- RTK fix status monitoring
- NTRIP corrections integration
- Geofence boundary enforcement

### Removed from the design (D4/D7)
Owner decisions D4 and D7 (2026-11-21) removed the earlier push-mower platform and the panel
charging hardware. None of the following is hardware of this mower: the RoboHAT RP2040 drive
controller, the Cytron MDDRC10 driver and L298N fallback, the joystick differential drive, the
IBT-4 blade driver and 997 blade motor, the HC-SR04 ultrasonic sensors (and the later four-JSN-SR04T
target), the 24V servo power (ASMC-04B, 12V-to-24V boost), the LiFePO4 30 Ah pack, and the solar
panel with its Victron charge controller. Code that still refers to them is scheduled for deletion
and is not a feature.

### Not in baseline
The u-blox ZED-F9P is not the rover receiver; the LC29H-DA is (decision of 2026-11-21, register
C-08). The RTK base station is an LC29H(BS) on the Pi Zero 2 W (`runbooks/rtk-base.md`).

### BNO085 IMU (alternative; not fitted)
**Function**: 9-axis orientation and motion sensing
**Specifications**:
- Interface: UART4 (GPIO12/13)
- Axes: 3-axis accelerometer, gyroscope, magnetometer
- Features: Sensor fusion, game rotation vector

**Key Responsibilities**:
- Heading/yaw determination
- Tilt safety detection
- Dead reckoning support
- Motion tracking

---

For API documentation and operational procedures, see [OPERATIONS.md](OPERATIONS.md). For hardware capabilities and configuration options, see the [Hardware Feature Matrix](hardware-feature-matrix.md).

*Hardware Overview - Part of LawnBerryPi Documentation v2.0*
