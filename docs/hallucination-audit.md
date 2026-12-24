# LawnBerry Pi – Hallucination Audit (Hardware/Features)

## Status on 2026-12-04 (closed)

Every finding of the 2025-10-05 audit is closed against the owner decisions D1-D8
(`plan/2026-11-22-alignment/00-decisions.md`) and constitution 7.0.0. "Closed" means the
documents named below no longer present the item as current hardware; it does not mean anything
was built or validated. Grounding is now `spec/hardware.yaml`, `config/*.yaml` and
`plan/2026-11-22-alignment/01-requirements-register.md`.

| # | Item | Status | Where it stands now |
|---|------|--------|---------------------|
| 1 | Secondary USB cameras | Closed | Removed from `installation-setup-guide.md`. The ELP USB stereo camera is baseline (`config/hardware.yaml`); no other USB camera is. |
| 2 | Ultrasonic sensors | Closed — removed (D4) | Listed only under "Removed from the design (D4/D7)" in `hardware-overview.md` and `hardware-feature-matrix.md`; `ultrasonic-wiring-guide.md` is labelled removed. The later four-sensor target (register D-13) is superseded by D4. |
| 3 | LiDAR | Closed — not in baseline | "Not in baseline" in `hardware-feature-matrix.md`; absent from the install guide and the overview. |
| 4 | Physical weather station | Closed — not in baseline | "Not in baseline" in `hardware-feature-matrix.md`; weather readings come only from the BME280 (not fitted), and no external weather source is called (`backend/src/api/routers/weather.py`). |
| 5 | Cellular modem | Closed | Absent from every reconciled document. |
| 6 | RC receiver | Closed — not in baseline | "Not in baseline" in `hardware-feature-matrix.md`, with the handset E-stop (no added physical E-stop, D3). |
| 7 | Jetson Nano / Movidius NCS | Closed — not in baseline | "Not in baseline" in `hardware-feature-matrix.md`. |
| 8 | Night-vision camera, pan/tilt mount | Closed — not in baseline | "Not in baseline" in `hardware-feature-matrix.md`. |
| 9 | Perimeter wire sensors | Closed | Absent from every reconciled document. |
| 10 | u-blox NEO-9M | Closed — not in baseline | Kept only as a doc-level suggestion under "Not in baseline" in `installation-setup-guide.md`. |
| 11 | Non-BNO085 IMUs | Superseded 2026-12-04 | The owner fitted a Raspberry Pi Sense HAT to the Pi 5 (on the Libre Alta since 2026-12-07); its LSM9DS1, streamed to the Pi, is the IMU the backend reads (`spec/hardware.yaml` `sense_hat`, `imu-on-the-alta.md`). BNO055 and MPU-9250 stay unsupported backups under "Not in baseline"; the BNO085 is the alternative, not fitted. |
| 12 | Pi Camera Module v3 as primary | Closed | The install guide names the Pi Camera v2. |
| 13 | BTS7960 driver | Closed | Absent; the push-mower drive it was compared with is removed (D4). |
| N1 | OLED SSD1306 (former non-finding) | Open fact, not a hallucination | In `spec/hardware.yaml` on I2C bus 3, with no driver; fitting on the mower is not recorded, and it did not answer on the Pi's bus 1 while the Sense HAT sat there (`tractor-platform.md`, open decision 17). |
| N2 | L298N fallback (former non-finding) | Closed — removed (D4) | No longer baseline; listed only under "Removed" sections. |
| N3 | Coral USB / Hailo (former non-finding) | Corrected | The Pi's accelerator is the Hailo-8L (M.2, PCIe), installed and benchmarked (C-23); the Alta's NPU runs an advisory detector (R18). There is no Coral code or Coral venv, though `spec/hardware.yaml` still lists Coral. |

Findings added by the 2026-11-22 requirements register and closed in the same reconciliation:

| Register | Item | Status | Where it stands now |
|---|---|---|---|
| C-01 | Mower model | Closed (D1) | Toro TimeCutter MAX Havoc MyRIDE 60 in, model 77603; the earlier model appears only under "Legacy references" in `tractor-platform.md` and `hardware.md`. |
| C-08 | Rover GNSS | Closed | Quectel LC29H-DA on UART; the RTK base is an LC29H(BS) on the Pi Zero 2 W (`runbooks/rtk-base.md`), and the ZED-F9P is not fitted. |
| C-10 | Operating system | Closed | Ubuntu 24.04, Python 3.12 as deployed (constitution 7.0.0, Principle I). |
| C-22 | Missing acceptance criteria | Closed | `tractor-acceptance-criteria.md` restored and rewritten to D1-D8. |
| C-23 | AI accelerator | Closed | Hailo-8L, measured on HailoRT 4.24.0. |
| C-28 | IMU status | Closed (documented), updated 2026-12-24 | The Sense HAT's LSM9DS1 is on the Libre Alta and streamed to the Pi; it is not on the mower. The tilt monitor acts with the tractor platform disabled too (`deployment-guide.md`; `tractor-platform.md`, open decision 9). |
| C-29 | Battery | Closed (documented), updated 2026-12-24 | The mower's 12 V starting battery; the `config/limits.yaml` thresholds are the owner's (R13: 12.0 V warn, 11.5 V critical), measured values still owed. |
| L-01..L-08 | Push-mower and charging hardware | Closed (D4, D7) | Listed only in "Removed from the design" sections. |
| minor | Pi 5 RAM | Closed | 8 GB as deployed (`autonomy-toolchain-matrix.md`). |

---

## Historical audit snapshot (2025-10-05) — legacy, not current guidance

Everything below is the original audit, kept as history. Its grounding (`spec/hardware.yaml` as it
then stood) listed the removed push-mower hardware as baseline, so its remediation advice to keep
those parts is withdrawn.

This audit lists hardware and feature mentions introduced in this repository that are not present in the canonical hardware baseline and integration docs. Source of truth used for grounding:
- spec/hardware.yaml (canonical hardware baseline)
- docs/hardware-integration.md
- docs/hardware-overview.md
- docs/hardware-feature-matrix.md

Scope: Identify out-of-scope or misleading items ("hallucinations"), where they appear, why they’re out-of-scope, and propose remediation.

### Summary of Findings

- Secondary USB cameras ("USB Cameras (compatible as secondary)")
- Ultrasonic sensors (HC-SR04)
- LiDAR modules (e.g., RPLidar A1/A2)
- Physical weather station hardware
- Cellular modem (4G/LTE USB)
- RC receiver (PPM/PWM manual override)
- Jetson Nano / Intel Movidius Neural Compute Stick accelerators
- Night-vision IR camera and pan/tilt servo mount
- Perimeter wire sensors
- u-blox NEO-9M GPS module (recommendation) — KEEP (doc-only recommendation)
- Non-BNO085 IMUs (BNO055, MPU-9250, LSM9DS1) — KEEP BNO055 and MPU-9250 as simple backups; REMOVE LSM9DS1
- Pi Camera Module v3 as primary
- BTS7960 motor driver recommendation

Notes:
- Coral USB and Hailo accelerators are listed in spec/hardware.yaml; these are not hallucinations (though Hailo is optional and conflicts with RoboHAT per spec notes).
- OLED SSD1306 display and L298N blade/drive fallback are in the baseline; not hallucinations.

### Detailed Items

#### 1) Secondary USB Cameras
- Where found:
  - docs/installation-setup-guide.md → Hardware Requirements → Camera System: "USB Cameras (compatible as secondary)"
- Why out-of-scope:
  - spec/hardware.yaml specifies a single Pi Camera (vision.camera: Pi Camera v2); no mention of multiple/secondary cameras.
  - docs/hardware-integration.md does not mention secondary cameras.
- Remediation:
  - Remove the bullet from installation guide, or move to a "Future Considerations" section clearly marked as not implemented/spec’d.
  - If multi-camera is desired later, add to spec/hardware.yaml first with platform constraints.

#### 2) Ultrasonic Sensors (HC-SR04)
- Where found:
  - docs/installation-setup-guide.md → Hardware Requirements → Proximity & Safety: "Ultrasonic Sensors: 4x HC-SR04 or equivalent"
  - docs/hardware-feature-matrix.md → Sensors: Ultrasonic (optional) [present as optional]
- Why out-of-scope:
  - spec/hardware.yaml sensors list VL53L0X ToF (x2), BME280, BNO085; no ultrasonic devices.
- Remediation:
  - Remove from installation guide. In feature matrix, either remove or mark as explicitly "Not in baseline; not implemented" under a separate "Proposed/Backlog" section.

#### 3) LiDAR (RPLidar A1/A2 or generic LiDAR)
- Where found:
  - docs/installation-setup-guide.md → Optional Hardware: "LiDAR Module: RPLidar A1/A2 or similar"
  - docs/hardware-feature-matrix.md → Advanced Sensors (Optional): LiDAR
  - docs/hardware-overview.md → Expansion Possibilities: LiDAR module
- Why out-of-scope:
  - Not present in spec/hardware.yaml devices list.
- Remediation:
  - Remove LiDAR mentions from installation guide. In the other docs, move LiDAR to a "Future/Ideas" section with a clear note: not supported/implemented in v2 baseline, not validated for Pi 4/5 constraints.

#### 4) Physical Weather Station Hardware
- Where found:
  - docs/installation-setup-guide.md → Optional Hardware: "Weather Station: I2C weather sensors"
  - docs/hardware-feature-matrix.md → Optional/Future Hardware: Weather station integration (appears in multiple sections)
- Why out-of-scope:
  - spec/hardware.yaml only references external weather via software (OpenWeather) indirectly through services; no physical station listed.
- Remediation:
  - Remove from installation guide. In feature matrix, move to "Proposed/Backlog" and explicitly state: not implemented; current system uses OpenWeather API only.

#### 5) Cellular Modem (4G/LTE USB)
- Where found:
  - docs/installation-setup-guide.md → Optional Hardware: "Cellular Modem: 4G/LTE USB modem for remote connectivity"
- Why out-of-scope:
  - spec/hardware.yaml comms include WiFi, Bluetooth (optional), Ethernet (bench-only); no cellular modem.
- Remediation:
  - Remove from installation guide. If cellular is desired later, add to spec with driver, bandwidth, and power constraints first.

#### 6) RC Receiver (PPM/PWM Manual Override)
- Where found:
  - docs/hardware-feature-matrix.md → Optional and Future Hardware → Remote Control (PPM/PWM)
- Why out-of-scope:
  - Not present in spec/hardware.yaml or integration guide; introduces safety and control model changes.
- Remediation:
  - Remove from matrix or move under "Proposed/Backlog" with explicit note: not implemented and not planned without safety sign-off.

#### 7) Jetson Nano / Intel Movidius NCS (AI accelerators)
- Where found:
  - docs/hardware-feature-matrix.md → AI Acceleration (Optional): Jetson Nano, Intel Movidius Neural Compute Stick
- Why out-of-scope:
  - spec/hardware.yaml only lists Coral (USB) and Hailo (optional/conflicts) with specific constraints; Jetson/Movidius are not part of supported accelerators and may not meet platform isolation requirements.
- Remediation:
  - Remove these items or move to "Not supported" section. Keep only Coral/Hailo per spec with clear constraints.

#### 8) Night-Vision IR Camera and Pan/Tilt Servo Mount
- Where found:
  - docs/hardware-feature-matrix.md → Camera Configuration: Night Vision (optional IR camera), Pan/Tilt (optional servo mount)
- Why out-of-scope:
  - spec/hardware.yaml defines only the standard Pi Camera v2; no night-vision or pan/tilt hardware.
- Remediation:
  - Move to "Future/Ideas" with explicit "not implemented" disclaimer, or remove to avoid confusion.

#### 9) Perimeter Wire Sensors
- Where found:
  - docs/installation-setup-guide.md → Proximity & Safety: "Perimeter Wire Sensors (optional)"
- Why out-of-scope:
  - Not present in spec/hardware.yaml or integration guide.
- Remediation:
  - Remove from installation guide. If considered later, must go through design, safety, and hardware abstraction updates.

#### 10) u-blox NEO-9M GPS (recommendation) — accepted as doc-only
- Where found:
  - docs/installation-setup-guide.md → Hardware Requirements → Navigation & Positioning: "Recommended: u-blox NEO-8M or NEO-9M based modules"
- Why note-worthy:
  - spec/hardware.yaml baseline lists ZED-F9P (USB) and NEO-8M (UART). NEO-9M is not listed, but the user wants it left as a recommendation.
- Remediation:
  - Keep the NEO-9M reference as a recommendation in docs. Mark clearly as "not in baseline; doc-only suggestion" unless/ until added to spec/hardware.yaml with interface/performance details.

#### 11) Non-BNO085 IMUs (BNO055, MPU-9250)
- Where found:
  - docs/installation-setup-guide.md → Hardware Requirements → IMU/Compass: "Recommended: BNO055, MPU-9250, or LSM9DS1"
- Why note-worthy:
  - spec/hardware.yaml baseline is BNO085. The user wants BNO055 and MPU-9250 allowed as simple backup options.
- Remediation:
  - Keep BNO055 and MPU-9250 mentioned as backups in docs with a clear note: "Backups—check code support before use". Remove LSM9DS1 from recommendations unless added to spec later. If we intend to support BNO055/MPU-9250 in code, enumerate them in spec with interface and data rate constraints.

#### 12) Pi Camera Module v3 (primary)
- Where found:
  - docs/installation-setup-guide.md → Hardware Requirements → Camera System: "Pi Camera Module v3 (primary)"
- Why out-of-scope:
  - spec/hardware.yaml and docs/hardware-overview.md specify Pi Camera v2. Camera ownership and IPC assumptions are defined for that device.
- Remediation:
  - Amend to Pi Camera v2. If v3 is supported, update spec/hardware.yaml and camera-stream service notes, and verify on Pi 4/5.

#### 13) BTS7960 motor driver (recommendation)
- Where found:
  - docs/installation-setup-guide.md → Hardware Requirements → Motor & Power: "Recommended: L298N, BTS7960, or similar"
- Why out-of-scope:
  - spec/hardware.yaml defines drive as RoboHAT→Cytron MDDRC10 (preferred) with L298N fallback; cutting system uses IBT-4. BTS7960 is not listed in baseline.
- Remediation:
  - Remove BTS7960 recommendation. Keep Cytron MDDRC10 (via RoboHAT) and L298N (fallback) for drive, and IBT-4 for blade per spec.

### Non-Findings (explicitly allowed by spec)
- OLED SSD1306 display (I2C 0x3C) – In spec/hardware.yaml and integration guide.
- L298N Dual H-Bridge fallback – Alternative drive controller when RoboHAT+MDDRC10 is unavailable.
- Coral USB and Hailo-8L accelerators – In spec/hardware.yaml (Hailo optional with conflict note).

### Recommended Remediation Plan
- Update docs/installation-setup-guide.md to remove items 1, 2, 3, 4, 5, 9.
- Update docs/hardware-feature-matrix.md to either:
  - Remove items 2, 3, 4, 6, 7, 8, or
  - Move them under a clearly titled section (e.g., "Future/Backlog – Not in Baseline") with an explicit disclaimer: "Not implemented or supported in LawnBerry Pi v2 baseline. Not validated for Pi 4B/5."
- In docs/hardware-overview.md, move LiDAR from "Expansion Possibilities" to the same "Future/Backlog" section or add a strong disclaimer.
- Gate any remaining mentions with SIM_MODE-only notes or mark them as "not supported" to avoid operator confusion.

### Audit Metadata
- Date: 2025-10-05
- Grounding: spec/hardware.yaml, docs/hardware-integration.md, docs/hardware-overview.md
- Reviewer note: This audit focuses on hardware scope alignment. If a feature is desired, it must be added to spec/hardware.yaml and pass Platform Compliance checks (Pi 4B/5 compatibility, power/memory constraints, GPIO mapping, safety).
