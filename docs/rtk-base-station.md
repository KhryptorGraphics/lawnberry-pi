# House RTK Base Station — Implementation Specification
Status: the receiver is on the Pi Zero 2 W since 2026-12-09 (before that on the Orange Pi 4 Pro); `docs/runbooks/rtk-base.md` has its state and the procedure. Target: LawnBerry Pi mower.

## Hardware and topology
- Base: Pi Zero 2 W running the base station service, Quectel LC29H(BS) receiver (Waveshare HAT, claimed SKU 25280; verify the printed label and vendor documentation), reachable as a USB serial bridge (CP2102N) on its stable by-id path, with a stationary outdoor active L1/L5 GNSS antenna.
- Rover: Raspberry Pi 5 with LC29H(DA) GNSS HAT and matching L1/L5 antenna. This is the mower.
- Network: the base is itself the HaLow access point of the Alta; the Pi 5 is a station of the Orange Pi 4 Pro's (`docs/halow-topology.md`) and reaches the Alta over a direct Ethernet cable. Base corrections reach the rover over the home LAN and the Pi 5's Wi-Fi or HaLow link.
- Flow: satellites -> fixed antenna -> LC29H(BS) -> CP2102N USB -> `str2str` -> raw RTCM3 on `tcp://<base>:5017` -> home LAN/HaLow -> Pi 5 -> LC29H(DA).
- The route `GET /api/v2/rtk/base` reports whether that stream is configured, reachable and which RTCM3 message types it carries; it reads `RTK_BASE_ADDR`/`RTK_BASE_PORT` (default 5017) and opens no socket when the base is unconfigured.
- Hardware connector, antenna voltage/bias, UART pin mapping, voltage levels, serial baud, RTCM message set, and vendor-specific survey-in commands MUST be verified from exact shipped hardware/manual before wiring/configuring. Never assume rover and base are interchangeable.

## Functional requirements
1. Headless service managed by systemd on the Pi Zero 2 W (`systemd/rtk-base/rtk-base.service`), starts on boot and recovers from serial/network interruption.
2. Detect and configure the GNSS serial device without taking over the OS serial console; avoid conflicting GPIO services.
3. Obtain base position via supported survey-in, or enter externally surveyed known antenna coordinates. Record datum/reference frame, coordinate epoch, antenna reference point and measured antenna height; do not claim survey-in alone guarantees centimeter absolute accuracy.
4. Stream supported RTCM 3 correction messages from base to one or more rover clients using a documented, configurable TCP or NTRIP interface. Prefer established maintained software; avoid bespoke RTCM parsing when not needed.
5. Pi 5 client reconnects automatically, validates freshness, forwards raw corrections to LC29H(DA), and reports rover RTK status (no fix/float/fixed), age of corrections, satellites, and link health.
6. Configuration in environment/config file; no hard-coded LAN IPs, passwords, coordinates or device paths. Restrict caster access to LAN/VPN; authenticated NTRIP if exposed; no public default exposure.
7. Logging and health endpoints: serial state, correction throughput, last RTCM timestamp, connection count, base survey state, GNSS status, restart count, and clock timestamps. Include a simple dashboard integration hook.
8. Network disruptions must never cause mower to continue autonomous motion on stale positioning. Signal degraded/unavailable RTK to navigation; safety supervisor must enforce a validated safe state, including controlled stop where appropriate. Do not treat RTK alone as collision avoidance.

## Antenna and site
Mount rigidly with clear sky, away from reflective metal and tree canopy; weatherproof connections and strain relief. Do not move after calibration. Document antenna location, cable length/loss, lightning/surge protection plan, and power supply. Use short low-loss RF cable or position receiver closer to antenna.

## Claude Code implementation tasks
- Inspect existing repository GNSS/NTRIP/RTK components before editing; reuse interfaces and avoid breaking current CORS NTRIP client.
- Add `docs/rtk-base-station.md` (this spec), a base station deployment/service (`systemd/rtk-base/`), and rover integration adapter only after identifying existing code layout.
- Separate base station and rover configs. Provide an offline mock RTCM source and simulated disconnect tests before connecting hardware.
- Tests: serial reconnect, startup without hardware, RTCM framing/transport integrity, stale correction timeout, authentication, LAN-to-HaLow routing, rover FIX/FLOAT transitions, and graceful shutdown.
- Provide setup instructions for the Pi Zero 2 W base (the runbook is `docs/runbooks/rtk-base.md`; receiver notes in `docs/rtk-base-station-lc29h-bs.md`), antenna survey/known-point workflow, systemd installation, logs, network port 5017 and firewall (`systemd/rtk-base/lan.nft`).
- Do not enable unattended mower movement or blade operation during RTK bring-up.

## Acceptance criteria
- Base reboots unattended and resumes valid RTCM transmission.
- Rover receives corrections over house LAN + HaLow and reports correction age and RTK status.
- Drop network or base serial: client reconnects, reports degraded state immediately, and navigation inhibits autonomous operation as specified by safety controller.
- Verify static open-sky RTK FIX with measured horizontal error against a surveyed reference; record results and conditions. Do not promise a fixed centimeter error without field validation.

## Hardware-arrival checklist
Confirm LC29H(BS) printed marking and firmware, antenna L1/L5 support and connector, the exact CP2102N by-id serial path and baud rate, RTCM output capabilities, and actual HaLow network routing. Photograph labels and record firmware versions before implementing hardware-specific commands.
