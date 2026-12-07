# Constitutional Bootstrap

Summary of the governing rules, kept in step with `/.specify/memory/constitution.md` (version
8.0.0, last amended 2026-12-07). That file is the only authority; this one is a pointer and
carries no rule of its own.

- Platform: 64-bit ARM Linux as deployed (Ubuntu 24.04 on the Raspberry Pi 5), Python 3.12 as
  deployed (supported range >=3.11,<3.13). The Libre Alta is the backup controller.
- AI package isolation: pycoral/edgetpu banned in main env; Coral in isolated venv-coral. The
  accelerator on the Pi 5 is the Hailo-8L.
- Resource ownership: camera-stream.service exclusively owns camera; other services consume via IPC
- Failsafe is software-only (6.0.0): the Pi 5 and the Libre Alta monitor each other by heartbeat.
  There is no external hardware watchdog and no added physical E-stop; the software stop path is
  the only stop path. See Principle VI and its residual-risk statement.
- E-stop: blades off, levers neutral, throttle idle; the engine keeps idling and is shut off only
  on a controller fault, by one energise-to-run kill contact per controller (R14).
- Engine start (8.0.0): a person starts it with the key at the mower. Software cannot crank — no
  starter relay, endpoint, keepalive or crank state exists (R4). The engine-running mark is the
  charging voltage on the INA3221 and reads unknown until that threshold is measured (R19).
- Transport (8.0.0): the Pi 5 and the Libre Alta are joined by a direct Ethernet cable, one /30,
  no gateway (R20). AI is advisory: a missing NPU or detections stream is reported as absent,
  never as "all clear".
- Blade interlocks (7.0.0): software engages and disengages the blades; engagement needs
  authorization, a running engine, not-reverse and the operator attestation; reverse (both levers
  negative) disengages them.
- Telemetry: 5 Hz minimum (7.0.0).
- One recognized platform: the Toro TimeCutter 77603 (60 in) zero-turn mower conversion. The
  differential-drive push-mower platform is removed.
- Bench acceptance criteria: `docs/tractor-acceptance-criteria.md`.

Refer to `/.specify/memory/constitution.md` for governing rules.
