# Constitutional Bootstrap

Summary of the governing rules, kept in step with `/.specify/memory/constitution.md` (version
7.0.0, last amended 2026-12-04). That file is the only authority; this one is a pointer and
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
  on a controller fault. Starting is press-and-hold with a maximum crank time and a person at the
  mower.
- Blade interlocks (7.0.0): software engages and disengages the blades; engagement needs
  authorization, a running engine, not-reverse and the operator attestation; reverse (both levers
  negative) disengages them.
- Telemetry: 5 Hz minimum (7.0.0).
- One recognized platform: the Toro TimeCutter 77603 (60 in) zero-turn mower conversion. The
  differential-drive push-mower platform is removed.
- Bench acceptance criteria: `docs/tractor-acceptance-criteria.md`.

Refer to `/.specify/memory/constitution.md` for governing rules.
