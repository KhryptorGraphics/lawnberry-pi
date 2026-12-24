# Constitutional Bootstrap

Summary of the governing rules, kept in step with `/.specify/memory/constitution.md` (version
8.1.0, last amended 2026-12-07). That file is the only authority; this one is a pointer and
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
- Pi-Alta link (8.1.0): the Pi 5 and the Libre Alta are joined by a direct Ethernet cable, one /30,
  no gateway (R20). It carries the heartbeat, the Alta's IMU stream and the Alta's detector
  results, each sealed with HMAC-SHA256. AI is advisory: a missing NPU or detections stream is
  reported as absent, never as "all clear".
- IMU (8.1.0): the Sense HAT is on the Libre Alta and streams to the Pi; a sample older than
  0.2 s is no reading. When a reading is lost the mower revokes authorisation and stops (blade
  off, levers neutral, throttle idle, mission paused) without latching the E-stop, and refuses
  blade-on, motion beyond neutral, throttle above idle and authorise until a reading returns.
- Blade interlocks (7.0.0): software engages and disengages the blades; engagement needs
  authorization, a running engine, not-reverse and the operator attestation; reverse (both levers
  negative) disengages them. The wording is pending the owner's replacement rule (C-12).
- Telemetry: 5 Hz minimum (7.0.0).
- One recognized platform: the Toro TimeCutter 77603 (60 in) zero-turn mower conversion. The
  differential-drive push-mower platform is removed.
- Open gaps (8.1.0): nothing is proven on the mower, the safety monitors do not run while
  `config/tractor.yaml` has `enabled: false`, losing the Alta stops the mower on the Pi's outputs
  only (R36, the Alta has none), and several owner numbers are not given. The list is in Principle VI.
- Bench acceptance criteria: `docs/tractor-acceptance-criteria.md`.

Refer to `/.specify/memory/constitution.md` for governing rules.
