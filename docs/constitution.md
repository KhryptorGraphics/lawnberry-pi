# Constitutional Bootstrap

Summary of the governing rules, kept in step with `/.specify/memory/constitution.md` (version
6.0.0, last amended 2026-11-22). That file is the only authority; this one is a pointer and
carries no rule of its own.

- Platform: 64-bit ARM Linux as deployed (Ubuntu 24.04 on the Raspberry Pi 5), Python 3.11. The
  Libre Alta is the backup controller. Principle I no longer names Raspberry Pi OS Bookworm.
- AI package isolation: pycoral/edgetpu banned in main env; Coral in isolated venv-coral
- Resource ownership: camera-stream.service exclusively owns camera; other services consume via IPC
- Failsafe is software-only (6.0.0): the Pi 5 and the Libre Alta monitor each other by heartbeat.
  There is no external hardware watchdog and no added physical E-stop; the software stop path is
  the only stop path. See Principle VI and its residual-risk statement.
- One recognized platform: the Toro TimeCutter 77603 (60 in) zero-turn mower conversion. The
  differential-drive push-mower platform is removed.

Refer to `/.specify/memory/constitution.md` for governing rules.
