# Runbooks

One page per task an operator or an engineer performs on the machine. Each states what it
touches, how to check the result, and how to undo it. Nothing here needs a secret written
down: where a key is required, the page names the file that holds it.

| Runbook | When | Touches |
|---|---|---|
| [Bench bring-up](bench-bring-up.md) | the three boards are on a table and something is wrong, or the levers have to be calibrated | Pi 5, Libre Alta, RTK base Pi |
| [The direct link](direct-link.md) | the Pi and the Alta cannot see each other | `eth0` on both, `/etc/netplan` |
| [The IMU stream](imu-stream.md) | tilt or roll is missing on the dashboard | `lawnberry-imu` on the Alta, the backend on the Pi |
| [Deploying a build](deploy.md) | a tagged build is ready for the Pi | `/apps/lawnberry-pi`, systemd |
| [Deploying to the Alta](deploy-alta.md) | the same tag goes on the Libre Alta | `/opt/lawnberry`, `/opt/altapanel`, systemd |
| [Recovery](recovery.md) | a board is unreachable or a service will not start | the mower's boards and both access points |
| [The RTK base](rtk-base.md) | the own base is to be surveyed, locked, enabled, or the rover moved onto it (or back to NTRIP) | Pi Zero `rtk-base`, Pi 5 `rtk-corrections` |
| [Safety acceptance](safety-acceptance.md) | the mower is ready for GOAL phase 4: the twelve sections of the acceptance criteria, measured | the mower, the Pi 5, the Alta, the PCA9685 |
| [HaLow range test](halow-range.md) | the link from the Pi 5 or the Alta to its access point must be shown at 300-400 m | the HaLow radios, `halow0`, the access point, the Alta's `halow-watchdog` |
| [Printing and fitting the mounts](mounts-and-prints.md) | the mounts, the carrier, the tower and the base-station box are to be printed and fitted | a printer, the unpowered mower, the porch post |
| [Supervised field trials](field-trials.md) | acceptance is done and the mower goes on open ground (GOAL phase 7) | the mower, the mowing area, all three boards, the dashboard |
| [Pictures for the cut line](cutline-data.md) | the cut-line model is to learn this lawn | the Pi Camera, the antenna, recorded mows |
| [Detector approach tests](detector-approach-tests.md) | a yard detector is to be approved for the mower | the camera and the position (read only), `data/yard_frames` on the Pi |

Two rules that every page repeats because they have bitten us:

- **`netplan apply` is forbidden** on the Pi 5 and the Alta: it bounces every interface,
  Wi-Fi and HaLow included. Use `netplan generate` + `networkctl reload` + `networkctl
  reconfigure <iface>`.
- **Never print the link key.** It lives in `/apps/lawnberry-pi/.env` (Pi, 0600) and
  `/etc/lawnberry/link.env` (Alta, 0640 `root:lawnberry`). Copy it board-to-board through
  `ssh` without letting it reach a terminal or a file in the repository.
