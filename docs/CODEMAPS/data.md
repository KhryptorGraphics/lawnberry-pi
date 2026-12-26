<!-- Generated: 2026-10-06 | Files scanned: 474 | Token estimate: ~600 -->
# Data

## SQLite: `data/lawnberry.db` (core/persistence.py, 623 L)
| Table | Holds |
|---|---|
| schema_version | migration level |
| system_config | persisted settings blobs; row id 2 holds the E-stop latch (`save_estop_latch` / `load_estop_latch`), so a restart comes up latched if it went down latched (covered by SIM tests; not validated on the mower); row 3 holds the controller-link fault latch |
| map_zones, map_config, planning_jobs, telemetry_snapshots | created by the migrations; nothing writes them (the map and the planning jobs are JSON files, below) |
| hardware_telemetry_streams | per-component telemetry streams; written only by the SIM seeding of `GET /telemetry/stream` |
| audit_logs | operator and API audit trail |

Migrations are inline `CREATE TABLE IF NOT EXISTS` statements gated by schema_version. There is no ORM.

JSON files under `LAWNBERRY_DATA_DIR`: the map (`map_configuration_v2.json`), planning jobs, schedules, job history, settings and the GPS policy (all `*_v2.json`), and teach recordings in `teach/<id>/`.

## Config files (`config/`, loaded at lifespan into app.state)
hardware.yaml, limits.yaml, tractor.yaml (dormant platform; read by `services/tractor_service.py`; the measured pulses go to the untracked tractor.local.yaml), stereo.yaml, thor_link.yaml, cutline.yaml, controllers.yaml (the Pi 5 / Libre Alta heartbeat; ships with role, addresses, transport and port unset, so the link reports `not_configured`; the shared key is the environment variable `LAWNBERRY_CONTROLLER_LINK_KEY`, never this file), logging.yaml, default.json, remote_access.json, maps_settings.example.json, secrets.example.json, nginx.conf, secrets.json (gitignored), plus `.env` (NTRIP_* and similar). On the device, `LAWNBERRY_CONFIG_DIR`, `_LOG_DIR` and `_DATA_DIR` override the locations.

Untracked files laid over the tracked ones, kept by a deploy: hardware.local.yaml, tractor.local.yaml, limits.local.yaml (this mower's size and antenna, nothing else), stereo.local.yaml (the camera mount) and thor_link.local.yaml. What every machine of one property shares, addresses and names, is in `/etc/lawnberry/site.env` (example: site.env.example; `backend/src/core/site.py`, `docs/second-mower.md`).

## Pydantic models (`backend/src/models/`, about 45 files)
API and contract types:
- webui_contracts
- telemetry_exchange
- system_configuration
- navigation_state
- mower_data_frame
- zone
- mission
- tractor_control (state, interlock list, tilt block)
- controller_link (controller status, heartbeat, failover, relays, HaLow, INA3221 channels)
- thor_link (UDP datagram schema)
- training_data
- user_session

## File datasets
- **W1 capture sessions:** `<session>/` holds {gps,imu,commands,camera}.jsonl plus JPEG frames on one monotonic clock. A session that fails the integrity gate is renamed `.rejected`.
- **Recording sessions:** routers/recording.py.
- **GPU machine (offline; `python3 -m gpu_host data` names the folder, `docs/gpu-machines.md`):** {captures,datasets,sdg,assets,models,hailo}. Each SDG dataset is `sdg/<version>/{images,labels,rejected,idpass}` plus `manifest.json` (seed, assets_sha256, per-class counts, rejected_frames, rejected_exposure).

## Detector class set
`workshop/classes.py`: 61 classes; ids are append-only (the first 24 run hard-stop, damage, structure, terrain, unknown; later ids are appended).
