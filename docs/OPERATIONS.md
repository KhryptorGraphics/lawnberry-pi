# LawnBerry Pi v2 - Operations Guide

This document summarizes common operational procedures and API references relevant to day-to-day use on the deployed Ubuntu 24.04 (64-bit). All examples target Raspberry Pi 5 primarily, with Pi 4B compatibility noted where relevant.

## Services
- Backend API (FastAPI/Uvicorn): port 8081
- Web UI: port 3000 (`frontend/server.mjs` serves the built pages and proxies /api to the backend; `npm run dev`, Vite on :3000, for development)
- WebSocket: ws://127.0.0.1:8081/api/v2/ws/telemetry

## TLS/HTTPS Operations

On the deployed Pi there is nothing to renew: it has no nginx and no certificate, and the dashboard
and the API are plain HTTP on the house network (checked 2026-12-24). The renewal run is skipped
where there is neither nginx nor a Let's Encrypt directory.

HTTPS is set up by `scripts/setup.sh` (see `lets-encrypt.md`):
- nginx is installed and configured with a self-signed certificate.
- If `LB_DOMAIN` and `LETSENCRYPT_EMAIL` are set in `.env`, a Let’s Encrypt certificate is provisioned and nginx switched to it.
- A daily timer validates and renews it; on issues or imminent expiry it falls back to self-signed.

Useful commands on a host set up that way:
```bash
# Check renewal timer status and last/next run
systemctl list-timers | grep lawnberry-cert-renewal

# Inspect recent renewal logs
journalctl -u lawnberry-cert-renewal.service -n 200 --no-pager

# Force a renewal/validation cycle
sudo systemctl start lawnberry-cert-renewal.service

# Dry-run renewal test
sudo certbot renew --dry-run

# Backend health and metrics for TLS status
curl -s http://127.0.0.1:8081/api/v2/health | jq '.subsystems.tls'
curl -s http://127.0.0.1:8081/metrics | grep lawnberry_tls_cert_
```

Environment variables (set in `.env`):
- `LB_DOMAIN` – primary domain (CN)
- `LETSENCRYPT_EMAIL` – contact email for Let’s Encrypt
- `ALT_DOMAINS` – optional SANs (comma-separated), e.g., `www.example.com,api.example.com`
- `CLOUDFLARE_API_TOKEN` – optional, for DNS-01 (wildcards or no port 80)

## Health & Status
- GET http://127.0.0.1:8081/health → { status: "healthy" }
  - `sensor_health.components`: a sensor `config/hardware.yaml` does not declare fitted reads
    `not_fitted` and does not raise `overall_status`; a declared sensor that is offline is
    critical. A GNSS with no driver is `offline` with the import error as its `detail`.
- GET http://127.0.0.1:8081/api/v2/dashboard/status → system status
- GET http://127.0.0.1:8081/api/v2/dashboard/telemetry → telemetry snapshot
- GET http://127.0.0.1:8081/api/v2/telemetry/stream → telemetry stream
- GET http://127.0.0.1:8081/api/v2/telemetry/export → rows of the diagnostic telemetry table (only the simulation helper fills it: empty on the mower)

## Map & Planning
- GET/POST http://127.0.0.1:8081/api/v2/map/zones
- GET/PUT http://127.0.0.1:8081/api/v2/map/locations
- GET/PUT http://127.0.0.1:8081/api/v2/map/configuration → map configuration CRUD
- GET/POST http://127.0.0.1:8081/api/v2/planning/jobs; DELETE .../jobs/{id}; POST .../jobs/{id}/start|pause|resume|cancel

## Control
- POST http://127.0.0.1:8081/api/v2/tractor/* → mower actuation (levers, throttle, blade, attest, stop-engine, authorize/revoke, emergency-stop/clear-emergency); see `tractor-platform.md`. With the platform disabled (as shipped) commands answer 503 and an E-stop is cleared with `control/emergency_clear`
- POST http://127.0.0.1:8081/api/v2/control/emergency-stop
- POST http://127.0.0.1:8081/api/v2/control/emergency_clear → clear E-stop with confirmation

The bench checks for the stop paths are in `tractor-acceptance-criteria.md` (section 2).

## AI
- POST http://127.0.0.1:8081/api/v2/ai/enable / disable: start and stop AI navigation (a refusal
  says why); GET /api/v2/ai/status, /metrics, /health
- GET http://127.0.0.1:8081/api/v2/thor/link (link freshness, plan age, its geofence against the
  saved map) and /api/v2/thor/uploads (training-upload queue)

## Settings
- GET/PUT http://127.0.0.1:8081/api/v2/settings → settings profile management
- GET http://127.0.0.1:8081/api/v2/docs/bundle → offline documentation bundle
- POST http://127.0.0.1:8081/api/v2/verification-artifacts → upload verification artifacts

## Systemd
See systemd/*.service and systemd/install_services.sh for installation. Backend service listens on port 8081.

Certificate renewal units (nothing to renew on the deployed Pi):
- `lawnberry-cert-renewal.service` — on-demand renewal/validation + nginx reload + fallback
- `lawnberry-cert-renewal.timer` — runs the renewal daily with randomized delay

## WebSocket Topics
The V2 API provides WebSocket subscriptions for real-time data:
- `telemetry.{power,navigation,sensors,environmental,tof,stereo_camera,motors,system,weather,tractor,controllers,detections}`
- `system.{health,performance,connectivity,safety}`
- `jobs.progress`

Connect to ws://127.0.0.1:8081/api/v2/ws/telemetry and send:
```json
{
  "type": "subscribe",
  "topic": "telemetry.power"
}
```

## Latency Targets
Per constitutional requirements:
- **Pi 5**: API responses ≤250ms (p95)
- **Pi 4B**: API responses ≤350ms (p95)
- **WebSocket**: ≤100ms message delivery

Use `python3 scripts/test_performance_degradation.py --base-url http://127.0.0.1:8081 --target 0.25`
to check latency (its default port, 8001, is not the backend's).

## Recording a Run
To analyse a run afterwards, record it: `POST /api/v2/capture/start` with a name before it and
`POST /api/v2/capture/stop` after it. The recording holds position, IMU, commands, mission state and
camera frames. `scripts/field_trial_results.py` computes coverage, cross-track error and breaches
from it; the steps are in [`docs/runbooks/field-trials.md`](runbooks/field-trials.md).

## Offline Documentation
Generate offline documentation bundle:
```bash
python3 scripts/generate_docs_bundle.py
# Output: verification_artifacts/docs-bundle/docs-bundle.tar.gz and manifest.json
python3 scripts/generate_docs_bundle.py --check-only    # exit 1: no bundle, over 90 days, or stale documents in it
```

## Emergency Stop Recovery
When an emergency stop is active, all motion is locked out. To clear it:

1) Ensure the area is safe (there is no physical E-stop button; the E-stop is the software path)
2) Clear via API with explicit confirmation flag:

```bash
curl -X POST http://127.0.0.1:8081/api/v2/control/emergency_clear \
  -H "Content-Type: application/json" \
  -d '{"confirmation": true}'
```

The system will return status EMERGENCY_CLEARED.

The same from a shell on the Pi, in `/apps/lawnberry-pi`. Exit status 0 means the running backend
confirmed it; without its answer the command says `NOT STOPPED`:

```bash
.venv/bin/python -m backend.src.cli.safety_commands stop
.venv/bin/python -m backend.src.cli.safety_commands status
.venv/bin/python -m backend.src.cli.safety_commands clear-estop --force
```

`NOT STOPPED` or `STOP NOT CONFIRMED`: write the safe outputs without the backend (levers neutral,
throttle idle, blade and engine-kill relays off). It names every output it could not confirm:

```bash
.venv/bin/python -m backend.src.cli.safe_outputs
```

## Blade Safety Lockout
The constitution (7.0.0, Principle VI) requires blade engagement to be refused unless the motors are authorized, the engine is running, the mower is not in reverse (both levers negative) and the operator attestation has been given; entering reverse or an E-stop disengages the blade. The blade runs while the mower drives forward or pivots. Whether the backend enforces each condition on the mower is checked in `tractor-acceptance-criteria.md` (sections 6 and 9); the engine-running mark needs the INA3221 (not fitted) and `engine_running_voltage` (not set), and the attestation needs its distance (not set), so blade-on is refused today. If a blade command is rejected, check active interlocks and remediate hazards before retrying. Software cannot yet engage the PTO on the machine: no engaging contact is designed (conflict C1, `tractor-platform.md`).

## IMU Calibration
The IMU is the Sense HAT's LSM9DS1 on the Libre Alta, streamed to the Pi (`imu-on-the-alta.md`). Its only calibration is the gyroscope's zero-rate offset, which the Alta's `lawnberry-imu` learns by itself whenever the board is still for a whole one-second window; until then the calibration status is `gyro_offset_unknown` and there is no yaw. After that service starts, keep the mower still for a few seconds, then check that `calibration_status` in /api/v2/sensors/imu/status is `gyro_offset_estimated` (`orientation_health` `healthy` in /api/v2/dashboard/telemetry). The magnetometer is not used, so there is no figure-eight. The mounting orientation is not yet measured (`imu-bno085.md`, "Mounting calibration procedure").
- BNO085 (alternative, not fitted): warm up the system for 2 minutes, then perform figure-eight motions and gentle tilts on all axes
- In simulation (SIM_MODE=1), calibration is bypassed

## GPS Setup
- Receiver: Quectel LC29H-DA via UART; optional non-RTK alternative: Neo-8M via UART
- NTRIP corrections:
  - If the rover already receives corrections directly (configured in u-center), no further changes are needed on the Pi.
  - The deployed Pi uses `rtk-corrections.service`, set in `/etc/default/rtk-ntrip` (`systemd/rtk-rover/README.md`).
  - Only without that bridge, let the backend forward RTCM: `gps_ntrip_enabled: true` in `config/hardware.yaml`, the `NTRIP_*` caster settings in `.env`, then restart the backend.
- Validate GPS health via GET /api/v2/sensors/gps/status and /api/v2/sensors/gps/rtk/diagnostics

## Geofence Definition
Draw boundaries, exclusion zones and mowing zones on the Maps page, or use the map configuration
API. What it refuses, and how far the mower stays from every edge, is in
[`coverage-and-fence.md`](coverage-and-fence.md).

The PUT below **replaces the whole saved map**, every boundary and zone. It is an example with
made-up corners: never send it to a mower that has a map.
```bash
curl -X PUT http://127.0.0.1:8081/api/v2/map/configuration \
  -H "Content-Type: application/json" \
  -d '{"provider":"osm","zones":[{"zone_id":"boundary1","zone_type":"boundary","geometry":{"type":"Polygon","coordinates":[[[-122.4195,37.7750],[-122.4190,37.7750],[-122.4190,37.7745],[-122.4195,37.7745],[-122.4195,37.7750]]]}}]}'
```

## Telemetry Latency Troubleshooting
If dashboard telemetry latency exceeds targets:
- Reduce a client's cadence with WebSocket set_cadence (the hub keeps it at 5 to 10 Hz)
- Check CPU/memory usage
- See also Performance Optimization below

## Performance Optimization
- Prefer Pi 5 for higher telemetry rates (target ≤250ms p95)
- On Pi 4B, reduce background tasks (target ≤350ms p95)
- Use scripts/test_performance_degradation.py to measure and tune

## Documentation Troubleshooting
If documentation bundle generation fails:
- Check scripts/generate_docs_bundle.py output
- Ensure docs/ exists and markdown files are readable
- Re-run: python3 scripts/generate_docs_bundle.py

## Verification Artifacts
Create verification artifacts to record validation evidence:
```bash
curl -X POST http://127.0.0.1:8081/api/v2/verification-artifacts \
  -H "Content-Type: application/json" \
  -d '{"type":"quickstart","location":"./verification_artifacts","summary":"Quickstart passed","linked_requirements":["FR-001","FR-047"],"created_by":"operator"}'
```

## Settings Management
- GET/PUT /api/v2/settings to retrieve/update the active profile
- Version conflicts return HTTP 409; update profile_version and retry
- Branding checksum validation ensures asset integrity

## Branding Assets
Branding assets are validated via checksum in settings. A `branding_checksum` sent to PUT /api/v2/settings must equal the one GET returns; anything else answers 422 BRANDING_ASSET_MISMATCH.

## Constitutional Compliance
Some error responses include remediation metadata:
```json
{
  "error_code": "BRANDING_ASSET_MISMATCH",
  "detail": "Branding checksum does not match the deployed asset",
  "remediation_url": "/docs/installation-setup-guide.md#branding-assets"
}
```

## CI/CD Gating and Quality Checks

### Automated CI Gates

The workflows in `.github/workflows/` (which fail on what: the table in `AGENTS.md`):

| Workflow | Job | Checks |
|---|---|---|
| `lint.yml` | ruff | `ruff check`, `ruff format --check` |
| `sim-tests.yml` | sim (Python 3.11 and 3.12) | the backend suite in SIM_MODE, the panel tests, a `/health` smoke test |
| `webui-build.yml` (PR) | build-ui, pi5panel-e2e | Vitest, the build, Playwright |
| `deps-lock.yml` (PR) | uv-lock-check | `uv.lock` current, banned platform strings |
| `docs-drift.yml` | drift-check | code without docs, `docs/code_structure_overview.md` drift |
| `pr-hygiene.yml` (PR) | guard | deleted workflows; journal and docs with code |
| `todo-policy-check.yml` | check-todos | only `TODO(v3): ... - Issue #N` |
| `hardware-guard.yml` (PR) | manifest-check | pin and address conflicts, `spec/hardware.yaml` entries |
| `config-lint.yml` (PR) | lint | shellcheck, unit files, YAML, `.env` files |
| `secret-scan.yml` | scan | credential-shaped literals in added lines |

`dep-audit.yml` and `codeql.yml` are advisory. There is no latency, export or mypy gate.

### Branch Protection Rules

`main` has no branch protection on GitHub (checked 2026-12-24). If it is turned on:

1. **Require status checks to pass before merging**: the jobs of the workflows above that run on every pull request

2. **Require branches to be up to date before merging**: Enabled

3. **Require linear history**: Recommended

4. **Require signed commits**: Optional but recommended

### Remediating Failed CI Checks

#### Lint/Format Failures
```bash
# Auto-fix linting issues
uvx ruff@0.15.19 check --fix .

# Auto-format code
uvx ruff@0.15.19 format .
```

#### Test Failures
```bash
# Run specific test suite
SIM_MODE=1 uv run pytest tests/contract/ -v
SIM_MODE=1 uv run pytest tests/integration/ -v
SIM_MODE=1 uv run pytest tests/unit/ -v

# Run with detailed output
SIM_MODE=1 uv run pytest tests/contract/test_rest_api_telemetry.py -vv

# Frontend tests
cd frontend && npm test
```

#### Latency and WebSocket Checks (not in CI, against a running backend)
```bash
python3 scripts/test_performance_degradation.py --base-url http://127.0.0.1:8081 --target 0.25

# Prints a few telemetry.power frames from 127.0.0.1:8081
python3 scripts/test_websocket_load.py
```

#### Documentation Drift
```bash
bash scripts/check_docs_drift.sh
python3 scripts/sync_code_structure.py --check --base origin/main   # --fix rewrites the overview
```

#### UI Regression
```bash
# Rebuild frontend
cd frontend
npm ci
npm run build

# Run tests
npm test
```

### Local Pre-Commit Validation

Run the full CI suite locally before pushing:

```bash
# Backend checks
uvx ruff@0.15.19 check .
uvx ruff@0.15.19 format --check .
SIM_MODE=1 uv run pytest -q

# Frontend checks
cd frontend
npm test
npm run build
```

### Emergency Bypass Procedures

⚠️ **Use only in emergency situations**

If CI is blocking a critical hotfix:
1. Document the reason for bypass
2. Create a follow-up issue to address the failure
3. Get approval from maintainer
4. Use admin override to merge
5. Fix the issue immediately after deployment

**DO NOT** bypass CI for:
- Constitutional compliance failures
- Security vulnerabilities
- Performance regressions
- Test failures in affected code paths

## Notes
- All commands and scripts are designed for ARM64 (Ubuntu 24.04, as deployed).
- Avoid adding platform-specific dependencies.
- Some actions are written to the audit log.
- Settings profiles use versioning to prevent concurrent modification conflicts.
- CI gates enforce the standards per FR-013.
