# LawnBerry Pi v2 - Operations Guide

This document summarizes common operational procedures and API references relevant to day-to-day use on the deployed Ubuntu 24.04 (64-bit). All examples target Raspberry Pi 5 primarily, with Pi 4B compatibility noted where relevant.

## Services
- Backend API (FastAPI/Uvicorn): port 8081
- Web UI (Vite dev): port 3000 (proxy to /api → /api/v2)
- WebSocket: ws://127.0.0.1:8081/api/v2/ws/telemetry

## TLS/HTTPS Operations

TLS is managed automatically:
- On first setup, nginx is installed and configured with a self-signed certificate.
- If `LB_DOMAIN` and `LETSENCRYPT_EMAIL` are set in `.env`, the system provisions a valid Let’s Encrypt certificate and switches nginx to use it.
- A daily renewal timer validates and renews certificates; on issues or imminent expiry, the system falls back to self-signed to maintain availability.

Useful commands:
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
- POST http://127.0.0.1:8081/api/v2/map/provider-fallback → trigger provider fallback
- GET/POST/DELETE http://127.0.0.1:8081/api/v2/planning/jobs

## Control
- POST http://127.0.0.1:8081/api/v2/tractor/* → mower actuation (levers, throttle, blade, starter, authorize/revoke, emergency-stop/clear-emergency); see `tractor-platform.md`
- POST http://127.0.0.1:8081/api/v2/control/emergency-stop
- POST http://127.0.0.1:8081/api/v2/control/emergency_clear → clear E-stop with confirmation

The bench checks for the stop paths are in `tractor-acceptance-criteria.md` (section 2).

### Removed from the design (D4)
The push-mower control surface is removed by owner decision D4: the `/api/v2/control/drive` and
`/api/v2/control/blade` routes, the `/api/v2/hardware/robohat` status route (RoboHAT drive
controller), and the `/control` page's virtual joystick. `/control` redirects to `/tractor`
(`operator-dashboard.md`).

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

Certificate renewal units:
- `lawnberry-cert-renewal.service` — on-demand renewal/validation + nginx reload + fallback
- `lawnberry-cert-renewal.timer` — runs the renewal daily with randomized delay

## WebSocket Topics
The V2 API provides WebSocket subscriptions for real-time data:
- `telemetry`: Real-time sensor and system telemetry data
- `control`: Control command echoes and lockout status
- `maps`: Map updates and provider status changes
- `ai`: AI processing results and status updates

Connect to ws://127.0.0.1:8081/api/v2/ws/telemetry and send:
```json
{
  "action": "subscribe",
  "topic": "telemetry"
}
```

## Latency Targets
Per constitutional requirements:
- **Pi 5**: API responses ≤250ms (p95)
- **Pi 4B**: API responses ≤350ms (p95)
- **WebSocket**: ≤100ms message delivery

Use `scripts/test_performance_degradation.py` to validate latency compliance.

## Recording a Run
To analyse a run afterwards, record it: `POST /api/v2/capture/start` with a name before it and
`POST /api/v2/capture/stop` after it. The recording holds position, IMU, commands, mission state and
camera frames. `scripts/field_trial_results.py` computes coverage, cross-track error and breaches
from it; the steps are in [`docs/runbooks/field-trials.md`](runbooks/field-trials.md).

## Offline Documentation
Generate offline documentation bundle:
```bash
cd .
python scripts/generate_docs_bundle.py
# Output: verification_artifacts/docs-bundle/lawnberry-docs-{timestamp}.tar.gz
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

## Blade Safety Lockout
The constitution (7.0.0, Principle VI) requires blade engagement to be refused unless the motors are authorized, the engine is running, the mower is not in reverse (both levers negative) and the operator attestation has been given; entering reverse or an E-stop disengages the blade. The blade runs while the mower drives forward or pivots. Whether the backend enforces each condition on the mower is checked in `tractor-acceptance-criteria.md` (sections 6 and 9); the engine-running condition has no sensor yet. If a blade command is rejected, check active interlocks and remediate hazards before retrying. Software cannot yet engage the PTO on the machine: no engaging contact is designed (conflict C1, `tractor-platform.md`).

## IMU Calibration
The IMU on the deployed Pi 5 is the Sense HAT's LSM9DS1 (`imu-bno085.md`, "Sense HAT (LSM9DS1)"). Its only calibration is the gyroscope's zero-rate offset, which the driver learns by itself whenever the board is still for a whole one-second window (about 2 s after start on the bench); until then the calibration status is `gyro_offset_unknown` and there is no yaw. After starting the backend, keep the mower still for a few seconds, then check that `orientation_health` is `healthy` in /api/v2/dashboard/telemetry. The magnetometer is not used, so there is no figure-eight. The mounting orientation is not yet measured (`imu-bno085.md`, "Mounting calibration procedure").
- BNO085 (alternative, not fitted): warm up the system for 2 minutes, then perform figure-eight motions and gentle tilts on all axes
- In simulation (SIM_MODE=1), calibration is bypassed

## GPS Setup
- Receiver: Quectel LC29H-DA via UART; optional non-RTK alternative: Neo-8M via UART
- NTRIP corrections:
  - If the rover already receives corrections directly (configured in u-center), no further changes are needed on the Pi.
  - When letting the Pi forward RTCM data, ensure `gps_ntrip_enabled: true` in `config/hardware.yaml` and update the `.env` file with the required `NTRIP_*` caster settings (host, mountpoint, credentials, serial device).
  - Restart the backend service after modifying `.env` so the connection is re-established.
- Validate GPS health via GET /api/v2/sensors/health and /api/v2/fusion/state

## Geofence Definition
Draw boundaries, exclusion zones and mowing zones on the Maps page, or use the map configuration
API. What it refuses, and how far the mower stays from every edge, is in
[`coverage-and-fence.md`](coverage-and-fence.md):
```bash
curl -X PUT http://127.0.0.1:8081/api/v2/map/configuration \
  -H "Content-Type: application/json" \
  -d '{"provider":"osm","zones":[{"zone_id":"boundary1","zone_type":"boundary","geometry":{"type":"Polygon","coordinates":[[[-122.4195,37.7750],[-122.4190,37.7750],[-122.4190,37.7745],[-122.4195,37.7745],[-122.4195,37.7750]]]}}]}'
```

## Telemetry Latency Troubleshooting
If dashboard telemetry latency exceeds targets:
- Reduce cadence via settings or WebSocket set_cadence
- Check CPU/memory usage; Pi 4B may require lower rates
- See also Performance Optimization below

## Performance Optimization
- Prefer Pi 5 for higher telemetry rates (target ≤250ms p95)
- On Pi 4B, reduce telemetry rate and background tasks (target ≤350ms p95)
- Use scripts/test_performance_degradation.py to measure and tune

## Documentation Troubleshooting
If documentation bundle generation fails:
- Check scripts/generate_docs_bundle.py output
- Ensure docs/ exists and markdown files are readable
- Re-run: python scripts/generate_docs_bundle.py --format tarball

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
Branding assets are validated via checksum in settings. Provide a 64-character SHA-256 string; invalid lengths return error BRANDING_ASSET_MISMATCH.

## Constitutional Compliance
All API endpoints include remediation metadata in error responses:
```json
{
  "detail": "Validation error message",
  "remediation_link": "/docs/troubleshooting#validation-errors"
}
```

## CI/CD Gating and Quality Checks

### Automated CI Gates

The CI pipeline includes the following mandatory quality gates that must pass before merge:

#### 1. Lint and Format
- **Ruff linting**: Enforces Python code style
- **Ruff formatting**: Ensures consistent code formatting
- **Black formatting**: Additional Python formatting validation
- **Mypy type checking**: Strict type checking (currently non-blocking)
- **TODO policy**: Blocks unapproved TODOs (only TODO(v3) allowed)

#### 2. Constitutional Compliance
- **Forbidden packages**: Blocks pycoral/edgetpu (ARM64 compliance)
- **Import scanning**: Detects forbidden imports in source code
- **ARM64 reminder**: Documents platform-specific requirements

#### 3. Test Suite
- **Contract tests**: Validates all V2 API endpoints (tests/contract/)
- **Integration tests**: Validates service coordination (tests/integration/)
- **Unit tests**: Validates core services and stores (tests/unit/)
- **SIM_MODE**: All tests run in simulation mode for CI

#### 4. Telemetry Export
- **Export functionality**: Validates telemetry data export
- **Format validation**: Ensures export formats are valid (JSON/CSV)

#### 5. UI Regression
- **Frontend unit tests**: Validates Vue 3 components and stores
- **Build verification**: Ensures frontend builds without errors
- **Bundle validation**: Checks dist/ artifacts are created

#### 6. Performance Validation
- **Latency testing**: Validates API latency ≤350ms (CI target)
- **Degradation detection**: Alerts on performance regressions
- **Production targets**: ≤250ms (Pi 5), ≤350ms (Pi 4B)

#### 7. Documentation Drift
- **Markdown formatting**: Validates markdown consistency
- **Drift detection**: Prevents uncommitted documentation changes
- **Bundle freshness**: Ensures documentation bundle is up-to-date (<90 days old)

### Branch Protection Rules

Configure the following branch protection rules for the main branch:

1. **Require status checks to pass before merging**:
   - lint-and-format
   - constitutional-compliance
   - test
   - telemetry-export-test
   - ui-regression-test
   - performance-validation
   - contract-test-suite
   - integration-test-suite
   - docs-drift-check

2. **Require branches to be up to date before merging**: Enabled

3. **Require linear history**: Recommended

4. **Require signed commits**: Optional but recommended

### Remediating Failed CI Checks

#### Lint/Format Failures
```bash
# Auto-fix linting issues
ruff check --fix .

# Auto-format code
ruff format .

# Check types
mypy --strict src
```

#### Test Failures
```bash
# Run specific test suite
pytest tests/contract/ -v
pytest tests/integration/ -v
pytest tests/unit/ -v

# Run with detailed output
pytest tests/contract/test_rest_api_telemetry.py -vv

# Frontend tests
cd frontend && npm run test:unit
```

#### Performance Failures
```bash
# Run performance tests locally
python scripts/test_performance_degradation.py --threshold-ms 250

# Check WebSocket performance
python scripts/test_websocket_load.py
```

#### Documentation Drift
```bash
# Format documentation
mdformat docs spec

# Regenerate documentation bundle
python scripts/generate_docs_bundle.py

# Check bundle freshness
python scripts/generate_docs_bundle.py --check-only
```

#### UI Regression
```bash
# Rebuild frontend
cd frontend
npm ci
npm run build

# Run tests
npm run test:unit
```

### Local Pre-Commit Validation

Run the full CI suite locally before pushing:

```bash
# Backend checks
ruff check .
ruff format --check .
SIM_MODE=1 pytest tests/

# Frontend checks
cd frontend
npm run test:unit
npm run build

# Performance validation
python scripts/test_performance_degradation.py --threshold-ms 250

# Documentation validation
python scripts/generate_docs_bundle.py --check-only
```

### CI Performance Metrics

Target CI pipeline execution times:
- **Lint and Format**: <2 minutes
- **Test Suite**: <5 minutes
- **UI Regression**: <3 minutes
- **Performance Validation**: <2 minutes
- **Total Pipeline**: <15 minutes

### Monitoring CI Health

Track CI health metrics:
- **Pass rate**: Target >95%
- **Pipeline duration**: Monitor for degradation
- **Flaky tests**: Investigate and fix intermittent failures
- **Resource usage**: Monitor GitHub Actions minutes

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
- All V2 API endpoints follow constitutional audit logging requirements.
- Settings profiles use versioning to prevent concurrent modification conflicts.
- CI gates enforce constitutional compliance and quality standards per FR-013.
