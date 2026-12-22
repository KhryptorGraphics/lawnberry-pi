# Production Readiness & On-Device Validation Checklist

This checklist covers validating the production-readiness work (security fixes,
new `/api/v2` endpoints, real ACME/EKF/camera-AI/jobs) on the actual Raspberry Pi
5 + Hailo 8L hardware. Everything in CI runs under `SIM_MODE=1`; the items below
are the things that can only be confirmed on-device.

> Convention: `[ ]` = to verify on-device. Run from `/apps/lawnberry-pi`.

## 1. Dependencies (aarch64)

- [ ] `uv sync --frozen --all-extras` resolves and installs on the Pi (Linux aarch64).
- [ ] New deps land cleanly: `google-auth`, `cryptography`, `pyasn1*` (all pure-python or
      have aarch64 wheels). Confirm: `uv run python -c "import google.oauth2.id_token, cryptography; print('ok')"`.
- [ ] `certbot` is installed (`which certbot`) — required by the ACME service.

## 2. Service bring-up

- [ ] systemd units start: `systemctl status lawnberry-backend lawnberry-frontend lawnberry-camera lawnberry-sensors`.
- [ ] Backend runs with `SIM_MODE=0` (set in `lawnberry-backend.service`).
- [ ] `curl -fsS http://127.0.0.1:8081/health` returns `status: healthy` with
      `message_bus / drivers / persistence / safety` all healthy on real hardware.

## 3. Security / auth

Authentication is a switch, `OPERATOR_AUTH_REQUIRED`, and the checks depend on its value, so read
the value in force first. The shipped `systemd/lawnberry-backend.service` sets
`OPERATOR_AUTH_REQUIRED=0` (owner ruling R3, 2026-12-04: authentication off). A line in the
`EnvironmentFile` (`/apps/lawnberry-pi/.env`) overrides the unit's `Environment=`, so check both.

- [ ] Record the value in force: `systemctl show lawnberry-backend -p Environment` and
      `grep OPERATOR_AUTH_REQUIRED /apps/lawnberry-pi/.env`. Do not assume it from this page.
- [ ] The operator credential is set (`LAWN_BERRY_OPERATOR_CREDENTIAL`, never printed) and
      `POST /api/v2/auth/login` issues a bearer token for `{"username": "admin", "password":
      "<the credential>"}` or `{"credential": "<the credential>"}`. **The literal pair
      `admin` / `admin` is no longer a login** (PR #27): it answers 401 unless the credential
      itself is `admin`, and any other username answers 401. Try `admin` / `admin` once with
      `SIM_MODE=0` and record the 401.
- [ ] Login rate-limit + lockout: repeated failed logins return `429` + `Retry-After`.
- [ ] **If `OPERATOR_AUTH_REQUIRED=1`:** `PUT /api/v2/settings`, `PUT /api/v2/map/configuration`,
      `POST /api/v2/planning/jobs`, AI export and `verification-artifacts` reject unauthenticated
      writes (401) and accept an authenticated one; WebSocket topics
      (`/api/v2/ws/telemetry|control|settings|notifications`) reject a handshake without a bearer
      token (401) and accept one with it (101); Google OAuth (if enabled) rejects a tampered
      `id_token` (fail-closed) and login does NOT fall back to a default identity.
- [ ] **If `OPERATOR_AUTH_REQUIRED=0` (the shipped state):** the same writes are accepted without a
      token **by design**, and so are control and the blade for anyone who can reach the mower's
      network (the consequence the owner accepted in R3). Record that observed state (one
      unauthenticated `PUT /api/v2/settings` accepted), confirm the network is the LAN only, and do
      not mark the 401 checks above as passed: they do not apply.

## 4. Hardware control paths (genuinely unvalidated off-device)

- [ ] **Mower actuation**: a lever command through `POST /api/v2/tractor/*` moves the lever servos
      on the mower and is rejected unless authorized (see `tractor-platform.md`; acceptance criteria
      are not yet written, and nothing has been validated on the mower).
- [ ] **Blade**: software blade on/off is the owner's requirement, but no engaging contact is
      designed (conflict C1, `tractor-platform.md`); there is nothing to validate until it is.
- [ ] **E-stop**: `POST /api/v2/tractor/emergency-stop` disengages the blade, returns both levers to
      neutral and idles the throttle with the engine left running.
- [ ] The earlier push-mower paths (RoboHAT serial, `POST /api/v2/control/drive|blade`) are legacy and
      scheduled for deletion; they are not validated.

## 5. Sensors → fusion (EKF)

- [ ] GPS/RTK + IMU feed the SensorManager; `GET /api/v2/fusion/state` shows the EKF
      converging: `uncertainty.position_std_m` shrinks with RTK fix and `quality` reaches
      `good`; heading tracks the IMU.
- [ ] Drive a known straight line and confirm fused `position.x/y` advances along the heading.

## 6. Camera AI (Hailo)

- [ ] `lawnberry-camera.service` owns the camera; backend consumes via IPC (per constitution).
- [ ] With a YOLO26 HEF behind `data/hailo/detector.hef` (plus its sidecar spec),
      `scripts/pi_detector_ctl.py status` reports `state: active`, `hardware_available: true`,
      and frames carry `ai_annotations[*].source == "hardware"` with decoded `objects`.
      Verify against a known object in view.
- [ ] Inference latency (`processing_time_ms`) is within budget (Hailo 8L ~5–20 ms).

## 7. ACME / TLS (needs a real domain + DNS)

- [ ] **Staging first** (`ACME_STAGING=1`): `python -m backend.src.cli.acme_renew --domain <d> --dry-run`
      validates the HTTP-01 flow; then a real staging issuance writes
      `<ACME_LE_DIR>/live/<domain>/fullchain.pem`.
- [ ] Promote to production (`ACME_STAGING=0`), issue, and confirm nginx serves HTTPS.
- [ ] `lawnberry-acme-renew.timer` runs and `acme_renew` renews certs within the 30-day window.

## 8. Autonomous control & jobs

Direct autonomous control API (auth-gated writes; status is open):

- [ ] With a boundary drawn, `POST /api/v2/navigation/start` (optionally `{"zones":[...]}`)
      returns `{status:"started", mode:"autonomous", mission_id, waypoint_count>0}` and the
      mower begins driving the coverage path.
- [ ] `GET /api/v2/navigation/status` reflects `mode`/`active`/`completion_percentage` as the
      run progresses.
- [ ] `POST /api/v2/navigation/pause` halts motion (mode `paused`); `/resume` continues;
      `/stop` aborts and returns to `idle`.
- [ ] `POST /api/v2/control/mode {"mode":"autonomous"|"idle"|"manual"}` starts/stops a run.
- [ ] **E-stop during an autonomous run** aborts the mission cleanly and the status returns to idle.

Planning jobs (a saved job = an autonomous run over its zones):

- [ ] Create a boundary + exclusion in the map UI, then a scheduled mow job over those zones.
- [ ] `POST /api/v2/planning/jobs/{id}/start` dispatches a real mission (coverage waypoints from
      the zones, avoiding exclusions); `/pause`, `/resume`, `/cancel` drive the run; job
      `status` updates accordingly.

## 9. Frontend integration

- [ ] `npm run build` artifact served by `lawnberry-frontend`; dashboard loads.
- [ ] **With `OPERATOR_AUTH_REQUIRED=1` only:** login issues a usable bearer token (the
      sanitization exemption is in place) that the API client attaches; protected writes succeed
      authenticated and 401 without. With it `0` (the shipped state) there is no login gate: the
      dashboard runs without one, `/login` is still routed but nothing requires it.
- [ ] **Telemetry WebSocket from a non-loopback origin**: `/api/v2/ws/telemetry` upgrades (101).
      With `OPERATOR_AUTH_REQUIRED=1` the client appends `?access_token=` and it authenticates.
- [ ] The Tractor page (`/tractor`, nav label "Control") drives the levers and throttle by hand
      and shows the interlock list. There is no joystick page: the push-mower `/control` page is
      deleted and `/control` redirects to `/tractor` (owner decision D4). With auth required, the
      manual-unlock session is created first; with it off, that step is bypassed. Planning
      "Quick Mow" / job Start triggers an autonomous run and progress is visible.
- [ ] Map planner reads/writes `/api/v2/map/configuration`; settings, weather, planning, and
      telemetry views populate from the live backend (no console 404s/shape errors).

## 10. Endurance & rollback

- [ ] HIL suite on-device: `RUN_PLACEHOLDER_INTEGRATION=1 SIM_MODE=0 pytest tests/hil`.
- [ ] Soak: `pytest tests/soak` (long-running) — telemetry stable, no leaks.
- [ ] Telemetry performance budgets on the Pi: `RUN_PERF_TESTS=1 pytest tests/integration/test_telemetry_perf.py`.
- [ ] Rollback path verified: `systemctl` stop/disable, restore previous release, restart.

## Known follow-ups (tracked, not blockers)

- Camera-AI: class map / thresholds may need tuning for the deployed model.
- ACME: production issuance is an ops cutover (requires the real domain/DNS to be live).
