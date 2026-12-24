# Testing Guide (ARM64/Ubuntu 24.04, as deployed)

This project prioritizes TDD and ARM64 compatibility. Below are the common workflows to run tests locally on a Raspberry Pi.

## 1) Python backend tests

Use a checkout of your own, never `/apps/lawnberry-pi`: its `.venv` runs the services, and tests
write `data/` where they run.

```bash
uv sync --frozen --all-extras --dev     # what CI runs
# without uv: python3 -m venv .venv && .venv/bin/pip install -e .
```

Run the full test suite:

```bash
SIM_MODE=1 uv run pytest -q             # without uv: SIM_MODE=1 .venv/bin/pytest -q
```

- Contract tests validate the FastAPI REST + WebSocket API.
- Integration tests include backups/migration and more.
- Gated tests are skipped by default: `RUN_PERF_TESTS=1`, `RUN_HW_TESTS=1`, `RUN_8H_SOAK=1`.

## 2) Frontend tests and lint (optional)

From `frontend/`:

```bash
npm ci
npm run lint      # eslint --fix: it edits files
npm run test
npm run build
```

All frontend dependencies are compatible with ARM64.

## 3) Frontend end-to-end tests (Playwright)

From `frontend/`. The specs mock the backend (`tests/e2e/utils/mock-backend.ts`)
and Playwright serves the built frontend itself, so no API server is needed:

```bash
npx playwright install chromium   # first run only
npm run test:e2e                  # builds, then runs
```

`playwright.config.ts` serves `dist/` via `npm run preview`, so a build must
exist first — `npm run test:e2e` does both. Bare `npx playwright test` only
works if `frontend/dist/` is already current.

The `webui-build` workflow runs these on **pull requests only** — it never runs
on `main`. A spec that goes stale after a UI change therefore stays green on the
default branch and only turns red on the next PR, whoever opens it. If
`build-ui` fails on a PR that doesn't touch the frontend, check whether the
failure predates the branch (`git switch --detach origin/main` and re-run)
before assuming the PR caused it.

On aarch64 workstations the pinned Chromium may fail to install. If
`npx playwright test` reports a missing executable or `Old Headless mode has
been removed`, point it at a working headless shell for the run:

```bash
# Resolve the glob first -- a bare wildcard on an assignment RHS is NOT
# pathname-expanded by bash, so LB_CHROME_PATH would keep the literal '*'.
export LB_CHROME_PATH=$(ls -d ~/.cache/ms-playwright/chromium_headless_shell-*/chrome-linux/headless_shell | head -1)
npm run build          # not `npm run test:e2e` -- that re-runs the install
npx playwright test    # step that hangs on this platform
```

(CI is unaffected — it uses the official Playwright container.)

## 4) Docs drift guard

CI will fail if code changes without corresponding documentation or journal updates. You can run the check locally:

```bash
bash scripts/check_docs_drift.sh
```

Update one of the following to satisfy the guard:
- `docs/**`
- `spec/**`
- `README.md`
- `.specify/memory/AGENT_JOURNAL.md`

## 5) On-device hardware testing (RPi)

Call the hardware self-test on the running backend; do not start a second one beside it:

```bash
curl http://localhost:8081/api/v2/system/selftest | jq
```

It opens no serial port (the GPS part is what the running backend's own reader has) and reads one byte
from each I2C device where `config/hardware.yaml` puts it, so it can run at any time.

The hardware self-test integration test (from a copy of the checkout; it probes the hardware):

```bash
RUN_HW_TESTS=1 /apps/lawnberry-pi/.venv/bin/pytest -q tests/integration/test_hardware_selftest.py
```

Notes:
- The self-test is safe on systems without hardware: it catches missing devices and returns a report.
- For I2C/serial access, ensure the user is in groups `i2c` and `dialout`.

## 6) Troubleshooting

- Ensure you’re on 64-bit Ubuntu 24.04 (the deployed OS).
- Avoid non-ARM64 dependencies. If needed, propose a Pi-compatible alternative first.
