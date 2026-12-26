#!/usr/bin/env bash
# Run scripts/stop_time_bench.py on the Pi 5, from a copy of this checkout in a folder under /tmp.
#
#   scripts/stop_time_bench_on_the_pi.sh                             # about 30 minutes
#   scripts/stop_time_bench_on_the_pi.sh --minutes 1 --runs 5        # every option of the bench
#   PI=kp@10.73.56.1 scripts/stop_time_bench_on_the_pi.sh
#
# What it touches on the Pi: that folder, which it removes at the end, and up to one CPU core. The
# backend it starts is simulated and listens on a free port of the loopback. It reads the installed
# Python environment and changes nothing there: no service, no data, no camera, no bus, no pin.
# It needs no root. It refuses while the mower is authorised, because it takes CPU time.
# The Pi is PI_ADDRESS of /etc/lawnberry/site.env (config/site.env.example), else 192.168.1.60.
set -euo pipefail

site_file="${LAWNBERRY_SITE_FILE:-/etc/lawnberry/site.env}"
pi_address=$(sed -n 's/^[[:space:]]*PI_ADDRESS[[:space:]]*=[[:space:]]*"\{0,1\}\([A-Za-z0-9.-]*\).*/\1/p' \
    "$site_file" 2>/dev/null | tail -n 1) || pi_address=
PI="${PI:-kp@${pi_address:-192.168.1.60}}"
PYTHON="${PI_PYTHON:-/apps/lawnberry-pi/.venv/bin/python}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# shellcheck disable=SC2029  # the values are meant to be filled in here
tar -cz --exclude=__pycache__ --exclude=secrets.json --exclude='*.local.yaml' \
    backend yard_perception config docs scripts/stop_time_bench.py \
    tests/unit/pca9685_chip.py tests/unit/gpio_chip.py tests/integration/outputs_rig.py |
    ssh -o ServerAliveInterval=15 "$PI" "
        set -eu
        if curl -s -m 5 http://127.0.0.1:8081/api/v2/tractor/state | grep -q '\"authorized\": *true'; then
            echo 'REFUSING: the mower is authorised.' >&2; exit 1
        fi
        copy=\$(mktemp -d /tmp/lawnberry-bench-code-XXXXXX)
        trap 'rm -rf \"\$copy\"' EXIT
        tar -xz -C \"\$copy\"
        cd \"\$copy\"
        env -u LD_LIBRARY_PATH PYTHONDONTWRITEBYTECODE=1 \
            '$PYTHON' scripts/stop_time_bench.py ${*@Q} </dev/null
    "
