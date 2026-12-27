#!/usr/bin/env bash
# Diagnostic preflight for the 77603 CAD profile: renders every catalogued piece and reports
# ALL failures in one pass. Publishes nothing. PYTHON=... is the interpreter that has the CAD packages.
set -euo pipefail
cd "$(dirname "$0")"
PYTHONPATH="$PWD" exec "${PYTHON:-python3}" hardware/mounts/preflight_77603.py "$@"
