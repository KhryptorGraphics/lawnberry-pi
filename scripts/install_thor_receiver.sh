#!/usr/bin/env bash
# Install the dataset receiver on the Thor (run ON the Thor, from a checkout).
#
#   ./scripts/install_thor_receiver.sh [--dest DIR] [--port PORT] [--api-key KEY]
#
# Copies thor/dataset_receiver, builds a venv (PyYAML and lz4 are the only dependencies),
# writes config.yaml, installs the unit and starts it. The Pi's uploader
# (backend/src/services/thor_uploader.py) then has somewhere to PUT its chunks:
#
#   THOR_UPLOAD_ENABLED=1
#   THOR_BASE_URL=http://<GPU_HOST_ADDRESS of the site file>:15454
#
# An existing config.yaml is kept, so a re-run does not overwrite an operator's key or
# destination.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET=/home/kp/mower/dataset_receiver
VENV="${TARGET}/.venv"
DEST=/home/kp/mower/incoming
PORT=15454
API_KEY=""
SITE_FILE="${LAWNBERRY_SITE_FILE:-/etc/lawnberry/site.env}"

# The address KEY in the site file, else $2.
site_address() {
  local line value="" pattern='^[^=]*=[[:space:]]*"?([A-Za-z0-9.:-]*)"?[[:space:]]*(#.*)?$'
  line="$({ grep "^[[:space:]]*$1=" "${SITE_FILE}" 2>/dev/null || true; } | tail -n 1)"
  line="${line%$'\r'}"
  if [[ "${line}" =~ ${pattern} ]]; then
    value="${BASH_REMATCH[1]}"
  elif [ -n "${line}" ]; then
    echo "WARNING: ${SITE_FILE}: the line of $1 is not an address: ignored" >&2
  fi
  echo "${value:-$2}"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --dest) DEST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --api-key) API_KEY="$2"; shift 2 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

echo "==> Preparing ${TARGET}"
mkdir -p "${TARGET}" "${DEST}"
rm -rf "${TARGET}/dataset_receiver"
cp -R "${REPO_ROOT}/thor/dataset_receiver" "${TARGET}/dataset_receiver"
find "${TARGET}/dataset_receiver" -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true

if [ -f "${TARGET}/config.yaml" ]; then
  echo "==> Keeping the existing ${TARGET}/config.yaml"
else
  echo "==> Writing ${TARGET}/config.yaml"
  cat > "${TARGET}/config.yaml" <<EOF
# Read by systemd/thor-dataset-receiver.service (python -m dataset_receiver --config this).
listen_host: 0.0.0.0
listen_port: ${PORT}
dest_dir: ${DEST}
# A recorded session is a few hundred MB; this is a runaway guard, not a quota.
max_bytes: 4294967296
EOF
  if [ -n "${API_KEY}" ]; then
    printf 'api_key: %s\n' "${API_KEY}" >> "${TARGET}/config.yaml"
  fi
fi

echo "==> Creating the venv at ${VENV}"
# uv where it is there: Ubuntu's python3 makes no venv without the python3-venv package. Also where
# uv's own installer puts it: a shell over ssh often lacks that folder.
UV="$(command -v uv || command -v "${HOME:-}/.local/bin/uv" || true)"
if [ -n "${UV}" ]; then
  [ -x "${VENV}/bin/python" ] || "${UV}" venv --quiet --python 3.12 "${VENV}"
  "${UV}" pip install --quiet --python "${VENV}/bin/python" pyyaml lz4
else
  python3 -m venv "${VENV}"
  "${VENV}/bin/python" -m pip install --quiet --upgrade pip
  "${VENV}/bin/python" -m pip install --quiet pyyaml lz4
fi

echo "==> Installing /etc/systemd/system/thor-dataset-receiver.service"
sudo install -m 0644 "${REPO_ROOT}/systemd/thor-dataset-receiver.service" \
  /etc/systemd/system/thor-dataset-receiver.service
sudo systemctl daemon-reload
sudo systemctl enable thor-dataset-receiver
sudo systemctl restart thor-dataset-receiver    # also when an older one is running
sleep 1
sudo systemctl --no-pager --lines=8 status thor-dataset-receiver || true

echo
echo "Check: curl -sS http://127.0.0.1:${PORT}/health"
echo "Then on the Pi, set in .env:"
echo "  THOR_UPLOAD_ENABLED=1"
echo "  THOR_BASE_URL=http://$(site_address GPU_HOST_ADDRESS 192.168.1.64):${PORT}"
