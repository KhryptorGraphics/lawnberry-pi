#!/usr/bin/env bash
# Install the stereo relay on the Alta (run ON the Alta, from a checkout of this repository).
#
#   ./scripts/install_stereo_relay_alta.sh [--upstream URL] [--source ADDR] [--thor ADDR]
#
# Copies stereo_relay/ to /opt/lawnberry-stereo-relay, writes /etc/lawnberry/stereo-relay.json,
# installs the unit and starts it. Refuses to start the service when the link key is absent:
# without it every result would be refused by the Pi. The GPU machine's address (--thor) is
# GPU_HOST_ADDRESS of /etc/lawnberry/site.env (config/site.env.example), else 192.168.1.64.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INSTALL_DIR=/opt/lawnberry-stereo-relay
CONFIG_DIR=/etc/lawnberry
CONFIG_FILE="${CONFIG_DIR}/stereo-relay.json"
KEY_FILE="${CONFIG_DIR}/link.env"
UNIT_SRC="${REPO_ROOT}/systemd/alta-npu/stereo-relay.service"
UNIT_DST=/etc/systemd/system/stereo-relay.service

# The Pi is reached over the direct cable (10.73.56.1 the Pi, 10.73.56.2 this board), the only
# address the Pi takes a result from (config/stereo.yaml result.peer). The Thor is on Wi-Fi.
UPSTREAM="http://10.73.56.1:8081/api/v2/camera/stereo/stream.mjpeg?eye=both&fps=5&quality=45"
SOURCE_ADDRESS="10.73.56.2"
SITE_FILE="${LAWNBERRY_SITE_FILE:-/etc/lawnberry/site.env}"
THOR_ADDRESS=$(sed -n \
  's/^[[:space:]]*GPU_HOST_ADDRESS[[:space:]]*=[[:space:]]*"\{0,1\}\([A-Za-z0-9.-]*\).*/\1/p' \
  "${SITE_FILE}" 2>/dev/null | tail -n 1) || THOR_ADDRESS=
THOR_ADDRESS="${THOR_ADDRESS:-192.168.1.64}"
PI_RESULT="http://10.73.56.1:8081/api/v2/ai/thor/stereo"

while [ $# -gt 0 ]; do
  case "$1" in
    --upstream) UPSTREAM="$2"; shift 2 ;;
    --source) SOURCE_ADDRESS="$2"; shift 2 ;;
    --thor) THOR_ADDRESS="$2"; shift 2 ;;
    --result) PI_RESULT="$2"; shift 2 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if ! grep -qF " ${SOURCE_ADDRESS}/" <<<"$(ip -4 -o addr show 2>/dev/null)"; then
  echo "WARNING: this board does not hold ${SOURCE_ADDRESS} now, so the relay cannot reach the Pi." >&2
  echo "Check the cable, and systemd/controller-link/60-lawnberry-controller-link.alta.yaml." >&2
fi

echo "==> Checking the link key in ${KEY_FILE}"
if ! grep -q '^LAWNBERRY_CONTROLLER_LINK_KEY=' "${KEY_FILE}" 2>/dev/null; then
  echo "REFUSING: ${KEY_FILE} has no LAWNBERRY_CONTROLLER_LINK_KEY line." >&2
  echo "The relay signs results with it; without it every result is refused by the Pi." >&2
  exit 1
fi

echo "==> Installing the package to ${INSTALL_DIR}"
sudo mkdir -p "${INSTALL_DIR}"
sudo rm -rf "${INSTALL_DIR}/stereo_relay"
sudo cp -R "${REPO_ROOT}/stereo_relay" "${INSTALL_DIR}/stereo_relay"
sudo find "${INSTALL_DIR}/stereo_relay" -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true

echo "==> Writing ${CONFIG_FILE}"
sudo mkdir -p "${CONFIG_DIR}"
sudo tee "${CONFIG_FILE}" >/dev/null <<JSON
{
  "upstream_url": "${UPSTREAM}",
  "camera_url": "http://10.73.56.1:8081/api/v2/camera/stream.mjpeg",
  "fallback_quality": 35,
  "listen_host": "0.0.0.0",
  "listen_port": 8090,
  "pi_result_url": "${PI_RESULT}",
  "source_address": "${SOURCE_ADDRESS}",
  "thor_address": "${THOR_ADDRESS}",
  "key_file": "${KEY_FILE}",
  "max_bitrate_mbps": 1.5,
  "upstream_timeout_s": 10,
  "result_timeout_s": 3
}
JSON

echo "==> Installing ${UNIT_DST}"
sudo install -m 0644 "${UNIT_SRC}" "${UNIT_DST}"
sudo systemctl daemon-reload
# The first relay, put on this board by hand on 2026-12-11, holds the port on the HaLow address.
if systemctl cat lawnberry-video-relay.service >/dev/null 2>&1; then
  echo "==> Replacing lawnberry-video-relay: its /stream.mjpeg is served by this relay now"
  sudo systemctl disable --now lawnberry-video-relay.service
fi
sudo systemctl enable stereo-relay
sudo systemctl restart stereo-relay
sleep 1
sudo systemctl --no-pager --lines=5 status stereo-relay || true

echo
echo "==> Health (through the relay's own loopback)"
curl -sS http://127.0.0.1:8090/health || echo "(not answering yet; check journalctl -u stereo-relay)"
echo
echo "The GPU machine (${THOR_ADDRESS}) pulls http://<this board's Wi-Fi address>:8090/stereo.mjpeg"
echo "and posts its results to /detections there; scripts/install_thor_stereo.sh takes this board's"
echo "address from ALTA_ADDRESS of the site file, or --relay. The Pi is on the cable: no route to"
echo "add. See docs/stereo-thor-perception.md."
