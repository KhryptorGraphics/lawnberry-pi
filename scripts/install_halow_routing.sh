#!/usr/bin/env bash
# Install the HaLow routing facts on the Pi 5 (run ON the Pi 5, from a checkout, as root).
#
#   sudo ./scripts/install_halow_routing.sh
#
# Writes /etc/default/halow-routing from systemd/halow-pi5/halow-routing.pi5. That one file is
# read by the privileged halow-* scripts AND by lawnberry-backend.service (EnvironmentFile), so
# the access point the link monitor probes (HALOW_PEER_ADDR) is the access point the routing
# ladder uses. Without it the monitor has no peer to probe and the Controllers page reads
# "Not configured" instead of a verdict.
#
# Idempotent and never destructive: an existing file is an operator's file (a re-addressed
# access point, a different channel), so it is kept untouched.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE="${REPO_ROOT}/systemd/halow-pi5/halow-routing.pi5"
TARGET=/etc/default/halow-routing

if [ ! -f "${SOURCE}" ]; then
  echo "REFUSING: ${SOURCE} does not exist (run from a checkout of the repo)." >&2
  exit 1
fi

if [ -e "${TARGET}" ]; then
  echo "kept (already present): ${TARGET}"
  echo "To take the repo's version: sudo rm ${TARGET} && sudo ./scripts/install_halow_routing.sh"
  exit 0
fi

if [ "$(id -u)" -ne 0 ]; then
  echo "REFUSING: run as root (sudo ./scripts/install_halow_routing.sh)." >&2
  exit 1
fi

install -m 0644 "${SOURCE}" "${TARGET}"
echo "installed: ${TARGET}"
echo
echo "Restart the backend to load it:"
echo "  sudo systemctl restart lawnberry-backend"
echo "Then: curl -sS http://127.0.0.1:8081/api/v2/controllers | jq '.halow.links.local | {state, peer_addr}'"
