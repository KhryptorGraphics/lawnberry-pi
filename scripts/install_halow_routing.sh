#!/usr/bin/env bash
# Install the HaLow routing facts on the Pi 5 (run ON the Pi 5, from a checkout, as root).
#
#   sudo ./scripts/install_halow_routing.sh
#
# Writes /etc/default/halow-routing from systemd/halow-pi5/halow-routing.pi5. That one file is
# read by the privileged halow-* scripts AND by lawnberry-backend.service (EnvironmentFile), so
# the access point the link monitor probes (HALOW_PEER_ADDR) is the access point the routing
# ladder uses. Without it the monitor has no peer to probe and the Controllers page reads
# "Not configured" instead of a verdict. At another property the address is the one in
# PI_ACCESS_POINT of /etc/lawnberry/site.env (config/site.env.example), in place of the repo
# file's.
#
# Idempotent and never destructive: an existing file is an operator's file (a re-addressed
# access point, a different channel), so it is kept untouched.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE="${REPO_ROOT}/systemd/halow-pi5/halow-routing.pi5"
# HALOW_ROUTING_FILE: another target (tests), as for the halow-* scripts.
TARGET="${HALOW_ROUTING_FILE:-/etc/default/halow-routing}"
SITE_FILE="${LAWNBERRY_SITE_FILE:-/etc/lawnberry/site.env}"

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

# PI_ACCESS_POINT="name,address,SSID": the address in the middle.
access_point=$(sed -n 's/^[[:space:]]*PI_ACCESS_POINT[[:space:]]*=[[:space:]]*"\{0,1\}\([^"#]*\).*/\1/p' \
  "${SITE_FILE}" 2>/dev/null | tail -n 1) || access_point=
peer=
if [ -n "${access_point//[[:space:]]/}" ]; then
  peer=$(printf '%s\n' "${access_point}" |
    awk -F, 'NF == 3 { gsub(/[[:space:]]/, "", $2); print $2 }')
  if ! [[ "${peer}" =~ ^[A-Za-z0-9][A-Za-z0-9.-]*$ ]]; then
    echo "REFUSING: PI_ACCESS_POINT in ${SITE_FILE} is not \"name,address,SSID\"." >&2
    exit 1
  fi
fi

install -m 0644 "${SOURCE}" "${TARGET}"
[ -z "${peer}" ] || sed -i "s/^HALOW_PEER_ADDR=.*/HALOW_PEER_ADDR=${peer}/" "${TARGET}"
echo "installed: ${TARGET} ($(grep '^HALOW_PEER_ADDR=' "${TARGET}"))"
echo
echo "Restart the backend to load it:"
echo "  sudo systemctl restart lawnberry-backend"
echo "Then: curl -sS http://127.0.0.1:8081/api/v2/controllers | jq '.halow.links.local | {state, peer_addr}'"
