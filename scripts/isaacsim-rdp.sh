#!/usr/bin/env bash
# Launch the Isaac Sim desktop app inside the caller's xrdp session on the V100 server
# (never the physical console). Headless jobs use scripts/isaacsim-headless.sh. The Thor has a
# desktop of its own; there the app is `isaacsim` in the folder `python3 -m gpu_host env isaac`
# names, with the two variables scripts/isaacsim-headless.sh sets for it.
#
#   python3 -m gpu_host run synthetic-pictures -- scripts/isaacsim-rdp.sh [isaac-sim.sh args...]
#
# The first part waits for the card, which is shared; this script does not ask for it.
# ISAACSIM_GPU / ISAACSIM_IMAGE / ISAACSIM_CACHE / LB_DATA: as in scripts/isaacsim-headless.sh.
# rtxRequired=false is passed because the V100 has no ray tracing cores and is skipped without it.
set -euo pipefail

[[ $(python3 -m gpu_host track) == v100 ]] || { echo "[isaacsim-rdp] only on the V100 server" >&2; exit 1; }
IMAGE="${ISAACSIM_IMAGE:-nvcr.io/nvidia/isaac-sim:6.2.0}"
GPU="${ISAACSIM_GPU:-0}"
DATA="${LB_DATA:-$(python3 -m gpu_host data)}"
CACHE="${ISAACSIM_CACHE:-$(dirname "$DATA")/cache/isaacsim}"

# This user's xrdp display: xorgxrdp (`Xorg :N ... -config xrdp/xorg.conf`) or the
# Xvnc backend sesman starts (`Xvnc :N ... -rfbauth .../sesman_passwd-...`).
rdp_display() {
  pgrep -u "$(id -u)" -a 'Xorg|Xvnc' | awk '/xrdp\/xorg.conf|sesman_passwd/ { for (i = 1; i <= NF; i++) if ($i ~ /^:[0-9]+$/) { print $i; exit } }'
}

DISPLAY_RDP="$(rdp_display)"
if [[ -z "$DISPLAY_RDP" ]]; then
  echo "[isaacsim-rdp] no xrdp session for $(id -un); connect with an RDP client first" >&2
  exit 1
fi
XAUTH="${XAUTHORITY:-$HOME/.Xauthority}"
# Export this display's cookie with a wildcard host family: the container has another host name.
mkdir -p "$HOME/.cache"
XAUTH_CONTAINER="$HOME/.cache/isaacsim-xauth-${DISPLAY_RDP#:}"
rm -f "$XAUTH_CONTAINER"
touch "$XAUTH_CONTAINER"
xauth -f "$XAUTH" nlist "$DISPLAY_RDP" | sed -e 's/^..../ffff/' | xauth -f "$XAUTH_CONTAINER" nmerge -
mkdir -p "$CACHE"/{kit,home}

echo "[isaacsim-rdp] DISPLAY=$DISPLAY_RDP gpu=$GPU image=$IMAGE"
# GPU passthrough. `--runtime=nvidia` is the classic path; a host whose Docker runs in CDI
# mode rejects it with "AMD CDI spec not found" even when the runtime is registered in
# daemon.json (measured on the V100 server, 2026-12-10), and there the CDI device
# syntax is what actually reaches the GPU. ISAACSIM_GPU_ARGS overrides the whole choice.
if [[ -n "${ISAACSIM_GPU_ARGS:-}" ]]; then
  read -r -a GPU_ARGS <<< "$ISAACSIM_GPU_ARGS"
elif [[ -e /var/run/cdi/nvidia.yaml || -e /etc/cdi/nvidia.yaml ]]; then
  GPU_ARGS=(--device "nvidia.com/gpu=$GPU")
else
  GPU_ARGS=(--runtime=nvidia --gpus "\"device=$GPU\"")
fi

# As you, so that it can write to your folders; group 1234 owns the program in the image, and
# nobody else may start it.
exec docker run --rm --init "${GPU_ARGS[@]}" --network host \
  --user "$(id -u):$(id -g)" --group-add 1234 \
  -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e HOME=/home/isaac \
  -e DISPLAY="$DISPLAY_RDP" -e XAUTHORITY=/tmp/.Xauthority \
  -v /tmp/.X11-unix:/tmp/.X11-unix:ro -v "$XAUTH_CONTAINER":/tmp/.Xauthority:ro \
  -v "$CACHE/home":/home/isaac \
  -v "$CACHE/kit":/isaac-sim/kit/cache \
  -v "$DATA":/data \
  -v "$PWD":/workspace \
  --entrypoint /isaac-sim/isaac-sim.sh \
  "$IMAGE" --/renderer/gpuEnumeration/rtxRequired=false "$@"
