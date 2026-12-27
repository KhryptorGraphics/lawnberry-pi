#!/usr/bin/env bash
# Run an Isaac Sim Python script without a window, on either GPU machine, from the repository root:
#
#   python3 -m gpu_host run synthetic-pictures -- scripts/isaacsim-headless.sh \
#     workshop/isaac_sdg.py --assets workshop/sdg_assets.json --out /data/sdg/v1
#
# The first part waits for the card, which is shared; this script does not ask for it.
# The V100 server runs NVIDIA's container, the Thor the same version from its package index
# (python3 -m gpu_host install isaac, on both). /data is the data folder
# (python3 -m gpu_host data): mounted there in the container, LB_DATA for the script on the Thor.
#
# LB_DATA         another data folder
# For the container:
# ISAACSIM_IMAGE  default nvcr.io/nvidia/isaac-sim:6.2.0
# ISAACSIM_GPU    nvidia-smi index of the card, default 0
# ISAACSIM_CACHE  its shader and asset caches, default cache/isaacsim beside the data folder
# See docs/gpu-machines.md.
set -euo pipefail

SCRIPT="${1:?usage: $0 script.py [args...]}"; shift
TRACK="$(python3 -m gpu_host track)"
DATA="${LB_DATA:-$(python3 -m gpu_host data)}"

if [[ $TRACK == thor ]]; then
  PYTHON="$(python3 -m gpu_host env isaac)/bin/python"
  [[ -x $PYTHON ]] || { echo "Isaac Sim is not installed: python3 -m gpu_host install isaac" >&2; exit 1; }
  # The arm64 build does not start unless this library is loaded before it.
  exec env LB_DATA="$DATA" PYTHONPATH="$PWD" OMNI_KIT_ACCEPT_EULA=YES \
    LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1 "$PYTHON" "$SCRIPT" "$@"
fi

IMAGE="${ISAACSIM_IMAGE:-nvcr.io/nvidia/isaac-sim:6.2.0}"
GPU="${ISAACSIM_GPU:-0}"
CACHE="${ISAACSIM_CACHE:-$(dirname "$DATA")/cache/isaacsim}"
mkdir -p "$CACHE"/{kit,home}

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
exec docker run --rm --init "${GPU_ARGS[@]}" \
  --user "$(id -u):$(id -g)" --group-add 1234 \
  -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e PYTHONPATH=/workspace -e HOME=/home/isaac \
  -v "$CACHE/home":/home/isaac \
  -v "$CACHE/kit":/isaac-sim/kit/cache \
  -v "$DATA":/data \
  -v "$PWD":/workspace -w /workspace \
  --entrypoint /isaac-sim/python.sh \
  "$IMAGE" "$SCRIPT" "$@"
