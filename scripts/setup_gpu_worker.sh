#!/usr/bin/env bash
# Prepare a second GPU host (RTX 5080 under WSL2) to train the yard detector.
#
# The 5080 is Blackwell, compute capability 12.0. Wheels built for cu121/cu124 carry no kernels
# for it and fail at the first convolution, so torch comes from the cu128 index and the script
# proves the kernel actually runs before declaring success. Nothing here is assumed: every step
# prints what it measured.
#
#   scripts/setup_gpu_worker.sh [--venv DIR] [--python PYTHON]
#
# Run it on the worker, not here. It installs only into the venv it creates.
set -euo pipefail

VENV="${HOME}/yard-env"
PY="${PYTHON:-python3}"

while [ $# -gt 0 ]; do
    case "$1" in
        --venv) VENV="$2"; shift 2 ;;
        --python) PY="$2"; shift 2 ;;
        -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

echo "== host =="
uname -srm
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
else
    echo "nvidia-smi missing: WSL needs the Windows driver's CUDA support; stop here" >&2
    exit 1
fi

echo "== python =="
"$PY" -V

echo "== venv =="
"$PY" -m venv "$VENV"
# shellcheck disable=SC1091
. "$VENV/bin/activate"
python -m pip install --quiet --upgrade pip wheel

echo "== torch (cu128: Blackwell sm_120 has no kernels in older wheels) =="
pip install --quiet torch torchvision --index-url https://download.pytorch.org/whl/cu128

echo "== the kernel proof (a wheel without sm_120 fails right here) =="
python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available to torch")
name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
a = torch.randn(512, 512, device="cuda")
b = a @ a
torch.cuda.synchronize()
print(f"gpu={name} capability={cap[0]}.{cap[1]} matmul_sum={float(b.sum()):.1f}")
if cap[0] < 12 and "5080" in name:
    raise SystemExit("capability below 12 on a 5080: wrong wheel")
PY

echo "== training deps =="
pip install --quiet ultralytics pillow pyyaml numpy

echo "== ready =="
python -c "import ultralytics, torch; print('ultralytics', ultralytics.__version__, '| torch', torch.__version__)"
echo "activate with: source $VENV/bin/activate"
