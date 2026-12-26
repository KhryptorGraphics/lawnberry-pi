#!/usr/bin/env bash
# W5: compile a trained YOLO26 ONNX to a Hailo-8L HEF with DFC 3.34 + model zoo v2.19.1.
# The size (yolo26s, yolo26m) is read from the ONNX and picks the zoo network and model script.
# Runs on the V100 server (the compiler is x86_64 only); deploying to the Pi and on-device eval are separate
# (scripts/eval_detector.py --backend hef, scripts/pi_detector_ctl.py).
#
#   scripts/hailo_compile.sh --tag smoke [--calib DIR] [--gpu N] [--opt-level N] [--hw-arch A]
#                            [--dry-run]
#     --calib      calibration images, at least 1024 (the zoo alls calibset_size; the zoo reads
#                  only the first 1024 files in sorted order); default SDG v1. Build a folder from
#                  several datasets with `python -m workshop.make_calib`: its calib_manifest.json
#                  is checked here (files on disk = manifest, every source in the first 1024)
#     --gpu        CUDA_VISIBLE_DEVICES under PCI_BUS_ID order; default "" (CPU). Level 2 on a
#                  graphics card brought no proven gain over level 1 (2026-12-23;
#                  docs/autonomy-toolchain-matrix.md, "Converting on a graphics card"). The
#                  server's card is shared: start it as
#                  python3 -m gpu_host run hailo-tuning -- scripts/hailo_compile.sh --gpu 0 ...
#     --opt-level  optimizer level without adaround, default 1 (yolo26m on that server's CPU:
#                  4 h 35 min); "" keeps the zoo alls (optimization_level=4 + adaround, 116
#                  adaround blocks ~= days on one P100). The derived script is
#                  $WORK/<network>.alls and is recorded in the sidecar. Levels 2-4 train and need
#                  a GPU to finish in reasonable time
#     --hw-arch    DFC target architecture, default hailo8l: the Pi's module identifies as
#                  HAILO8L (HM21LB1C2LAE); a hailo8 HEF does not load on it
#
# Inputs: $LB/data/models/yolo26s_<tag>/weights/best.onnx (the trainer's directory name, whatever
# the size; ONNX=FILE overrides it), exported end2end by
# `python -m workshop.export_detector onnx --tag <tag>` (the zoo yolo26 parser ends
# at the six one2one head convs). Outputs:
#   $LB/data/hailo/compiled/<network>_<tag>.hef  + .json sidecar (lawnberry-detector/1)
#   $LB/data/hailo/work/<tag>/{compile.log,<network>.har,<network>.hef}
# DFC_ENV=DIR uses an installed compiler environment instead of $LB/env-dfc.
# HAILO_WORK=DIR puts the working folder at DIR/<tag>. From level 1 up the optimizer caches layer
# outputs in it (yolo26m: up to 74 GB) and keeps its disk busy for as long as it runs: use memory
# (/dev/shm) where there is enough, or a disk that nothing else depends on.
#
# Zoo facts (v2.19.1): results land in the working dir (results_dir=./); --classes is
# ignored for yolo26 (no on-chip NMS) and there is no performance alls for it.
set -euo pipefail

TAG=""
CALIB=""
GPU=""
OPT_LEVEL="1"
DRY=0
HW_ARCH="hailo8l"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --tag) TAG="$2"; shift 2 ;;
    --calib) CALIB="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --opt-level) OPT_LEVEL="$2"; shift 2 ;;
    --hw-arch) HW_ARCH="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
[[ -n $TAG ]] || { echo "usage: $0 --tag T [--calib DIR] [--gpu N] [--opt-level N] [--hw-arch A] [--dry-run]" >&2; exit 2; }
[[ $HW_ARCH =~ ^hailo(8|8l|8r|10h|15h|15l)$ ]] || { echo "--hw-arch: unknown DFC architecture $HW_ARCH" >&2; exit 2; }
[[ -z $OPT_LEVEL || $OPT_LEVEL =~ ^[0-4]$ ]] || { echo "--opt-level must be 0-4" >&2; exit 2; }
# The server's card is shared: only a run that gpu_host gave it to may use it.
[[ -z $GPU || ${LB_GPU_PART:-} == hailo-tuning ]] || { echo "--gpu $GPU: the card is not ours; start this as: python3 -m gpu_host run hailo-tuning -- $0 ..." >&2; exit 2; }

REPO="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
LB="${LB:-$HOME/nvme2/lawnberrypiserver}"
WHEEL="$HOME/Downloads/hailo_dataflow_compiler-3.34.0-py3-none-linux_x86_64.whl"
WHEEL_SHA256=f539ebb5997149ec68ca443a547196a03d28c624fbb072fdcd22a7d37fad9fb1
ONNX="${ONNX:-$LB/data/models/yolo26s_$TAG/weights/best.onnx}"
CALIB="${CALIB:-$LB/data/sdg/v1/images}"
WORK="${HAILO_WORK:-$LB/data/hailo/work}/$TAG"
ENV="${DFC_ENV:-$LB/env-dfc}"
ZOO="$LB/hailo_model_zoo"
CONDA="${CONDA:-$HOME/anaconda3/bin/conda}"
ENV_MARK="$ENV/.lawnberry-dfc-$WHEEL_SHA256"
MIN_CALIB=1024
# Our own tools need onnx: the training environment, or the compiler's own where there is none.
TOOLS_PY="$LB/envs/training/bin/python"
[[ -x $TOOLS_PY || ! -x $ENV/bin/python ]] || TOOLS_PY="$ENV/bin/python"

warn() { echo "[compile] WARN: $*" >&2; }
step() { echo "[compile] \$ $*"; }
fatal() { echo "[compile] FATAL: $*" >&2; exit 1; }

# Every command is echoed; with DRY=1 nothing executes and missing inputs are
# reported (WARN) instead of aborting.
run() {
  step "$*"
  [[ $DRY -eq 1 ]] && return 0
  "$@"
}
need() {  # need <path> <what>
  if [[ ! -e $1 ]]; then
    if [[ $DRY -eq 1 ]]; then warn "missing: $1 ($2)"; else fatal "missing $1 ($2)"; fi
  fi
}

# --- 1. inputs -----------------------------------------------------------
# The mark names the wheel an environment was installed from: only an install reads the wheel.
[[ -f $ENV_MARK ]] || need "$WHEEL" "DFC 3.34.0 wheel from the Hailo developer zone"
need "$ONNX" "end2end ONNX (python -m workshop.export_detector onnx --tag $TAG)"
need "$CALIB" "calibration image directory"
if [[ ! -f $ENV_MARK && -f $WHEEL && $DRY -eq 0 ]]; then
  echo "$WHEEL_SHA256  $WHEEL" | sha256sum -c --quiet - || fatal "DFC wheel sha256 mismatch"
fi
if [[ -d $CALIB ]]; then
  n_calib=$(find "$CALIB" -maxdepth 1 -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | wc -l)
  echo "[compile] calibration images: $n_calib in $CALIB"
  if (( n_calib < MIN_CALIB )); then
    if [[ $DRY -eq 1 ]]; then warn "need >= $MIN_CALIB calibration images"; else fatal "need >= $MIN_CALIB calibration images, found $n_calib"; fi
  fi
  # The zoo's ImageFeed lists the folder sorted and keeps the first MIN_CALIB (calibset_size)
  # files: whatever sorts after them is never seen. A make_calib folder names its files so that
  # prefix holds every source; check that it still does (and that nobody added or removed
  # files). A folder without a manifest cannot be vouched for.
  CALIB_PY="$LB/envs/training/bin/python"
  [[ -x $CALIB_PY ]] || CALIB_PY="$(command -v python3 || true)"
  if [[ -f $CALIB/calib_manifest.json ]]; then
    if calib_report="$(cd "$REPO" && "$CALIB_PY" -m workshop.make_calib --verify "$CALIB" --calibset-size "$MIN_CALIB" 2>&1)"; then
      echo "[compile] $calib_report"
    elif [[ $DRY -eq 1 ]]; then
      warn "calibration folder: $calib_report"
    else
      fatal "calibration folder: $calib_report"
    fi
  elif (( n_calib > MIN_CALIB )); then
    warn "the zoo calibrates on the first $MIN_CALIB of the $n_calib sorted files in $CALIB and ignores the rest; if that folder joins several datasets, build it with 'python -m workshop.make_calib'"
  fi
fi

# --- 2. ONNX end nodes and size -------------------------------------------
if [[ -f $ONNX ]]; then
  run bash -c "cd '$REPO' && '$TOOLS_PY' -m workshop.export_detector check --onnx '$ONNX'"
fi
if ! NET="$(cd "$REPO" && "$TOOLS_PY" -m workshop.export_detector net --onnx "$ONNX" 2>&1)"; then
  if [[ $DRY -eq 0 ]]; then fatal "cannot tell the network size: $NET"; fi
  warn "cannot tell the network size, showing yolo26s: ${NET##*$'\n'}"
  NET="yolo26s"
fi
echo "[compile] network: $NET"
OUT="$LB/data/hailo/compiled/${NET}_$TAG.hef"
SPEC="${OUT%.hef}.json"

# --- 3. model zoo -----------------------------------------------------------
if [[ ! -d $ZOO ]]; then
  run git clone --depth 1 -b v2.19.1 https://github.com/hailo-ai/hailo_model_zoo "$ZOO"
fi

# --- 4/5. DFC env -----------------------------------------------------------
if [[ ! -x $ENV/bin/python ]]; then
  run "$CONDA" create -y -p "$ENV" python=3.11
fi
if [[ ! -f $ENV_MARK ]]; then
  run "$ENV/bin/python" -m pip install "$WHEEL"
  run "$ENV/bin/python" -m pip install "tensorflow[and-cuda]==2.18.0"
  run "$ENV/bin/python" -m pip install -e "$ZOO"
  run "$ENV/bin/python" -m pip check
  run touch "$ENV_MARK"
fi

# --- 6. preflight -----------------------------------------------------------
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU"
echo "[compile] CUDA_VISIBLE_DEVICES='$CUDA_VISIBLE_DEVICES' (PCI_BUS_ID order)"
run "$ENV/bin/python" -c 'import os, hailo_sdk_client, tensorflow as tf; g=tf.config.list_physical_devices("GPU"); print("GPU", g); assert g or os.environ["CUDA_VISIBLE_DEVICES"] == "", "no GPU visible (pass --gpu \"\" to compile on CPU)"; tf.linalg.matmul(tf.ones((256,256)), tf.ones((256,256))).numpy()'
if [[ $DRY -eq 0 ]]; then
  zoo_version="$("$ENV/bin/hailomz" --version 2>&1 | tail -1)"
  echo "[compile] hailomz --version: $zoo_version"
  [[ $zoo_version == *2.19.1* ]] || fatal "expected model zoo v2.19.1"
else
  step "$ENV/bin/hailomz --version"
fi

# --- 7. compile ---------------------------------------------------------------
run mkdir -p "$WORK" "$(dirname "$OUT")"
if [[ -d $WORK && $(stat -c %d "$WORK") == "$(stat -c %d /)" ]]; then
  warn "$WORK is on the system disk: the optimizer caches tens of GB there and keeps it busy (HAILO_WORK=DIR moves it)"
fi
SCRIPT_ARGS=()
ALLS_USED="zoo:cfg/alls/generic/$NET.alls"
if [[ -n $OPT_LEVEL ]]; then
  ALLS="$WORK/$NET.alls"
  ZOO_ALLS="$ZOO/hailo_model_zoo/cfg/alls/generic/$NET.alls"
  need "$ZOO_ALLS" "zoo $NET model script"
  if [[ $DRY -eq 0 ]]; then
    grep -q 'optimization_level=4' "$ZOO_ALLS" || fatal "zoo alls has no optimization_level=4 to override"
    sed -e "s/optimization_level=4/optimization_level=$OPT_LEVEL/" \
        -e '/post_quantization_optimization(adaround/d' "$ZOO_ALLS" > "$ALLS"
    echo "[compile] model script (opt level $OPT_LEVEL, no adaround):"; cat "$ALLS"
  fi
  SCRIPT_ARGS=(--model-script "$ALLS")
  ALLS_USED="$ALLS"
fi
step "cd $WORK && $ENV/bin/hailomz compile $NET --ckpt $ONNX --hw-arch $HW_ARCH --calib-path $CALIB ${SCRIPT_ARGS[*]} | tee $WORK/compile.log"
if [[ $DRY -eq 0 ]]; then
  (cd "$WORK" && "$ENV/bin/hailomz" compile "$NET" \
    --ckpt "$ONNX" --hw-arch "$HW_ARCH" --calib-path "$CALIB" "${SCRIPT_ARGS[@]}" 2>&1 | tee "$WORK/compile.log")
  [[ -f $WORK/$NET.hef ]] || fatal "compile produced no $WORK/$NET.hef (see compile.log)"
fi

# --- 8. HEF + sidecar spec ----------------------------------------------------
run cp "$WORK/$NET.hef" "$OUT"
run bash -c "cd '$REPO' && '$TOOLS_PY' -m workshop.export_detector spec --names-from '$ONNX' --hef '$OUT' --tag '$TAG' --calib '$CALIB' --model-script '$ALLS_USED' --out '$SPEC'"

# --- 9. done ------------------------------------------------------------------
if [[ $DRY -eq 0 ]]; then
  sha256sum "$OUT" "$SPEC"
fi
echo "[compile] done: $OUT"
