#!/usr/bin/env bash
# Install the stereo sensing service on the Thor (run ON the Thor, from a checkout).
#
#   ./scripts/install_thor_stereo.sh [--calibration FILE] [--relay HOST] [--no-semantic]
#       [--model FILE.onnx | --tag TAG] [--sidecar FILE.json] [--check-model]
#
# Creates /home/kp/mower/stereo_sense, copies the package and the calibration, builds the venv,
# installs the detector, writes config.yaml (from config/stereo.yaml, with the Thor's own paths
# and relay URLs), installs the unit and (re)starts it.
#
# The detector is an ONNX export: --model names the file, --tag a training run's
# ($LB/data/models/yolo26s_TAG/weights/best.onnx, or ~/lawnberry-data/models/... without LB).
# Its sidecar is --sidecar, else FILE.json beside it, else written by workshop/export_detector.py.
# Both are copied only after the check: the sidecar is this file's, the classes are the
# repository's yard list, the opset is the export's. A mismatch stops the install. Without
# --model and --tag the ONNX model already installed is kept, else the TFLite model and labels
# are copied from the Alta. --check-model does the check alone and installs nothing.
#
# The calibration must exist: without it the service refuses to start, because depth from an
# uncalibrated pair is not depth. Run scripts/stereo_calibrate.py first.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET=/home/kp/mower/stereo_sense
VENV="${TARGET}/.venv"
UNIT_SRC="${REPO_ROOT}/systemd/thor-stereo-sense.service"
UNIT_DST=/etc/systemd/system/thor-stereo-sense.service
ALTA=ubuntu@192.168.1.63
ALTA_MODELS=/opt/lawnberry-npu/models

CALIBRATION="${REPO_ROOT}/config/stereo_calibration.yaml"
RELAY_HOST=192.168.1.63
SEMANTIC=true
MODEL=""
TAG=""
SIDECAR=""
CHECK_ONLY=false

refuse() {
  echo "REFUSING: $*" >&2
  exit 1
}

while [ $# -gt 0 ]; do
  case "$1" in
    --calibration) CALIBRATION="$2"; shift 2 ;;
    --relay) RELAY_HOST="$2"; shift 2 ;;
    --no-semantic) SEMANTIC=false; shift ;;
    --model) MODEL="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --sidecar) SIDECAR="$2"; shift 2 ;;
    --check-model) CHECK_ONLY=true; shift ;;
    -h|--help) awk 'NR > 1 && !/^#/ { exit } NR > 1 { sub(/^# ?/, ""); print }' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [ -n "${TAG}" ]; then
  [ -z "${MODEL}" ] || refuse "give --model or --tag, not both"
  MODELS_ROOT="${LB:+${LB}/data/models}"
  MODEL="${MODELS_ROOT:-${HOME}/lawnberry-data/models}/yolo26s_${TAG}/weights/best.onnx"
fi
if [ -n "${MODEL}" ]; then
  [ "${SEMANTIC}" = true ] || refuse "--no-semantic installs no detector: leave out --model/--tag"
  [ -f "${MODEL}" ] || refuse "${MODEL} does not exist"
  case "${MODEL}" in *.onnx) ;; *) refuse "${MODEL} is not an .onnx export" ;; esac
  MODEL="$(realpath "${MODEL}")"
  if [ -z "${TAG}" ]; then
    # A run's export is .../yolo26s_TAG/weights/best.onnx; else the file's own name.
    case "${MODEL}" in
      */yolo26s_*/weights/best.onnx)
        TAG="$(basename "${MODEL%/weights/best.onnx}")"
        TAG="${TAG#yolo26s_}"
        ;;
      *) TAG="$(basename "${MODEL}" .onnx)" ;;
    esac
  fi
  # The result names the model by its file, and holds 64 characters of it.
  [[ "${TAG}" =~ ^[A-Za-z0-9._-]{1,59}$ ]] || refuse "tag ${TAG}: at most 59 of A-Z a-z 0-9 . _ -"
elif [ "${CHECK_ONLY}" = true ] || [ -n "${SIDECAR}" ]; then
  refuse "--check-model and --sidecar need --model or --tag"
fi
if [ -n "${SIDECAR}" ]; then
  [ -f "${SIDECAR}" ] || refuse "${SIDECAR} does not exist"
  SIDECAR="$(realpath "${SIDECAR}")"
fi

SCRATCH="$(mktemp -d)"
trap 'rm -rf "${SCRATCH}"' EXIT

# Check MODEL with its sidecar (python $1, the package on PYTHONPATH $2); a sidecar is written
# into ${SCRATCH} by the repository's exporter when the model has none. Sets SIDECAR.
check_model() {
  if [ -z "${SIDECAR}" ]; then
    SIDECAR="${MODEL%.onnx}.json"
    if [ ! -f "${SIDECAR}" ]; then
      SIDECAR="${SCRATCH}/${TAG}.json"
      echo "==> No sidecar beside ${MODEL}: writing one with workshop/export_detector.py"
      (cd "${REPO_ROOT}" && "$1" -m workshop.export_detector spec \
        --names-from "${MODEL}" --tag "${TAG}" --out "${SIDECAR}")
    fi
  fi
  PYTHONPATH="$2" "$1" - "${MODEL}" "${SIDECAR}" <<'PY'
import sys

from stereo_sense.detector import ModelError, check_model

try:
    print("model ok: " + check_model(sys.argv[1], sys.argv[2]))
except ModelError as exc:
    print(f"REFUSING {sys.argv[1]}: {exc}", file=sys.stderr)
    raise SystemExit(1)
PY
}

if [ "${CHECK_ONLY}" = true ]; then
  if [ -z "${PYTHON:-}" ] && [ -x "${VENV}/bin/python" ]; then PYTHON="${VENV}/bin/python"; fi
  check_model "${PYTHON:-python3}" "${REPO_ROOT}/thor:${REPO_ROOT}"
  exit 0
fi

if [ ! -f "${CALIBRATION}" ]; then
  echo "REFUSING: ${CALIBRATION} does not exist." >&2
  echo "Run scripts/stereo_calibrate.py with the chessboard first; depth needs a calibration." >&2
  exit 1
fi

echo "==> Preparing ${TARGET}"
mkdir -p "${TARGET}/models"
rm -rf "${TARGET}/stereo_sense" "${TARGET}/yard_perception"
cp -r "${REPO_ROOT}/thor/stereo_sense" "${TARGET}/stereo_sense"
# Names, sidecar and TFLite decoder, shared with the Alta (the unit puts this on PYTHONPATH).
cp -r "${REPO_ROOT}/yard_perception" "${TARGET}/yard_perception"
find "${TARGET}/stereo_sense" "${TARGET}/yard_perception" -name '__pycache__' -type d \
  -exec rm -rf {} + 2>/dev/null || true
cp "${CALIBRATION}" "${TARGET}/stereo_calibration.yaml"

echo "==> Creating the venv at ${VENV}"
python3 -m venv "${VENV}"
"${VENV}/bin/python" -m pip install --quiet --upgrade pip
TFLITE=true
if ! "${VENV}/bin/python" -m pip install --quiet -r "${REPO_ROOT}/thor/stereo_sense/requirements.txt"; then
  echo "==> Full install failed (likely ai-edge-litert); installing everything else"
  grep -v '^ai-edge-litert' "${REPO_ROOT}/thor/stereo_sense/requirements.txt" \
    >"${SCRATCH}/requirements.txt"
  "${VENV}/bin/python" -m pip install --quiet -r "${SCRATCH}/requirements.txt"
  TFLITE=false
fi

if [ "${SEMANTIC}" = true ] && [ -z "${MODEL}" ]; then
  previous="$(python3 - "${TARGET}/config.yaml" <<'PY'
import sys

import yaml

try:
    with open(sys.argv[1], encoding="utf-8") as handle:
        print((yaml.safe_load(handle) or {}).get("semantic", {}).get("model_path") or "")
except OSError:
    pass
PY
)"
  if [[ "${previous}" == *.onnx && -f "${previous}" ]]; then
    echo "==> Keeping the installed detector ${previous}"
    MODEL="${previous}"
    TAG="$(basename "${previous}" .onnx)"
  fi
fi

MODEL_PATH=""
if [ "${SEMANTIC}" = true ] && [ -n "${MODEL}" ]; then
  check_model "${VENV}/bin/python" "${TARGET}"
  MODEL_PATH="${TARGET}/models/${TAG}.onnx"
  [ "${MODEL}" -ef "${MODEL_PATH}" ] || cp "${MODEL}" "${MODEL_PATH}"
  [ "${SIDECAR}" -ef "${TARGET}/models/${TAG}.json" ] || cp "${SIDECAR}" "${TARGET}/models/${TAG}.json"
elif [ "${SEMANTIC}" = true ] && [ "${TFLITE}" = true ]; then
  echo "==> Copying the TFLite model and labels from ${ALTA}"
  MODEL_PATH="${TARGET}/models/yard_yolo26s.tflite"
  for name in yard_yolo26s.tflite yard_classes.txt; do
    if ! scp "${ALTA}:${ALTA_MODELS}/${name}" "${TARGET}/models/${name}"; then
      echo "WARNING: could not copy ${name}; semantic detections will be off" >&2
      echo "         (--model or --tag installs an ONNX export from this host)" >&2
      SEMANTIC=false
      break
    fi
  done
elif [ "${SEMANTIC}" = true ]; then
  echo "WARNING: no TFLite runtime and no --model/--tag: semantic detections will be off" >&2
  SEMANTIC=false
fi

echo "==> Writing ${TARGET}/config.yaml (from ${REPO_ROOT}/config/stereo.yaml)"
python3 - "${REPO_ROOT}/config/stereo.yaml" "${TARGET}/config.yaml" "${RELAY_HOST}" "${SEMANTIC}" \
  "${MODEL_PATH}" "${TARGET}" <<'PY'
import sys
import yaml

source, target, relay_host, semantic, model_path, folder = sys.argv[1:7]
with open(source, encoding="utf-8") as handle:
    document = yaml.safe_load(handle) or {}

detector = {**document.get("semantic", {}), "enabled": semantic == "true"}
if model_path:
    detector["model_path"] = model_path
detector["labels_path"] = f"{folder}/models/yard_classes.txt"
config = {
    "calibration_file": f"{folder}/stereo_calibration.yaml",
    "relay": {
        "stream_url": f"http://{relay_host}:8090/stereo.mjpeg",
        "result_url": f"http://{relay_host}:8090/detections",
        "timeout_s": 10,
        "result_timeout_s": 3,
        "retry_s": 2,
        "log_every_s": 10,
    },
    "mount": document.get("mount", {}),
    "depth": document.get("depth", {}),
    "obstacles": document.get("obstacles", {}),
    "semantic": detector,
}
with open(target, "w", encoding="utf-8") as handle:
    yaml.safe_dump(config, handle, sort_keys=False)
print(f"wrote {target}")
PY

echo "==> Installing ${UNIT_DST}"
sudo install -m 0644 "${UNIT_SRC}" "${UNIT_DST}"
sudo systemctl daemon-reload
sudo systemctl enable thor-stereo-sense
# Restart, not only start: a running service would keep the old code and model.
sudo systemctl restart thor-stereo-sense
sleep 2
sudo systemctl --no-pager --lines=8 status thor-stereo-sense || true

echo
echo "Check: curl -sS http://${RELAY_HOST}:8090/health"
echo "       curl -sS http://192.168.1.60:8081/api/v2/ai/detectors | jq '.detectors[]|select(.id==\"thor_stereo\")'"
