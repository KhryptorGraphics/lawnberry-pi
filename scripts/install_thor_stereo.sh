#!/usr/bin/env bash
# Install the stereo sensing service on the GPU machine, a Thor or the V100 server (run there, from
# a checkout).
#
#   ./scripts/install_thor_stereo.sh [--calibration FILE] [--relay HOST] [--track thor|v100]
#       [--no-semantic] [--model FILE.onnx | --tag TAG] [--sidecar FILE.json] [--check-model]
#
# Creates /home/kp/mower/stereo_sense, builds the venv with the track's locked packages
# (gpu_host/requirements/stereo-TRACK.txt; uv when it is there, else pip with python3, which must be
# 3.12), copies the package and the calibration, installs the detector, writes config.yaml, installs
# the unit, runs the detector once where it will run (the card when it has room, else the
# processors) and (re)starts the unit. A download that fails, and a local file or a model that is
# refused, stop it before an installed service's files change. The track is this machine's
# (python3 -m gpu_host track); --track names it instead.
#
# config.yaml is config/stereo.yaml with this mower's measured mount from config/stereo.local.yaml
# over it when that file exists (it may hold only mount:), the paths here, the relay's address and
# the track's processor threads. The relay is --relay, else ALTA_ADDRESS of the site file
# (LAWNBERRY_SITE_FILE, /etc/lawnberry/site.env).
#
# The detector is an ONNX export: --model names the file, --tag a training run's
# (models/yolo26s_TAG/weights/best.onnx in the data folder, python3 -m gpu_host data).
# Its sidecar is --sidecar, else FILE.json beside it, else written by workshop/export_detector.py.
# Both are copied only after the check: the sidecar is this file's, the classes are the
# repository's yard list, the opset is the export's. A mismatch stops the install. Without
# --model and --tag the model already installed is kept. --check-model does the check alone,
# needs no graphics card and installs nothing.
#
# The calibration must exist: without it the service refuses to start, because depth from an
# uncalibrated pair is not depth. On a new machine run this once without one: it builds the venv,
# which scripts/stereo_calibrate.py needs too, and stops with the command that makes one.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET=/home/kp/mower/stereo_sense
VENV="${TARGET}/.venv"
UNIT_SRC="${REPO_ROOT}/systemd/thor-stereo-sense.service"
UNIT_DST=/etc/systemd/system/thor-stereo-sense.service
SITE_FILE="${LAWNBERRY_SITE_FILE:-/etc/lawnberry/site.env}"
LOCAL_CONFIG="${REPO_ROOT}/config/stereo.local.yaml"

refuse() {
  echo "REFUSING: $*" >&2
  exit 1
}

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

CALIBRATION="${REPO_ROOT}/config/stereo_calibration.yaml"
RELAY_HOST="$(site_address ALTA_ADDRESS 192.168.1.63)"
PI_ADDRESS="$(site_address PI_ADDRESS 192.168.1.60)"
TRACK=""
SEMANTIC=true
MODEL=""
TAG=""
SIDECAR=""
CHECK_ONLY=false

while [ $# -gt 0 ]; do
  case "$1" in
    --calibration) CALIBRATION="$2"; shift 2 ;;
    --relay) RELAY_HOST="$2"; shift 2 ;;
    --track)
      TRACK="$2"
      case "${TRACK}" in thor|v100) ;; *) refuse "track ${TRACK}: thor or v100" ;; esac
      shift 2 ;;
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
  DATA="$(cd "${REPO_ROOT}" && python3 -m gpu_host data)"
  MODEL="${DATA}/models/yolo26s_${TAG}/weights/best.onnx"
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

SCRATCH=""
trap '[ -z "${SCRATCH}" ] || rm -rf "${SCRATCH}"' EXIT
scratch() {
  [ -n "${SCRATCH}" ] || SCRATCH="$(mktemp -d)"
}

# Check MODEL with its sidecar (python $1, the package on PYTHONPATH $2); a sidecar is written
# into ${SCRATCH} by the repository's exporter when the model has none. Sets SIDECAR.
check_model() {
  if [ -z "${SIDECAR}" ]; then
    SIDECAR="${MODEL%.onnx}.json"
    if [ ! -f "${SIDECAR}" ]; then
      scratch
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

if [ -z "${TRACK}" ]; then
  TRACK="$(cd "${REPO_ROOT}" && python3 -m gpu_host track)" ||
    refuse "this is neither a Thor nor the V100 server; --track thor|v100 names one"
fi
# The processor threads of the detector, measured on each machine.
case "${TRACK}" in
  thor) THREADS=4 ;;
  v100) THREADS=12 ;;
esac
# Also where uv's own installer puts it: a shell over ssh often lacks that folder.
UV="$(command -v uv || command -v "${HOME:-}/.local/bin/uv" || true)"
if [ -z "${UV}" ] &&
  ! python3 -c 'import sys; raise SystemExit(sys.version_info[:2] != (3, 12))'; then
  refuse "without uv, python3 must be Python 3.12, which the package lists are locked for"
fi

REQUIREMENTS="${REPO_ROOT}/gpu_host/requirements/stereo-${TRACK}.txt"
install_packages() {
  echo "==> Installing the ${TRACK} track's packages into ${VENV}"
  mkdir -p "${TARGET}"
  if [ -n "${UV}" ]; then
    [ -x "${VENV}/bin/python" ] || "${UV}" venv --quiet --python 3.12 "${VENV}"
    "${UV}" pip sync --quiet --python "${VENV}/bin/python" "${REQUIREMENTS}"
    return
  fi
  python3 -m venv "${VENV}"
  "${VENV}/bin/python" -m pip install --quiet --upgrade pip
  scratch
  "${VENV}/bin/python" -m pip download --quiet --dest "${SCRATCH}/wheels" -r "${REQUIREMENTS}"
  # The processor-only ONNX Runtime installs the same module as the card's: it goes first.
  "${VENV}/bin/python" -m pip uninstall --quiet -y onnxruntime ai-edge-litert
  "${VENV}/bin/python" -m pip install --quiet --no-index --find-links "${SCRATCH}/wheels" \
    -r "${REQUIREMENTS}"
}

if [ ! -f "${CALIBRATION}" ]; then
  # A new machine has no other environment to make one in.
  [ -f "${TARGET}/config.yaml" ] || install_packages
  echo "REFUSING: ${CALIBRATION} does not exist; depth needs a calibration." >&2
  echo "Make one with the chessboard before the camera, then run this again:" >&2
  echo "  ${VENV}/bin/python scripts/stereo_calibrate.py \\" >&2
  echo "    --stream-url http://${RELAY_HOST}:8090/stereo.mjpeg --out config/stereo_calibration.yaml" >&2
  exit 1
fi

install_packages

if [ -f "${LOCAL_CONFIG}" ]; then # with this Python: the system's may have no PyYAML
  PYTHONPATH="${REPO_ROOT}/thor" "${VENV}/bin/python" - "${LOCAL_CONFIG}" <<'PY'
import sys

from stereo_sense.config import ConfigError, local_mount

try:
    local_mount(sys.argv[1])
except ConfigError as exc:
    print(f"REFUSING: {exc}", file=sys.stderr)
    raise SystemExit(1)
PY
fi

if [ "${SEMANTIC}" = true ] && [ -z "${MODEL}" ]; then
  previous="$("${VENV}/bin/python" - "${TARGET}/config.yaml" <<'PY'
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

if [ "${SEMANTIC}" = true ] && [ -n "${MODEL}" ]; then
  check_model "${VENV}/bin/python" "${REPO_ROOT}/thor:${REPO_ROOT}"
elif [ "${SEMANTIC}" = true ]; then
  echo "WARNING: no --model or --tag and no detector installed: semantic detections will be off" >&2
  SEMANTIC=false
fi

echo "==> Preparing ${TARGET}"
mkdir -p "${TARGET}/models"
# Names and sidecar, shared with the Alta; the card and its tracks, shared with the whole project
# (the unit puts this folder on PYTHONPATH).
for package in stereo_sense yard_perception gpu_host; do
  source="${REPO_ROOT}/${package}"
  [ "${package}" != stereo_sense ] || source="${REPO_ROOT}/thor/stereo_sense"
  rm -rf "${TARGET:?}/${package}"
  cp -R "${source}" "${TARGET}/${package}"
  find "${TARGET}/${package}" -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true
done
cp "${CALIBRATION}" "${TARGET}/stereo_calibration.yaml"
MODEL_PATH=""
if [ "${SEMANTIC}" = true ]; then
  MODEL_PATH="${TARGET}/models/${TAG}.onnx"
  [ "${MODEL}" -ef "${MODEL_PATH}" ] || cp "${MODEL}" "${MODEL_PATH}"
  [ "${SIDECAR}" -ef "${TARGET}/models/${TAG}.json" ] || cp "${SIDECAR}" "${TARGET}/models/${TAG}.json"
fi

echo "==> Writing ${TARGET}/config.yaml (from ${REPO_ROOT}/config/stereo.yaml)"
PYTHONPATH="${TARGET}" "${VENV}/bin/python" - "${REPO_ROOT}/config/stereo.yaml" \
  "${LOCAL_CONFIG}" "${TARGET}" "${RELAY_HOST}" "${SEMANTIC}" "${MODEL_PATH}" "${THREADS}" <<'PY'
import sys

import yaml

from stereo_sense.config import installed_config

shipped, local, folder, relay_host, semantic, model_path, threads = sys.argv[1:8]
config = installed_config(
    shipped,
    local,
    folder=folder,
    relay_host=relay_host,
    semantic=semantic == "true",
    model_path=model_path,
    threads=int(threads),
)
with open(f"{folder}/config.yaml", "w", encoding="utf-8") as handle:
    yaml.safe_dump(config, handle, sort_keys=False)
print(f"wrote {folder}/config.yaml")
PY

echo "==> Installing ${UNIT_DST}"
sudo install -m 0644 "${UNIT_SRC}" "${UNIT_DST}"
sudo systemctl daemon-reload
sudo systemctl enable thor-stereo-sense
if [ "${SEMANTIC}" = true ]; then
  echo "==> Running the detector once where it will run"
  (cd "${TARGET}" && PYTHONPATH="${TARGET}" "${VENV}/bin/python" -m stereo_sense \
    --config "${TARGET}/config.yaml" --try-detector) ||
    echo "WARNING: the detector did not run (see above)" >&2
fi
# Restart, not only start: a running service would keep the old code and model.
sudo systemctl restart thor-stereo-sense
sleep 2
sudo systemctl --no-pager --lines=8 status thor-stereo-sense || true

echo
echo "Check: curl -sS http://${RELAY_HOST}:8090/health"
echo "       curl -sS http://${PI_ADDRESS}:8081/api/v2/ai/detectors | jq '.detectors[]|select(.id==\"thor_stereo\")'"
