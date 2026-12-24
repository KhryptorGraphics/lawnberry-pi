#!/usr/bin/env bash
# Install a compiled detector HEF on the Pi 5 and point the camera service at it.
#
#   scripts/install_pi_hef.sh --hef yolo26s_yard1.hef [--json yolo26s_yard1.json]
#
# What it does, in this order, and why:
#   1. Copies the HEF and its JSON sidecar beside the other models. The sidecar
#      is resolved from the HEF's *real* path (`yolo26.py:spec_path_for`), so the two must sit
#      together.
#   2. Repoints `$DATA_DIR/hailo/detector.hef` at the new HEF with `ln -sfn` (atomic).
#   3. Restarts `lawnberry-camera`, which owns the Hailo.
#   4. Asks `/api/v2/ai/detectors` what the Hailo actually loaded. If it still names the old
#      model, the previous symlink is restored and the script exits 2: a half-swapped detector
#      is a mower that cannot see, and a silent one is worse.
#
# `--dry-run` prints every action and touches nothing, so it is safe to run before the files
# exist. Exit: 0 installed and confirmed, 2 refused or not confirmed, 1 bad usage.
set -euo pipefail

DATA_DIR="${LAWNBERRY_DATA_DIR:-/apps/lawnberry-pi/data}"
API="${LAWNBERRY_API:-http://127.0.0.1:8081}"
CONFIRM_S="${LAWNBERRY_CONFIRM_S:-30}"

usage() {
    sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
    exit "${1:-1}"
}

HEF=""
JSON=""
DRY_RUN=0
NO_RESTART=0
while [ $# -gt 0 ]; do
    case "$1" in
        --hef) HEF="${2:-}"; shift 2 ;;
        --json) JSON="${2:-}"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --no-restart) NO_RESTART=1; shift ;;
        -h|--help) usage 0 ;;
        *) echo "install_pi_hef: unknown argument $1" >&2; usage 1 ;;
    esac
done

[ -n "$HEF" ] || { echo "install_pi_hef: --hef is required" >&2; usage 1; }
[ -n "$JSON" ] || JSON="${HEF%.hef}.json"

MODELS_DIR="$DATA_DIR/hailo/models"
LINK="$DATA_DIR/hailo/detector.hef"
TARGET="$MODELS_DIR/$(basename "$HEF")"
# `spec_path_for` resolves the HEF and swaps its suffix, so the sidecar the detector reads is
# always `<hef stem>.json`; a differently named --json is installed under that name.
TARGET_JSON="${TARGET%.hef}.json"

say() { printf '%s\n' "$*"; }
run() {
    if [ "$DRY_RUN" = 1 ]; then
        say "would run: $*"
    else
        "$@"
    fi
}

# 1. Both files must be real, and the sidecar must carry class names: the detector reads them.
for f in "$HEF" "$JSON"; do
    if [ ! -f "$f" ]; then
        echo "install_pi_hef: $f does not exist" >&2
        # Refused in a dry run too: finding this before the copy is the point of the dry run.
        exit 2
    fi
done

WANT=""
if [ -f "$JSON" ]; then
    if ! python3 - "$JSON" <<'PY'
import json, sys
try:
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception as exc:
    print(f"sidecar is not JSON: {exc}", file=sys.stderr)
    raise SystemExit(1)
names = spec.get("class_names") or []
if not names:
    print("sidecar has no class_names: the detector would report ids only", file=sys.stderr)
    raise SystemExit(1)
print(f"sidecar: {len(names)} classes, first={names[0]}, last={names[-1]}")
if "logit_offset" not in spec:
    print(
        "WARNING: the sidecar has no logit_offset. A converted model reports lower confidences than "
        "the one it was made from, and the fixed thresholds then drop real objects. Measure it: "
        "eval_detector.py --backend hef --baseline FLOAT_REPORT.json (0 when nothing has to change)",
        file=sys.stderr,
    )
PY
    then
        echo "install_pi_hef: refusing $JSON (see above)" >&2
        exit 2
    fi
fi

# The name the API reports comes from the sidecar's `tag`, not from the file name.
WANT="$(python3 -c '
import json, sys
print(json.load(open(sys.argv[1], encoding="utf-8")).get("tag") or "")
' "$JSON")"
[ -n "$WANT" ] || WANT="$(basename "$TARGET" .hef)"
say "expecting the Hailo to report model: $WANT"

say "installing $(basename "$HEF") -> $TARGET"
run mkdir -p "$MODELS_DIR"
# Re-running with the installed file as the source is the normal way to confirm a deploy:
# `cp` would refuse it as "the same file", so it is a no-op instead.
copy_once() {
    src="$1"
    dst="$2"
    if [ -f "$dst" ] && [ "$(readlink -f "$src")" = "$(readlink -f "$dst")" ]; then
        say "already in place: $dst"
        return 0
    fi
    run cp "$src" "$dst"
}
copy_once "$HEF" "$TARGET"
if [ "$(basename "$JSON")" != "$(basename "$TARGET_JSON")" ]; then
    say "note: the sidecar is installed as $(basename "$TARGET_JSON") (the detector resolves it beside the HEF)"
fi
copy_once "$JSON" "$TARGET_JSON"

PREVIOUS=""
if [ -L "$LINK" ]; then
    PREVIOUS="$(readlink "$LINK")"
    say "previous detector: $PREVIOUS"
fi

# 2. The symlink is the switch the camera service reads. It lives in $DATA_DIR/hailo, so its
# target is relative to that directory: a bare basename would point at a file beside the link.
run ln -sfn "models/$(basename "$TARGET")" "$LINK"

# 3. The camera service owns the Hailo: it must reopen the model.
if [ "$NO_RESTART" = 1 ]; then
    say "not restarting (--no-restart): the running detector still has the old model"
    exit 0
fi
if ! run sudo -n systemctl restart lawnberry-camera; then
    echo "install_pi_hef: the camera service did not restart; restoring the previous detector" >&2
    if [ -n "$PREVIOUS" ]; then
        ln -sfn "$PREVIOUS" "$LINK"
        sudo -n systemctl restart lawnberry-camera || true
        echo "install_pi_hef: restored $PREVIOUS" >&2
    else
        echo "install_pi_hef: there was no previous detector to restore" >&2
    fi
    exit 2
fi

# 4. Ask the service what it loaded, rather than trusting the symlink.
if [ "$DRY_RUN" = 1 ]; then
    say "would poll $API/api/v2/ai/detectors for up to ${CONFIRM_S}s"
    say "done (dry run)"
    exit 0
fi

deadline=$(( $(date +%s) + CONFIRM_S ))
loaded=""
reason=""
while [ "$(date +%s)" -lt "$deadline" ]; do
    IFS='|' read -r loaded reason <<<"$(curl -fsS -m 3 "$API/api/v2/ai/detectors" 2>/dev/null | python3 -c '
import json, sys
try:
    body = json.load(sys.stdin)
except Exception:
    raise SystemExit(0)
for entry in body.get("detectors", []):
    if entry.get("id") == "hailo":
        print(entry.get("model") or "", entry.get("error") or "", sep="|")
        break
' 2>/dev/null || true)"
    case "$loaded" in
        *"$WANT"*)
            if [ "$(readlink -f "$LINK")" = "$(readlink -f "$TARGET")" ]; then
                say "confirmed: $LINK -> $(readlink "$LINK"), the Hailo reports $loaded"
                exit 0
            fi
            # Same tag, wrong file: the service is still on the old detector.
            say "the Hailo reports $loaded but $LINK does not resolve to $TARGET yet"
            ;;
    esac
    sleep 2
done

echo "install_pi_hef: the Hailo still reports '${loaded:-nothing}' after ${CONFIRM_S}s${reason:+ ($reason)}; restoring" >&2
if [ -n "$PREVIOUS" ]; then
    ln -sfn "$PREVIOUS" "$LINK"
    sudo -n systemctl restart lawnberry-camera || true
    echo "install_pi_hef: restored $PREVIOUS" >&2
else
    echo "install_pi_hef: there was no previous detector to restore" >&2
fi
exit 2
