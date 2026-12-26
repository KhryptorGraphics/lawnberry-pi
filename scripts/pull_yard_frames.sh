#!/usr/bin/env bash
# Copy the recordings of scripts/capture_yard_frames.py and scripts/approach_passes.py from the Pi 5
# to this GPU machine, and check every picture against the SHA-256 the recorder wrote down.
#
#   scripts/pull_yard_frames.sh                    # to yard_frames in `python3 -m gpu_host data`
#   scripts/pull_yard_frames.sh FOLDER
#   PI=kp@10.73.56.1 scripts/pull_yard_frames.sh   # another way to the Pi
#
# Nothing on the Pi is changed or deleted. A recording is copied when it has ended; one that a power
# cut ended looks unfinished for ever: ALL=1 copies those too. What is here and checked is not copied
# again. It refuses while the mower is authorised, because it fills the radio link the operator's
# commands take. The Pi is PI_ADDRESS of /etc/lawnberry/site.env (config/site.env.example), else
# 192.168.1.60.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
# shellcheck source=/dev/null
. scripts/site_file.sh
PI="${PI:-kp@$(site_address PI_ADDRESS 192.168.1.60)}"
FROM="${PI_FOLDER:-/apps/lawnberry-pi/data/yard_frames}"
TO="${1:-$(python3 -m gpu_host data)/yard_frames}"

# shellcheck disable=SC2029  # the values are meant to be filled in here
listed="$(ssh -o BatchMode=yes "$PI" "
    set -eu
    if curl -s -m 5 http://127.0.0.1:8081/api/v2/tractor/state | grep -q '\"authorized\": *true'; then
        echo 'REFUSING: the mower is authorised.' >&2; exit 1
    fi
    [ -d '$FROM' ] || { echo 'there is no $FROM on the Pi' >&2; exit 1; }
    cd '$FROM'
    for session in */session.json; do
        [ -e \"\$session\" ] || continue
        if [ '${ALL:-0}' = 1 ] || grep -q '\"stop_reason\"' \"\$session\"; then
            dirname \"\$session\"
        fi
    done")"
[ -n "$listed" ] || { echo "no finished recording on the Pi in $FROM"; exit 0; }

mkdir -p -m 0700 "$TO"
damaged=0
while IFS= read -r session; do
    if [ -e "$TO/$session/.verified" ]; then
        continue
    fi
    rsync -a --partial --exclude '*.part' -e 'ssh -o BatchMode=yes' "$PI:$FROM/$session/" "$TO/$session/" </dev/null
    if python3 - "$TO/$session" <<'PY'; then
import hashlib, json, sys
from pathlib import Path

root = Path(sys.argv[1])
lines = (root / "frames.jsonl").read_text(encoding="utf-8").splitlines()
bad = []
for number, line in enumerate(lines, 1):
    try:
        row = json.loads(line)
    except ValueError:
        if number < len(lines):  # only a power cut leaves a torn line, the last one
            raise
        continue
    picture = root / row["file"]
    if not picture.is_file() or hashlib.sha256(picture.read_bytes()).hexdigest() != row["sha256"]:
        bad.append(row["file"])
print(f"{root.name}: {len(lines)} pictures" + (f", {len(bad)} damaged: {bad[:3]}" if bad else ""))
sys.exit(1 if bad else 0)
PY
        touch "$TO/$session/.verified"
    else
        damaged=1
    fi
done <<<"$listed"
exit "$damaged"
