#!/usr/bin/env bash
# Copy the recordings of scripts/capture_yard_frames.py and scripts/approach_passes.py from the Pi 5
# to this GPU machine, and check every picture against the SHA-256 the recorder wrote down.
#
#   scripts/pull_yard_frames.sh                    # to yard_frames in `python3 -m gpu_host data`
#   scripts/pull_yard_frames.sh FOLDER
#   PI=kp@10.73.56.1 scripts/pull_yard_frames.sh   # another way to the Pi
#
# Nothing on the Pi is changed or deleted. A recording is copied when it has ended; one that a power
# cut ended looks unfinished for ever: ALL=1 copies those too. In FOLDER is only what is whole and
# checked, and that is not copied again; the rest waits in FOLDER.incoming for the next run. It
# refuses while the mower is authorised, because it fills the radio link the operator's commands
# take. The Pi is PI_ADDRESS of /etc/lawnberry/site.env (config/site.env.example), else 192.168.1.60.
set -euo pipefail

TO="${1:+$(realpath -m "$1")}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# shellcheck source=/dev/null
. scripts/site_file.sh
PI="${PI:-kp@$(site_address PI_ADDRESS 192.168.1.60)}"
FROM="${PI_FOLDER:-/apps/lawnberry-pi/data/yard_frames}"
TO="${TO:-$(python3 -m gpu_host data)/yard_frames}"

on_pi() {
    # shellcheck disable=SC2029  # the values are meant to be filled in here
    ssh -n -o BatchMode=yes "$PI" "$1"
}

may_copy() {
    local state code=0
    state="$(on_pi 'curl -s -m 5 http://127.0.0.1:8081/api/v2/tractor/state')" || code=$?
    if [ "$code" = 7 ]; then # no backend runs there, so nobody can drive the mower
        return 0
    elif [ "$code" != 0 ]; then
        echo "REFUSING: cannot ask the Pi whether the mower is authorised (exit $code)." >&2
        return 1
    elif grep -q '"authorized": *true' <<<"$state"; then
        echo 'REFUSING: the mower is authorised.' >&2
        return 1
    fi
}

check() {
    python3 - "$1" <<'PY'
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
}

may_copy
listed="$(on_pi "
    cd '$FROM' 2>/dev/null || { echo 'there is no $FROM on the Pi' >&2; exit 1; }
    for session in */; do
        session=\"\${session%/}\"
        [ -s \"\$session/frames.jsonl\" ] && [ -e \"\$session/session.json\" ] || continue
        if grep -q '\"stop_reason\"' \"\$session/session.json\"; then
            echo \"\$session\"
        elif [ '${ALL:-0}' = 1 ] && [ -z \"\$(find \"\$session\" -mmin -2 | head -n 1)\" ]; then
            echo \"\$session\"
        fi
    done")"
[ -n "$listed" ] || { echo "no finished recording on the Pi in $FROM"; exit 0; }

(umask 077 && mkdir -p "$TO" "$TO.incoming")
left=0
while IFS= read -r session; do
    [ ! -e "$TO/$session" ] || continue
    may_copy
    for how in --times --checksum; do # the second time every picture is compared, not its date
        if ! rsync -a "$how" --partial --exclude '*.part' -e 'ssh -o BatchMode=yes' \
            "$PI:$FROM/$session/" "$TO.incoming/$session/" </dev/null; then
            echo "$session: the copy broke off; run this again" >&2
            left=1
            continue 2
        fi
        if check "$TO.incoming/$session"; then
            mv "$TO.incoming/$session" "$TO/$session"
            continue 2
        fi
    done
    echo "$session: damaged on the Pi as well; it stays in $TO.incoming" >&2
    left=1
done <<<"$listed"
rmdir "$TO.incoming" 2>/dev/null || true
exit "$left"
