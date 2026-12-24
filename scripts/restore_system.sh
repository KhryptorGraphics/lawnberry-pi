#!/usr/bin/env bash
# LawnBerry Pi - Restore Script
# Puts config/, the JSON files of data/, .env and the database back from an archive of
# backup_system.sh (docs/disaster_recovery.md).
#
# - Run it as the user the services run as; it calls sudo itself, only for systemctl
# - Nothing is replaced under a running service, and what is replaced is saved first
# - A restore that fails half-way leaves the services off

set -euo pipefail
umask 0077 # the unpacked archive and the saved state hold secrets

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)

ARCHIVE_PATH="${1:-}"
DRY_RUN=${DRY_RUN:-0}
SKIP_SYSTEMCTL=${SKIP_SYSTEMCTL:-0}
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
WORK_DIR="$REPO_ROOT/backups/.restore-$TIMESTAMP"
SAVED_DIR="$REPO_ROOT/backups/restore-pre-$TIMESTAMP"
DATABASE="$REPO_ROOT/data/lawnberry.db"

# In the order they start; lawnberry-outputs-guard starts and stops with the backend
SERVICES=(lawnberry-database lawnberry-backend lawnberry-camera lawnberry-remote-access
  lawnberry-health lawnberry-frontend)
WERE_ON=()
REPLACING=0

log() { echo "[$(date -Is)] $*"; }
fail() { echo "[$(date -Is)] ERROR: $*" >&2; exit 1; }
run() { if [ "$DRY_RUN" = "1" ]; then echo "+ $*"; else "$@"; fi }

usage() {
  cat <<EOF
Usage: $(basename "$0") <backup-archive.tar.gz>

Environment variables:
  DRY_RUN=1         Print actions without executing
  SKIP_SYSTEMCTL=1  Do not stop/start systemd services
EOF
}

verify_checksum() {
  local sha_file="$ARCHIVE_PATH.sha256"
  if [ -f "$sha_file" ]; then
    log "Verifying checksum"
    local expected actual
    expected=$(awk '{print $1}' "$sha_file")
    actual=$(sha256sum "$ARCHIVE_PATH" | awk '{print $1}')
    if [ "$expected" != "$actual" ]; then
      fail "Checksum mismatch: expected $expected, got $actual"
    fi
  else
    log "No .sha256 file found; skipping checksum verification"
  fi
}

extract_archive() {
  mkdir -p "$WORK_DIR"
  log "Extracting archive to $WORK_DIR"
  tar -xpzf "$ARCHIVE_PATH" -C "$WORK_DIR"
  if [ ! -d "$WORK_DIR/snapshot/config" ] || [ ! -d "$WORK_DIR/snapshot/data" ]; then
    fail "Invalid archive (snapshot/config or snapshot/data missing)"
  fi
}

stop_services() {
  if [ "$SKIP_SYSTEMCTL" = "1" ]; then
    log "Skipping systemd services"
    return
  fi
  # Ask about all of them first: stopping the backend stops others with it. A crashed service reads
  # "failed" and is started again at the end; "inactive" is off on purpose, or not installed.
  local svc state
  for svc in "${SERVICES[@]}"; do
    state=$(systemctl show --property=ActiveState --value "$svc.service")
    if [ "$state" != "inactive" ]; then WERE_ON+=("$svc"); fi
  done
  log "Stopping: ${WERE_ON[*]:-no service is on}"
  for svc in "${WERE_ON[@]}"; do
    run sudo systemctl stop "$svc.service" || fail "$svc does not stop; nothing was replaced"
  done
}

start_services() {
  local svc
  for svc in "${WERE_ON[@]}"; do
    run sudo systemctl start "$svc.service" || log "WARNING: $svc does not start"
  done
}

save_current() {
  log "Saving what will be replaced to $SAVED_DIR"
  run mkdir -p "$SAVED_DIR"
  if [ -d "$REPO_ROOT/config" ]; then run rsync -a "$REPO_ROOT/config" "$SAVED_DIR/"; fi
  if [ -d "$REPO_ROOT/data" ]; then
    # Not the recordings: they stay where they are, and may be larger than the free space
    run rsync -a --include '*/' --include '*.json' --include '/data/lawnberry.db*' --exclude '*' \
      "$REPO_ROOT/data" "$SAVED_DIR/"
  fi
  if [ -f "$REPO_ROOT/.env" ]; then run rsync -a "$REPO_ROOT/.env" "$SAVED_DIR/"; fi
}

restore_files() {
  local snap="$WORK_DIR/snapshot"
  REPLACING=1
  log "Restoring config/ and the JSON files of data/ (other files there stay)"
  # -I: by itself rsync skips a file of the same size and time, whatever is in it
  run rsync -aI "$snap/config" "$snap/data" "$REPO_ROOT/"
  if [ -f "$snap/.env" ]; then
    log "Restoring .env"
    run rsync -aI "$snap/.env" "$REPO_ROOT/"
  fi
  if [ -f "$snap/db/lawnberry.db" ]; then
    log "Restoring the database"
    run rsync -aI "$snap/db/lawnberry.db" "$DATABASE"
    # The next start would play the old database's journal into the restored one
    run rm -f "$DATABASE-wal" "$DATABASE-shm" "$DATABASE-journal"
  else
    log "WARNING: no database in the archive; the present one stays"
  fi
  REPLACING=0
}

finish() {
  local code=$?
  trap - EXIT
  rm -rf "$WORK_DIR"
  if [ "$REPLACING" = "1" ]; then
    log "The restore stopped half-way, so the services stay off (${WERE_ON[*]:-none was on})." >&2
    log "The state before it is in $SAVED_DIR" >&2
  else
    start_services
  fi
  exit "$code"
}

main() {
  if [ -z "$ARCHIVE_PATH" ]; then usage >&2; fail "Archive path is required"; fi
  [ -f "$ARCHIVE_PATH" ] || fail "Archive not found: $ARCHIVE_PATH"
  verify_checksum
  trap finish EXIT
  extract_archive
  stop_services
  save_current
  restore_files
  if [ "$DRY_RUN" = "1" ]; then log "Dry run: nothing was changed"; return; fi
  log "Restore complete from $(basename "$ARCHIVE_PATH"); the state before it is in $SAVED_DIR"
}

main "$@"
