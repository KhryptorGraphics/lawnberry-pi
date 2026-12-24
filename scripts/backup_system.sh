#!/usr/bin/env bash
# LawnBerry Pi - Automated Backup Script
# Creates a timestamped backup archive containing configuration, database, and system state.
#
# Features:
# - Consistent copy of the SQLite database while the backend writes to it
# - Includes config/, data/ JSON, .env and lawnberry.db, from wherever it is started
# - A database that cannot be read, or is damaged, fails the backup: no older one is deleted
# - Generates MANIFEST.json with file sizes and SHA256 checksums
# - Produces a compressed .tar.gz and companion .sha256 file
# - Applies simple retention policy (BACKUP_RETENTION_DAYS, default 14)
# - Safe permissions on output artifacts (owner-only)

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)

BACKUP_ROOT_DIR=${BACKUP_ROOT_DIR:-"$REPO_ROOT/backups"}
RETENTION_DAYS=${BACKUP_RETENTION_DAYS:-14}
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
WORK_DIR="$BACKUP_ROOT_DIR/.work-$TIMESTAMP"
SNAPSHOT_DIR="$WORK_DIR/snapshot"
ARCHIVE_NAME="lawnberry-backup-$TIMESTAMP.tar.gz"
ARCHIVE_PATH="$BACKUP_ROOT_DIR/$ARCHIVE_NAME"
SHA_PATH="$ARCHIVE_PATH.sha256"

DB_PATH="$REPO_ROOT/data/lawnberry.db"

log() { echo "[$(date -Is)] $*"; }
fail() { echo "[$(date -Is)] ERROR: $*" >&2; exit 1; }

ensure_dirs() {
  mkdir -p "$BACKUP_ROOT_DIR" || fail "Cannot create backup root dir: $BACKUP_ROOT_DIR"
  mkdir -p "$SNAPSHOT_DIR" || fail "Cannot create snapshot dir: $SNAPSHOT_DIR"
}

permissions_safe() {
  # Ensure owner-only on backup artifacts and temp files
  umask 0077
}

collect_meta() {
  log "Collecting metadata"
  mkdir -p "$SNAPSHOT_DIR/meta"
  {
    echo "repo_path=$REPO_ROOT"
    echo "git_commit=$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "uname=$(uname -a)"
    echo "timestamp=$TIMESTAMP"
  } >"$SNAPSHOT_DIR/meta/system.txt"
  # Dump systemd service states (best-effort)
  if command -v systemctl >/dev/null 2>&1; then
    for svc in lawnberry-backend.service lawnberry-outputs-guard.service lawnberry-camera.service lawnberry-remote-access.service lawnberry-database.service lawnberry-health.service lawnberry-frontend.service; do
      systemctl status "$svc" --no-pager --full || true
    done >"$SNAPSHOT_DIR/meta/systemd-status.txt" 2>&1 || true
  fi
}

backup_sqlite() {
  local src_db="$1"
  local dst_db="$2"
  if [ ! -f "$src_db" ]; then
    log "Database not found at $src_db (skipping)"
    return
  fi
  log "Copying the database"
  python3 - "$src_db" "$dst_db" <<'PY' || fail "The database $src_db could not be copied"
import sqlite3
import sys
from contextlib import closing

with closing(sqlite3.connect(sys.argv[1])) as live, closing(sqlite3.connect(sys.argv[2])) as copy:
    live.backup(copy)
    state = copy.execute("pragma quick_check").fetchone()[0]
    if state != "ok":
        sys.exit(state)
PY
}

copy_tree() {
  local src="$1" dst="$2";
  if [ -d "$src" ]; then
    mkdir -p "$dst"
    rsync -a --delete --exclude 'logs/' "$src/" "$dst/"
  fi
}

create_snapshot() {
  log "Creating snapshot layout"
  mkdir -p "$SNAPSHOT_DIR/config" "$SNAPSHOT_DIR/data" "$SNAPSHOT_DIR/db"

  # Config files (JSON/YAML)
  copy_tree "$REPO_ROOT/config" "$SNAPSHOT_DIR/config"

  # Data JSON/state
  if [ -d "$REPO_ROOT/data" ]; then
    rsync -a --include '*/' --include '*.json' --exclude '*' "$REPO_ROOT/data/" "$SNAPSHOT_DIR/data/" \
      || [ $? -eq 24 ] # a file went away while it was read
  fi

  # SQLite database snapshot
  backup_sqlite "$DB_PATH" "$SNAPSHOT_DIR/db/lawnberry.db"

  # Include .env if present (contains tokens; protect with 0600)
  if [ -f "$REPO_ROOT/.env" ]; then
    install -m 0600 "$REPO_ROOT/.env" "$SNAPSHOT_DIR/.env"
  fi
}

make_manifest() {
  log "Generating MANIFEST.json and checksums"
  local manifest="$WORK_DIR/MANIFEST.json"
  local tmpfile="$WORK_DIR/.manifest.tmp"
  : > "$tmpfile"
  {
    echo '{'
    echo '  "timestamp": "'"$TIMESTAMP"'",'
    echo '  "files": {'
    # List files and compute sha256
    local first=1
    while IFS= read -r -d '' f; do
      local rel=${f#"$SNAPSHOT_DIR/"}
      local size
      size=$(stat -c%s "$f")
      local sha
      sha=$(sha256sum "$f" | awk '{print $1}')
      if [ $first -eq 0 ]; then echo ','; fi
      first=0
      printf '    "%s": {"size": %s, "sha256": "%s"}' "$rel" "$size" "$sha"
    done < <(find "$SNAPSHOT_DIR" -type f -print0 | sort -z)
    echo
    echo '  }'
    echo '}'
  } >>"$tmpfile"
  mv "$tmpfile" "$manifest"
}

create_archive() {
  log "Creating archive $ARCHIVE_PATH"
  (
    cd "$WORK_DIR"
    tar -czf "$ARCHIVE_PATH" MANIFEST.json snapshot
  )
  sha256sum "$ARCHIVE_PATH" | awk '{print $1"  '"$ARCHIVE_NAME"'"}' >"$SHA_PATH"
  chmod 600 "$ARCHIVE_PATH" "$SHA_PATH"
}

enforce_retention() {
  log "Applying retention: $RETENTION_DAYS days"
  find "$BACKUP_ROOT_DIR" -maxdepth 1 -type f -name 'lawnberry-backup-*.tar.gz' -mtime +"$RETENTION_DAYS" -print -exec rm -f {} + || true
  find "$BACKUP_ROOT_DIR" -maxdepth 1 -type f -name 'lawnberry-backup-*.tar.gz.sha256' -mtime +"$RETENTION_DAYS" -print -exec rm -f {} + || true
}

cleanup() {
  rm -rf "$WORK_DIR" || true
}

main() {
  permissions_safe
  trap cleanup EXIT # the snapshot holds secrets: it goes when the backup fails, too
  ensure_dirs
  collect_meta
  create_snapshot
  make_manifest
  create_archive
  enforce_retention
  log "Backup complete: $ARCHIVE_PATH"
  log "Checksum: $(cut -d' ' -f1 "$SHA_PATH")"
}

main "$@"
