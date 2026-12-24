# Disaster Recovery and Backups

This guide explains how LawnBerry Pi creates backups, how to verify them, and how to restore the system after a failure.

## What gets backed up

`scripts/backup_system.sh` puts into one archive:

- The whole `config/` folder, so also `config/secrets.json`, `config/ssl/` (private keys),
  `config/tractor.local.yaml` and `config/stereo_calibration.yaml` when they exist
- Every `*.json` file under `data/`, at any depth
- The SQLite database `data/lawnberry.db`, copied consistently while the backend writes to it. A
  database that cannot be read or is damaged fails the backup, and no older backup is deleted then
- `.env` (the controller link key and the auth secret)
- Metadata: system info and systemd statuses
- `MANIFEST.json`, listing files with sizes and SHA256 checksums

Not in it:

- The code (git has it) and the built dashboard
- Every other file under `data/`: recordings, captured frames, camera pictures, the detector's HEF
- Logs
- Everything outside the checkout: `/etc/lawnberry/` (the operator credential), the systemd
  drop-ins, netplan and the Wi-Fi and HaLow configuration, `/etc/default/rtk-ntrip` (NTRIP login and
  position), `/etc/pi5panel/`

Backups are stored under `./backups/` as `lawnberry-backup-YYYYmmdd_HHMMSS.tar.gz` with a companion
`.sha256` file. Retention keeps the last 14 days (`BACKUP_RETENTION_DAYS`).

## Scheduled backups

On the deployed Pi 5 `lawnberry-backup.timer` is on and writes one archive each night at about 03:15
to `/apps/lawnberry-pi/backups/` (checked 2026-12-24). That folder is on the same SD card as the
system and nothing copies it off the Pi: a dead card takes the backups with it. Copy them off, for
example from another computer:

```bash
rsync -a kp@192.168.1.60:/apps/lawnberry-pi/backups/ ./pi5-backups/
```

`systemd/install_services.sh` installs and enables the backup units with the rest. The files in
`systemd/` are templates, so do not copy them as they are. For the backup units alone:

```bash
cd /apps/lawnberry-pi
rm -rf /tmp/lb-units && mkdir /tmp/lb-units
bash systemd/install_services.sh --destdir /tmp/lb-units --user kp --root /apps/lawnberry-pi >/tmp/lb-units.log
sudo install -m 0644 /tmp/lb-units/etc/systemd/system/lawnberry-backup.{service,timer} /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now lawnberry-backup.timer
```

Check the timer:

```bash
systemctl list-timers --all | grep lawnberry-backup
journalctl -u lawnberry-backup.service -e
```

## Run a manual backup

```bash
/apps/lawnberry-pi/scripts/backup_system.sh
```

Optional environment variables:

- `BACKUP_ROOT_DIR` — target directory (default: `./backups`)
- `BACKUP_RETENTION_DAYS` — retention in days (default: `14`)

## Verify a backup

```bash
cd ./backups
sha256sum -c lawnberry-backup-YYYYmmdd_HHMMSS.tar.gz.sha256
```

See what is in it, and the manifest (in archives of `v3.1.0-rc2` and older it is not valid JSON; their
files are good):

```bash
tar -tzf lawnberry-backup-YYYYmmdd_HHMMSS.tar.gz
mkdir -p /tmp/lb-verify && tar -xzf lawnberry-backup-YYYYmmdd_HHMMSS.tar.gz -C /tmp/lb-verify MANIFEST.json
jq . /tmp/lb-verify/MANIFEST.json
```

## Restore from a backup

WARNING: Restoring overwrites `config/`, the JSON files in `data/`, `.env` and the database. Do it
with the mower off.

Run it as the user the services run as (`kp` on the Pi), not with `sudo`:

```bash
cd /apps/lawnberry-pi

# Dry run: prints the actions (it still unpacks the archive into a temporary folder)
DRY_RUN=1 ./scripts/restore_system.sh ./backups/lawnberry-backup-YYYYmmdd_HHMMSS.tar.gz

# Execute restore
./scripts/restore_system.sh ./backups/lawnberry-backup-YYYYmmdd_HHMMSS.tar.gz
```

What it does:

- It stops the LawnBerry services that are on, and at the end starts those again and no others. When
  one does not stop, nothing is replaced. `SKIP_SYSTEMCTL=1` leaves the services alone.
- It saves what it replaces (`config/`, the JSON files of `data/`, the database, `.env`) to
  `./backups/restore-pre-<timestamp>/`. To go back: stop the services and, in the checkout,
  `rsync -aI backups/restore-pre-<timestamp>/{config,data,.env} ./`. That folder holds secrets and is
  never deleted by itself.
- When it fails half-way it says so and leaves the services off: the mower does not run on half of an
  old configuration.

Afterwards: `git diff --stat -- config` (an old backup brings its old tracked configuration back),
then re-arm both controllers ([`runbooks/deploy.md`](runbooks/deploy.md), step 6). On a new
installation nothing was on, so start the services yourself.

On a new Pi, what the archive does not hold is set up again by hand:
[`installation-setup-guide.md`](installation-setup-guide.md),
[`systemd/rtk-rover/README.md`](../systemd/rtk-rover/README.md) and
[`systemd/halow-pi5/README.md`](../systemd/halow-pi5/README.md).

## Security considerations

- Backup archives and checksums are created with owner-only permissions (0600).
- Archives hold `.env`, `config/secrets.json` and the keys in `config/ssl/`. Protect every copy (for
  example on encrypted media).

## Troubleshooting

- "The database ... could not be copied": it is damaged. The last good copy is in the newest archive.
- Check logs:

```bash
journalctl -u lawnberry-backup.service -e
```

- Verify disk space: a backup needs room for a temporary snapshot and the compressed archive.
