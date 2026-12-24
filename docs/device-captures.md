# Device captures: what the boards look like before a change

Before a change lands on a board, the board's state is read and committed under
`verification_artifacts/<date>-<board>-capture/`. The capture is evidence, not configuration: it
records what a board was doing, so a later result can be compared with it and a rollback can be
put back exactly.

| Board | Folder | What is captured |
|---|---|---|
| Pi 5 | `verification_artifacts/2026-12-07-pi5-capture/` | `git log`/`status`/`diff` of `/apps/lawnberry-pi`, the units, running services, netplan, boot config, the runtime secret file's key names, the panels' and GPS admin's file inventory |
| Alta | `verification_artifacts/2026-12-07-alta-capture/` | units, the panel source state, `imu.json`, the I2C bus map, modules, device-tree overlays, disk |
| Orange Pi 4 Pro | `verification_artifacts/2026-12-07-orangepi-capture/` | units, netplan, hostapd (secrets stripped), the RTK base's `lan.nft` and stream settings, the survey status without coordinates, `rtk-base-configure` itself |

## Rules

- **Secrets never enter a capture.** Wi-Fi and SAE passphrases, NTRIP credentials, API keys and
  panel passwords are replaced with `<redacted>`. Environment files are captured as key names
  with the values removed.
- **No coordinates.** The RTK base's survey and fixed-position records are root-only and are not
  committed; only counts, accuracy and status are recorded.
- **The files are verbatim otherwise.** `pyproject.toml` keeps `verification_artifacts` out of
  `ruff`, because the formatter would rewrite evidence.
- **No tokens or keys in names.** A capture folder is named for the board and the date.

## Reading one

Each folder's `README.md` says which file holds what. A quick check of the Pi 5's units before
touching it (only its capture has a `units.txt`):

```bash
ls verification_artifacts/2026-12-07-pi5-capture/
diff -w <(ssh kp@192.168.1.60 'systemctl list-unit-files --no-legend "lawnberry*" "wifi*" "gps*" "halow*" "rtk*"') \
  verification_artifacts/2026-12-07-pi5-capture/units.txt
```

The 2026-12-07 captures are the baseline for the completion work in
`plan/2026-12-04-completion/`; the findings that mattered are in `RESULTS.md` beside it.
