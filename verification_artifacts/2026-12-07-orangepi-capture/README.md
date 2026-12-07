# Orange Pi 4 Pro (192.168.1.61) capture, 2026-12-07

Read-only capture before any change on this board, per the completion plan (WP0.5).

| File | Content |
|---|---|
| `units-and-config.txt` | `systemctl cat` of netpanel, netpanel-ap@, netpanel-relay and rtk-base; `/etc/netpanel`; netplan (Wi-Fi passwords redacted); `/etc/rtk-base`; `lan.nft`; `stream.json` (NTRIP fields redacted); `str2str.env` (values redacted); the generated hostapd config (SAE passphrase redacted); the survey status without coordinates; unit state; listening sockets |
| `ap-profile-and-survey.txt` | `/etc/netpanel/ap/halow0.json` (passphrase redacted), survey status, `rtk-base-configure --help` |
| `rtk-base-configure.py` | copy of `/usr/local/sbin/rtk-base-configure` |

Measured: `rtk-base.service` inactive/disabled; `rtk-base-configure` refuses with
"candidate promotion requires --attest-receiver-cold-cycle"; nothing listens on :5017;
`/var/lib/rtk-base/survey-status.json` last written 06:47:45 UTC with `valid: 1`, 2465
observations, and **no survey process running** — the survey was interrupted, so a survey has to
be started again before it can reach `valid: 2`. `lan.nft` already accepts 192.168.0.0/16 on
tcp/5017 and 2101 before its drop rule.
