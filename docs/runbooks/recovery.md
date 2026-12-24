# Recovery: a board is unreachable, or a service will not start

Work down this list. Each step is read-only until the last.

## 1. Is the board on the network at all?

| Board | Usual address | How to confirm |
|---|---|---|
| Pi 5 | `192.168.1.60` (Wi-Fi) or `10.73.56.1` (link, from the Alta) | `ssh kp@192.168.1.60 hostname` |
| Libre Alta | `192.168.1.63` (Wi-Fi) or `10.73.56.2` (link, from the Pi) | `ssh ubuntu@192.168.1.63 hostname` |
| Orange Pi 4 Pro (HaLow AP of the Pi 5) | `192.168.1.36` | `ssh kp@192.168.1.36 hostname` |
| Pi Zero 2 W (HaLow AP of the Alta, RTK base) | `192.168.1.16` | `ssh kp@192.168.1.16 hostname`, `systemctl status rtk-base` |

`ping` from a sandboxed shell can fail with `socket: Operation not permitted` even when the
host is up. Trust `ssh` over `ping`.

## 2. The board answers but a service does not

```bash
systemctl --failed
journalctl -u <unit> -n 80 --no-pager
```

The three failures seen here, and what they mean:

| Message | Cause |
|---|---|
| `Permission denied: /etc/lawnberry/imu.json` | `/etc/lawnberry` lost `o+x`. `sudo chmod 0755 /etc/lawnberry`. |
| `cannot bind 10.73.56.1:47801` | another process holds the port, or the address is not on `eth0` (the netplan file is missing) |
| `RTK base attestation` cold-cycle error | the base has not completed its cold cycle; see `docs/rtk-base-station.md`. Nothing else starts it. |

## 3. The Pi's Wi-Fi dropped but the board is on the link

From the Alta: `ssh kp@10.73.56.1`. That is the only path into a Pi whose Wi-Fi is down. The
Pi's Wi-Fi is `wlan0` under NetworkManager (`nmcli device`); the link is `eth0` under netplan.
They are independent on purpose.

## 4. Nothing answers anywhere

Console access, or a power cycle with the network cable in and the SD/eMMC seated. After a
power cycle re-check, in this order: `eth0` carrier both sides, the link addresses, the IMU
stream (`docs/runbooks/imu-stream.md`), the backend's `/health`.

## 5. What not to do

- Do not run `netplan apply`: it drops Wi-Fi and HaLow along with the interface being fixed.
- Do not `git reset --hard` in `/apps/lawnberry-pi` before saving the local diff.
- Do not retype the link key. Copy it over `ssh` and compare only its length.
