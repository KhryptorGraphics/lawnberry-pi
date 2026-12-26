# Recovery: a board is unreachable, or a service will not start

Work down this list. Each step is read-only until the last.

## 1. Is the board on the network at all?

The addresses are property A's; another property's are in its site file,
`/etc/lawnberry/site.env`.

| Board | Usual address | How to confirm |
|---|---|---|
| Pi 5 | `192.168.1.60` (Wi-Fi), its HaLow lease (changes) or `10.73.56.1` (link, from the Alta) | `ssh kp@192.168.1.60 hostname` |
| Libre Alta | `192.168.1.63` (Wi-Fi), its HaLow lease (changes) or `10.73.56.2` (link, from the Pi) | `ssh ubuntu@192.168.1.63 hostname` |
| Orange Pi 4 Pro (HaLow AP of the Pi 5) | `192.168.1.36` | `ssh kp@192.168.1.36 hostname` |
| Pi Zero 2 W (HaLow AP of the Alta, RTK base) | `192.168.1.16` | `ssh kp@192.168.1.16 hostname`, `systemctl status rtk-base` |

`ping` from a sandboxed shell can fail with `socket: Operation not permitted` even when the
host is up. Trust `ssh` over `ping`.

## 2. The board answers but a service does not

```bash
systemctl --failed
journalctl -u <unit> -n 80 --no-pager
```

The failures seen here or printed by a unit, and what they mean:

| Message | Cause |
|---|---|
| `Permission denied: /etc/lawnberry/imu.json` | `/etc/lawnberry` lost `o+x`. `sudo chmod 0755 /etc/lawnberry`. |
| `cannot bind 10.73.56.1:47801` | another process holds the port, or the address is not on `eth0` (the netplan file is missing) |
| `candidate promotion requires --attest-receiver-cold-cycle` or `cold boot has not occurred since the position was locked` (`rtk-base`) | the base has not completed its cold cycle: steps S3 and S4 of [`rtk-base.md`](rtk-base.md). Nothing else starts it. |
| `no receiver found: no CP210x USB bridge …` or `2 CP210x USB bridges are plugged in …` (`rtk-base`) | the base looks for exactly one receiver chip: plug the receiver in, or name its device in `/etc/rtk-base/receiver.env` (`RTK_BASE_RECEIVER=`). |

## 3. The Pi's Wi-Fi dropped but the board is on the link

From the Alta: `ssh kp@10.73.56.1`. The other path is HaLow, when that radio works: the Pi's lease
there changes, so ask over the cable (`curl -s http://10.73.56.1:8081/api/v2/halow/link`,
`addresses`). The Pi's Wi-Fi is `wlan0` and the link `eth0`, both set up by netplan and run by
systemd-networkd (`networkctl status wlan0`; there is no NetworkManager).

## 4. Nothing answers anywhere

Console access, or a power cycle with the network cable in and the SD/eMMC seated. After a
power cycle re-check, in this order: `eth0` carrier both sides, the link addresses, the IMU
stream (`docs/runbooks/imu-stream.md`), the backend's `/health`. Then re-arm what is latched
(the Controllers page; step 4 of [`deploy-alta.md`](deploy-alta.md)): without it the Pi refuses
to authorise the mower.

## 5. What not to do

- Do not run `netplan apply`: it drops Wi-Fi and HaLow along with the interface being fixed.
- Do not `git reset --hard` in `/apps/lawnberry-pi` before saving the local diff.
- Do not retype the link key. Copy it over `ssh` and compare only its length.
