# The RTK base station: from survey to the rover on its own base

**What it is.** The base is a Quectel LC29H(BS) on the CP2102N USB bridge of the Pi Zero 2 W
(`192.168.1.16`, `/dev/ttyUSB0`), which replaced the Orange Pi 4 Pro (`192.168.1.61`) on 2026-12-09.
Its header UART would work too (see "On the Pi Zero" below); the setting `RTK_BASE_RECEIVER` says which,
and left empty the base finds the receiver's USB bridge itself.
`rtk-base.service` republishes the receiver's raw RTCM3 on TCP 5017. The rover
is the Pi 5 (`192.168.1.60`): its `rtk-corrections.service` takes corrections from the NTRIP caster
(today RTK2go `WardFontaine`) or, when `RTK_BASE_ADDR` is set, from that stream (owner ruling R30).
The base refuses to start until its receiver holds a position that was surveyed, locked, read back
after a power loss and verified, so nothing below can start a base on a position nobody checked.

**The position is the site's secret.** Never type it into chat, a ticket, a repository file or a
command line you keep. The records live in `/var/lib/rtk-base/` (root only, `0600`). Every command
on this page prints counts, times and yes/no only; keep it that way when you copy output.

## Where things are

| What | Where |
|---|---|
| Unit, tool, udev rule (Pi Zero) | `/etc/systemd/system/rtk-base.service`, `/usr/local/sbin/rtk-base-configure`, `/etc/udev/rules.d/99-lawnberry-rtk-usb.rules`, from `systemd/rtk-base/`. The udev rule also starts the base when a CP210x USB bridge (10c4:ea60) appears, and only when `receiver.env` leaves the receiver empty (or is absent) or names a `/dev/serial/by-id/` path; with the receiver on `/dev/ttyS0` it does nothing. |
| The receiver's serial device | `/etc/rtk-base/receiver.env`: `RTK_BASE_RECEIVER=<absolute device path, or empty>` and `RTK_BASE_UART_HOLD_GPIO=<n>` (empty by default; see "On the Pi Zero"). Empty, which is what the installer writes, means the one CP210x USB bridge plugged in, by its `/dev/serial/by-id/` name (which carries the bridge's serial number); with none or several the tool says so and the base does not start. `rtk-base-configure` resolves it for every step of `rtk-base.service` (the wait for the device, both `--verify-fixed` pre-starts and the `str2str` input; `--find-receiver` prints it) and as its `--port` default, so netpanel's calls without `--port` reach the same device. The installer never replaces the file, so an earlier `by-id` line keeps working; edit it for another device (`/dev/ttyS0` for the Zero's header UART). A fixed-position record is bound to the device it was made on, so changing the receiver makes the existing record refuse (`does not match selected serial path`): survey and lock again on the new device. |
| What the base publishes | `/etc/rtk-base/str2str.env` and `/etc/rtk-base/lan.nft`. On the Pi Zero netpanel writes both from `/etc/rtk-base/stream.json` (its RTK base tab, which can also publish an NTRIP caster). The copies in the repository are the defaults for a base without netpanel; the installer never replaces a file that exists. |
| Position records | `/var/lib/rtk-base/`: `survey-started.json`, `survey-status.json`, `accepted-position.json`, `fixed-verified`, `receiver-state.json`, `last-operation.json` |
| Rover (Pi 5) | `/etc/systemd/system/rtk-corrections.service` and `/etc/default/rtk-ntrip` (`0600`), from `systemd/rtk-rover/` |

Install or refresh the files from a copy of the deployed tag (the installer needs only `systemd/`;
the acceptance validator of S5 is the one script that comes along).
Read the dry run first; `--role rtk-base` enables nothing, `--role rtk-rover` enables the two rover
units and keeps an existing `/etc/default/rtk-ntrip`. Both name the packages that are missing
(`str2str` is in `rtklib`):

```bash
git archive <tag> systemd scripts/validate_rtcm_capture.py \
  | ssh kp@192.168.1.16 'mkdir -p ~/lawnberry-systemd && tar -x -C ~/lawnberry-systemd'
cd ~/lawnberry-systemd && sudo bash systemd/install_services.sh --role rtk-base --dry-run
# then, on the Pi Zero, the same without --dry-run
```

Everything below uses the receiver's port, resolved as the base resolves it: the setting, else the
one USB bridge (without `--port` the tool does the same, so `"$PORT"` and the default are the same
device):

```bash
PORT=$(sudo rtk-base-configure --find-receiver)
echo "$PORT"
```

### On the Pi Zero (header UART, jumpers in position B): not used today, the receiver is on USB

The Zero carries a Seeed WM1302 Pi HAT with its own L76K GPS wired to header pins 8/10, the same
UART the LC29H(BS) HAT uses in position B. The L76K must be held in reset, GPIO25 (header pin 22)
driven **high**, before the receiver owns `/dev/ttyS0` at 115200 baud. **This role owns that
line.** Set both lines in `/etc/rtk-base/receiver.env`:

```
RTK_BASE_RECEIVER=/dev/ttyS0
RTK_BASE_UART_HOLD_GPIO=25
```

and run `sudo bash systemd/install_services.sh --role rtk-base` (read `--dry-run` first). With a
header-UART receiver (`/dev/ttyS0`, `/dev/serial0`), a hold GPIO and a `/boot/firmware/config.txt`
it writes its own block there, once, after saving `config.txt.bak-<date>`; a second run changes
nothing and no other block is touched:

```
# >>> lawnberry rtk base
[all]
gpio=25=op,dh
# <<< lawnberry rtk base
```

The line takes effect **at the next boot**; the installer never drives the pin. To drop the hold,
empty the setting and delete the block by hand. `rtk-base.service` only checks: with the setting
present its first pre-start fails, with a message, unless `pinctrl get 25` reads output-high
(`25: op -- -- | hi`). The default (both settings empty, the receiver on USB) writes nothing.
A HaLow installer that also sets `gpio=25=op,dh` is harmless (a duplicate line) but
is not the owner: the base must not depend on it.

## Where are we? (read-only, on the Pi Zero)

```bash
sudo python3 - <<'PY'
import json, os, subprocess

D = "/var/lib/rtk-base"
if not os.path.isdir(D):
    raise SystemExit("no records yet: nothing was surveyed or locked on this machine")
if not os.access(D, os.R_OK | os.X_OK):
    raise SystemExit("run this with sudo: /var/lib/rtk-base is root-only")

def read(name):
    try:
        with open(f"{D}/{name}") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None

def show(label, record, keys):
    if record is None:
        print(f"{label:16} (absent)")
    else:
        print(f"{label:16} " + "  ".join(f"{k}={record[k]}" for k in keys if k in record))

with open("/proc/sys/kernel/random/boot_id") as f:
    boot = f.read().strip()
started, status, accepted = (read(n) for n in ("survey-started.json", "survey-status.json", "accepted-position.json"))
show("survey-started", started, ("started_at", "duration_s"))
if status:
    status["has_fix"] = status.get("ecef_m") is not None
show("survey-status", status, ("captured_at", "valid", "observations", "mean_accuracy_m", "has_fix"))
if accepted:
    accepted["boot_changed"] = accepted.get("boot_id") != boot
show("accepted", accepted, ("accepted_at", "coordinate_source", "cold_boot_verified", "boot_changed"))
print(f"{'fixed-verified':16} " + ("present" if os.path.exists(f"{D}/fixed-verified") else "absent"))
for verb in ("is-active", "is-enabled"):
    out = subprocess.run(["systemctl", verb, "rtk-base"], capture_output=True, text=True).stdout.strip()
    print(f"{'rtk-base ' + verb[3:]:16} {out}")
PY
```

It prints only the fields named in it, so no coordinate can appear. `survey-status` is as old as the
last `--survey-status` call (`captured_at`): the survey itself lives in the receiver.

| You see | You are at | Next |
|---|---|---|
| `survey-started`, `accepted` absent | no position | S1 |
| `survey-status` `valid=1`, or `has_fix=False` | surveying | wait, poll (S1) |
| `valid=2`, `accepted` absent | survey complete | S2 |
| `accepted` with `cold_boot_verified=False` | locked, waiting for the cold cycle | S3, then S4 |
| `fixed-verified` present, `rtk-base` inactive | verified, not running | S4 |
| `rtk-base` active | streaming | S5, S6, then S7 |

## Before S1: what only the owner decides

1. **Is the antenna on its final mount, with open sky?** (owner action A2.) If not, stop here and
   keep the rover on the caster. A position locked now describes the wrong place, and the only way
   to replace it is a new survey, which also stops the base and deletes the verified position.
2. **How long a survey.** The plan uses 12 h (43200 s) for the permanent position; the receiver
   counts qualifying samples, so it can take longer. `--survey-status` reports the receiver's own
   mean accuracy; decide what is acceptable before locking, and record it. The one-hour bench
   survey of 2026-12-07 ended at 5.7 m (`plan/2026-12-04-completion/RESULTS.md`).
3. **Which source a boundary was taught on.** The rover's absolute position follows its
   correction source: under the caster it is where that base's coordinates put it, under the own
   base where this one does, and the two differ by the difference of the bases' absolute errors,
   constant for each source. A boundary or map taught on one source is offset on the other.
   Decide the source before teaching boundaries, and after any cutover or new survey look at the
   boundary on the map before mowing.

## S1. Survey (12 h)

First put the rover back on the caster if it is on the base (see Back out): this step stops the
base. Then, on the Pi Zero:

```bash
sudo rtk-base-configure --survey --duration 43200 --port "$PORT"
```

It stops the base if it is running, deletes `accepted-position.json` and `fixed-verified`, writes
the survey setting to the receiver and prints `12-hour survey started; forwarding remains stopped`.
The survey runs inside the receiver, so no process on the host has to run. The tool does not save
the survey setting to the receiver's flash, so assume that cutting power to the receiver or the
Pi Zero ends it (the receiver notes list this as unconfirmed). Do not move the antenna.

Poll every ten minutes (or press Refresh survey status in netpanel):

```bash
sudo rtk-base-configure --survey-status --port "$PORT"
```

`survey status valid=1; ...` is in progress, `no position fix yet (N observations)` means the
receiver sees no satellites (check the antenna's sky view, cable and connectors), and `valid=2` is
done. Read the numbers with the snippet above and put them in the record at the end.

## S2. Lock

The lock takes the survey mean as arguments and the tool checks it against a fresh `valid=2` read
from the receiver to a millimetre, so read the status again just before, and let the numbers go from
the file to the command without being shown:

```bash
sudo rtk-base-configure --survey-status --port "$PORT"
sudo env PORT="$PORT" python3 - <<'PY'
import json, os, subprocess
status = json.load(open("/var/lib/rtk-base/survey-status.json"))
assert status["valid"] == 2, "the survey is not complete"
subprocess.run(["/usr/local/sbin/rtk-base-configure", "--lock", *status["ecef_m"],
                "--port", os.environ["PORT"]], check=True)
PY
```

Pass: `fixed ECEF read back and saved; cold-boot verification still required`. The numbers are in
the process list of the Pi Zero for the second the tool runs. `--lock-arp` is for a coordinate
surveyed independently of this receiver; it needs `--arp-source` naming that survey.

## S3. Cold cycle (owner action A3)

Remove power from the Pi Zero, which also removes the USB power of the receiver (and the
receiver's own supply if it has one), wait at least 10 s, restore it. A warm reboot is not enough:
the tool refuses while the Linux boot ID is the one recorded at the lock, and it takes your word
that the receiver lost power too, which it cannot see. Say in the record that you did it.

## S4. Verify, start, enable

```bash
sudo rtk-base-configure --verify-fixed --attest-receiver-cold-cycle --port "$PORT"
sudo systemctl enable --now rtk-base
```

Pass: `fixed receiver state verified; coordinates retained privately`, then `systemctl is-active
rtk-base` is `active` and `ss -ltn '( sport = :5017 )'` shows a listener. The verify reads the
position back from the receiver and compares it with the lock to a millimetre. If the base is
already running the tool stops it for the read and starts it again.

## S5. The stream must carry satellites

A valid message is not an observation. On 2026-12-07 the base on `:5017` sent the station position
and MSM7 messages for five constellations, every one of them empty (no satellite in 301 messages
in 60 s, and no ephemeris message in 90 s); a rover cannot get a fix from that. The cause was
not diagnosed. `GET /api/v2/rtk/base` and the dashboard card report valid frames and their message
numbers, which an empty stream also has, so they cannot show it. Check the content:

- netpanel's RTK base tab (`http://192.168.1.16:1337`) decodes the live stream: message types,
  satellites per constellation and their carrier-to-noise values. A rover needs about five or more satellites in common with the base; GPS and at
  least one other constellation should show satellites and carrier-to-noise values.
- The acceptance check of `docs/rtk-base-station-lc29h-bs.md` section 6 on a 60 s capture: 1005
  with the locked position, MSM7 for each constellation, ephemerides. It needs `pyrtcm==1.2.1` in an
  isolated environment and keeps the capture root-only:

  ```bash
  sudo install -d -m 0700 /var/lib/rtk-base/captures
  sudo timeout 65 str2str -in tcpcli://127.0.0.1:5017 -out file:///var/lib/rtk-base/captures/accept.rtcm
  sudo <venv>/bin/python ~/lawnberry-systemd/scripts/validate_rtcm_capture.py \
    /var/lib/rtk-base/captures/accept.rtcm \
    --expected-position /var/lib/rtk-base/fixed-verified \
    --require-msm 1087 --require-msm 1097 --require-msm 1127
  ```

  It prints counts and message numbers only. Without the `--require-msm` options it asks for GPS
  (1077) alone; with them for GLONASS, Galileo and BeiDou as well. It requires an ephemeris
  message, which a receiver that tracks no satellite does not send. Delete the capture afterwards:
  it contains the position.

An empty stream is not for the rover: look at the antenna (sky view, cable, connector) before S7.

## S6. The path from the rover

On the Pi Zero, a rule must accept the rover before the drop (netpanel writes one for the private
networks; the default file accepts `192.168.1.0/24` on `br-ap` and `wlan0`):

```bash
sudo nft list chain inet lawnberry_rtk input
```

From the Pi 5, over the route the rover will use (the house LAN on the bench, HaLow in the field;
repeat S6 and S7 over HaLow before relying on it):

```bash
ip route get 192.168.1.16
timeout 5 bash -c '</dev/tcp/192.168.1.16/5017' && echo "5017 open"
```

## S7. Cut the rover over (the 20-minute rule)

Only after S5 shows satellites. On the Pi 5 set `RTK_BASE_ADDR=192.168.1.16` in
`/etc/default/rtk-ntrip` (leave `RTK_BASE_PORT` empty for 5017; keep the `NTRIP_*` lines, they are
the way back), then:

```bash
sudo systemctl restart rtk-corrections
python3 /apps/lawnberry-pi/scripts/rtk_cutover_check.py      # from the deployed tag
```

The checker reads the rover's NMEA from `127.0.0.1:5015` and passes when GGA says RTK fixed
(quality 4) with a correction age under 5 s for 300 consecutive epochs within 20 minutes; a
missing age, a float solution or a silence over 2.5 s starts the count again. It prints a progress
line every 30 s, `PASS: ...` and exit 0, or `FAIL: ...` and exit 1 at 20 minutes; exit 2 means it
could not read the NMEA stream. It prints no position.

The dashboard's RTK diagnostics page has an Own base station card for the base's stream. It reads
`RTK_BASE_ADDR` and `RTK_BASE_PORT` from the backend's own environment (`/apps/lawnberry-pi/.env`),
not from `/etc/default/rtk-ntrip`; set both there. The backend reads them at its next start. Do
not restart it on the shed Pi without physical access: it also stops the camera, and on 2026-10-06
a backend stop was followed by the HaLow radio going dark until a power cycle
(`docs/autonomy-toolchain-matrix.md`).

## After a power cut

The base starts by itself, but the receiver may not answer at first: on 2026-12-22 the Pi Zero's ignored
every check up to 86 s after the start and answered at once a quarter of an hour later. Why is not known;
restarting ModemManager, which probes the port at every start, does not cause it. `rtk-base.service`
therefore tries every half minute for about an hour (until then it gave up after 96 s and stayed down).
`systemctl status rtk-base` says `activating (auto-restart)` meanwhile. After an hour, or to skip the wait:
`sudo systemctl reset-failed rtk-base && sudo systemctl start rtk-base`, or *Start* on the panel.

## When the base is away

The rover goes on with the public station. On the Pi 5's panel (port 1337, *GPS / RTK*) switch to
the `rtk2go.com / WardFontaine` profile, or empty `RTK_BASE_ADDR` and `RTK_BASE_PORT` in
`/etc/default/rtk-ntrip` and restart `rtk-corrections`: the `NTRIP_*` keys of the last public source
stay in that file. The base's position was verified against the same station (`WardFontaine`), so
the map stays where it is. Heights may differ: the base's height is from its own survey.

Back: switch to *Own base station* on the panel once the base answers. The 20-minute rule of S7
applies, so the receiver needs a clear sky. Only if the antenna stands exactly where it was; otherwise
see "When the base moves".

Done by hand on 2026-12-22, the Pi Zero being away; the file before it is
`/etc/default/rtk-ntrip.bak-20261222-own-base`.

## When the base moves

The base cannot notice that it was moved. At a new place it starts by itself, passes every check and sends
the position that was locked at the old one; S5 and the 20-minute rule of S7 pass as well. A rover on it is
off by the distance moved, and with it the boundary. So after any move of the antenna,
however small, it needs a new position, and the map stays valid only when that comes from the rover: its
antenna beside the base's, RTK fixed on the public station the map belongs to. `scripts/rtk_base_from_rover.py`
does that. Only the height comes from the base's own survey, which is good to metres only (6.1 m off to the side
after 20 minutes on 2026-12-08).

1. The rover is on the public station (see Back out) and RTK fixed. Fix the base's antenna for good, plug it in and
   start its survey. This stops the base and deletes the old position:

   ```bash
   ssh kp@192.168.1.16 sudo rtk-base-configure --survey --duration 1200
   ```

2. Put the rover's antenna beside the base's, so that neither moves or covers the other. If their middles are some
   centimetres apart, note how far the base's lies north and east of the rover's.
3. After 20 minutes, on the Thor, in the repository:

   ```bash
   python3 scripts/rtk_base_from_rover.py --lock                       # antennas touching
   python3 scripts/rtk_base_from_rover.py --lock --offset-cm 0 12 0    # base's antenna 12 cm east of the rover's
   ```

   It asks for the base's password once, averages 5 good minutes of the rover, compares them with the survey and
   locks the position with `--lock-arp`. Without `--lock` it does all but the lock and changes nothing.
4. It prints the rest: S3 (the power cut), S4 and S7. Look at S5 and S6 before S7.

It refuses, and says what to do, when the rover is not fixed (three minutes without any fix, or no 5 good minutes
within 15), when its antenna moves, when its corrections come from anywhere but the public station, when the base's
survey is older than its last locked position, not finished or more than 15 m from the rover. The position is never
shown; it goes to the base through standard input, and is in the base's process list for the half minute of the lock.

Open since 2026-12-23: the Pi Zero's base moves for good into a printed box at a new place. Its antenna is
unplugged until then, and the position locked on 2026-12-08 must not be used any more.

## Back out

- **Rover back on the caster** (at any time, and the revert of S7 when the rule is not met in 20
  minutes): empty `RTK_BASE_ADDR` in `/etc/default/rtk-ntrip`, `sudo systemctl restart
  rtk-corrections`, then `python3 /apps/lawnberry-pi/scripts/rtk_cutover_check.py --epochs 60
  --window-s 600` to see quality 4 on the caster again. Record the failed run: its `FAIL:` line, what
  S5 showed, and `journalctl -u rtk-corrections -n 30 --no-pager`.
- **Stop the base:** `sudo systemctl disable --now rtk-base`. The udev rule starts it again when the
  receiver is plugged in, also at a boot. To keep it down take the rule away as well:
  `sudo rm /etc/udev/rules.d/99-lawnberry-rtk-usb.rules && sudo udevadm control --reload-rules` (a
  new `--role rtk-base` install puts it back). `systemctl mask` does not work here, the unit file
  itself being in `/etc/systemd/system`. A locked position is replaced by a new survey (S1), or by
  `--lock-arp` with an independently surveyed coordinate.

## If a command refuses

| Message | Meaning |
|---|---|
| `candidate promotion requires --attest-receiver-cold-cycle ...` | a locked position is waiting for S3 and S4's flag |
| `cold boot has not occurred since the position was locked` | the Pi Zero has not rebooted since the lock: do S3 |
| `no fixed-position record or accepted candidate` | nothing locked (a new survey deletes both): S1 to S3 |
| `fixed-position record does not match selected serial path` | the wrong `--port`, or the receiver (`RTK_BASE_RECEIVER`, else the one found) is no longer the device the position was locked on |
| `no receiver found: ...`, `2 CP210x USB bridges are plugged in ...` | with `RTK_BASE_RECEIVER` empty the tool wants exactly one CP210x bridge: plug the receiver in, or name its device in `receiver.env` |
| `GPIO25 is not output-high ...` (first pre-start), `no checksummed LC29HBS firmware response` on the header UART, or 9600 baud NMEA there | the carrier's L76K GPS is not held in reset and is talking on the receiver's pins: check `pinctrl get 25` reads output-high (`op -- -- | hi`), that `/boot/firmware/config.txt` holds the `lawnberry rtk base` block, and reboot after adding it. The base fails its start check and serves nothing until the receiver answers |
| `receiver ECEF does not match fixed-position record`, `receiver is not in a plausible fixed-position mode` | the receiver lost its saved position: survey and lock again |
| `expected RTCM flags are missing` | run once with `--restore-rtcm` (the unit's first pre-start step does) |
| `no checksummed PQTMSVINSTATUS received within 5 seconds` | the receiver is not surveying (it is locked) or sends nothing: expected after S2, a cable fault during S1 |
| `--lock requires valid=2 survey status` | the survey is not complete |
| `--lock coordinates do not match the completed survey mean` | the status file is stale: S2's first line again |
| the unit has failed 100 starts within two hours (about an hour of trying) | systemd stops trying; fix the cause, then `sudo systemctl reset-failed rtk-base` |

## Record (fill in; never a position)

| Item | Value | Date, by |
|---|---|---|
| Antenna on its final mount (A2) | | |
| Survey: duration set, observations, mean accuracy (m) | | |
| Lock accepted (time) | | |
| Cold cycle done, both boards lost power (A3) | | |
| Verify result | | |
| Stream (S5): satellites in GPS and in total; ephemeris seen | | |
| Cutover: start time, minutes to 300 epochs, longest correction age (s) | | |
| Result: kept on the own base, or reverted (why) | | |
