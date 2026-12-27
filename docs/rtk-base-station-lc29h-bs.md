# RTK Base Station: Waveshare LC29H(BS) receiver

Goal: centimetre-level RTK on the mower. The base (LC29H(BS)) sends RTCM3 corrections
to the mower's rover (LC29H(DA)). Status of this document: written from vendor documents
on 2026-11-22. The receiver has since run on the Orange Pi 4 Pro, and on the Pi Zero 2 W since
2026-12-09; the procedure the tools follow is [`runbooks/rtk-base.md`](runbooks/rtk-base.md).
Its antenna has been unplugged since 2026-12-23, while the base moves. Items marked UNVERIFIED
must be checked on the bench before they are relied on.

Sources:

- [BS-SPEC] Quectel LC29H(BS) GNSS Protocol Specification V1.0
  <https://www.waveshare.net/w/upload/b/b4/Quectel_LC29H%28BS%29_GNSS_Protocol_Specification_V1.0.pdf>
- [WIKI] <https://www.waveshare.com/wiki/LC29H(XX)_GPS/RTK_HAT>
- [SCH] <https://files.waveshare.com/wiki/LC29H(XX)-GPS-RTK-HAT/LC29H(XX)_GPS_RTK_HAT_Sch.pdf>
- [SERIES] Quectel LC29H Series & LC79H(AL) GNSS Protocol Specification V1.3 (forum-hosted)
  <https://forums.quectel.com/uploads/short-url/gJTnPOK8MkEJIgLFR7QgjvrpUey.pdf>
- [HW] Quectel LC29H Series Hardware Design V1.3
  <https://forums.quectel.com/uploads/short-url/u7fE3GaEAynRmZ3J7ihhjXrwxTF.pdf>
- [APP] Quectel LC29H(BA,CA,DA,EA) DR&RTK Application Note V1.5
  <https://forums.quectel.com/uploads/short-url/jY1yx4elee34iZdJmNsKJZ3dLu2.pdf>
- [F-43868] <https://forums.quectel.com/t/lc29h-bs-problem-with-survey-of-basestation/43868>
- [F-29429] <https://forums.quectel.com/t/rtk-between-lc29h-da-and-lc29h-bs/29429>
- [F-50906] <https://forums.quectel.com/t/lch29hbs-no-reply-from-survey-in-status-command/50906>
- [F-34454] <https://forums.quectel.com/t/lc29h-bs-after-survey-done-cannot-show-the-coordinates/34454>

## 1. What "done" looks like

1. Base antenna fixed outdoors with open sky, never moved again.
2. Base holds a **fixed ECEF position (mode 2)** saved to flash, so the position is
   identical on every boot. A fresh survey on each boot gives a slightly different
   position each time, which shifts every mower map and boundary by the same amount.
3. The receiver sends RTCM 1005 + MSM + ephemeris at 115200 baud to the Pi Zero, which
   serves it on TCP 5017 to the mower.
4. Rover GGA fix quality reads 4 (RTK fixed) in the mowing area.

## 2. Bench checks (indoors, antenna optional)

1. HAT jumper: **A** selects the USB receiver path, **B** selects the header UART
   [WIKI]. The deployment uses **A** with a data-capable USB cable. **B**
   works on a board whose header UART is free: on the Pi Zero 2 W the LC29H(BS) answers
   `$PQTMVERNO` on `/dev/ttyS0` at 115200 baud (firmware `LC29HBSNR11A01S,2023/02/13`). On the
   Seeed WM1302 carrier of that board the onboard L76K GPS shares header pins 8/10 and must be
   held in reset first (GPIO25, header pin 22, driven high; `pinctrl get 25` reads `op -- -- | hi`). The base role owns that line: `RTK_BASE_UART_HOLD_GPIO=25` in `/etc/rtk-base/receiver.env` makes `install_services.sh --role rtk-base` write `gpio=25=op,dh` in its own `lawnberry rtk base` block of `/boot/firmware/config.txt` (effective at boot), and the unit refuses to start unless the pin reads output-high. The
   earlier note that B on the Orange Pi "returned only `fb fc fe`" was that L76K, which talks
   9600 baud NMEA, read at 115200 baud, not a fault of the receiver. Position C remains
   unverified. Do not use USB and the header as competing receiver paths. Power: 5 V from header pins 2/4 or USB,
   under 40 mA [WIKI]. Header pins used [SCH]: 8/10 UART, 3/5 I2C, 7 (BCM4) WAKEUP,
   12 (BCM18) PPS, 13 (BCM27) WI/RES (reserved). Keep those GPIOs free on the host board.
   RESET is only on the push button.
2. Serial: 115200 baud default [WIKI]. Frame format (8N1) is not stated in the
   documents read; 8N1 is assumed.
3. USB host: with both J1 jumpers at A, connect USB and require exactly one
   CP210x `/dev/serial/by-id/...-if00-port0` device (the HAT's bridge is a
   CP2102N). No path is written anywhere: with `RTK_BASE_RECEIVER` empty, as
   installed, the base finds the one CP210x bridge (USB 10c4:ea60) and opens it
   by that by-id name; with none or several it says so and does not start. The
   name carries the bridge's serial number, so a replacement is not silently
   substituted: a fixed-position record made on the old bridge refuses the new one
   until a new survey and lock. The unit waits up to 60 seconds for the receiver
   (`rtk-base-configure --find-receiver 60`), so it does not depend on
   enumeration as ttyUSB0 or ttyUSB1. After any USB change, check what
   `rtk-base-configure --find-receiver` prints. The scoped udev rule restarts the
   service when a CP210x bridge is replugged; do not assume that replugging alone
   preserves a valid fixed-position record. The header UART7 was enabled
   separately as a diagnostic: its live DT uses `function=s_uart0` on PL6/PL7 and
   it has no console, but B did not produce a valid LC29H(BS) reply and is not the
   deployed receiver path.
   The receiver's device is the one setting `RTK_BASE_RECEIVER` in `/etc/rtk-base/receiver.env`
   (empty by default: the one bridge; `/dev/ttyS0` for position B on the Zero), read by the unit
   and by `rtk-base-configure`; the udev rule restarts the base only when it is empty or names a
   by-id path.
   The `rtk-base.service` unit holds the receiver with RTKLIB `str2str` and
   publishes raw RTCM3 on TCP 5017; an NTRIP caster is added only if netpanel's RTK base tab
   configures one (`/etc/rtk-base/stream.json`), and there is no TCP 5015.
4. Link test, works without a fix: send `$PQTMVERNO*58`, expect
   `$PQTMVERNO,LC29HBS...` [BS-SPEC p.11]. The stream is otherwise binary RTCM, which
   looks like garbage in a terminal; that is normal
   (<https://forums.quectel.com/t/lc29-bs-nmea-output/29149>).
5. Record the firmware string. `LC29HBSNR11A01S,2023/02/13` is what Quectel staff
   called the latest BS firmware in 2024 [F-29429].
6. Read the current state and write it down:
   `$PQTMCFGSVIN,R*26`, `$PAIR433*3E`, `$PAIR435*38`, `$PAIR437*3A`.

Every command ends with CR LF. Checksum is the XOR of the characters between `$` and `*`.

## 3. Enable the RTCM stream (once)

```
$PAIR432,1*22      MSM7 (use $PAIR432,0*23 for MSM4; $PAIR432,-1*0F disables RTCM)
$PAIR434,1*24      1005 station position on
$PAIR436,1*26      ephemeris 1019/1020/1042/1044/1046 on
$PQTMSAVEPAR*5A    save to flash
```

Each PAIR command answers `$PAIR001,<id>,0*..` on success [BS-SPEC p.12-17].
Then power-cycle and re-read with `$PAIR433*3E`, `$PAIR435*38`, `$PAIR437*3A`.
`$PQTMSAVEPAR` saves "configurations set via $PQTM commands". On this receiver the
required PAIR settings were read back after two reboots; on another start a transient
firmware-reply failure required the guarded restore path. The service therefore runs
`--verify-fixed --restore-rtcm` before a final strict `--verify-fixed`, with
`RTK_BASE_PRE_START=1` so pre-start verification never stops its own unit. A failed
restore must not be interpreted as proof that the flags persisted.

## 4. Calibration after the antenna is installed outside

Do this once, after the antenna is in its final mount with open sky. Repeat it only if
the antenna is physically moved.

1. Start a survey (1 hour, 15 m per-sample limit):
   `$PQTMCFGSVIN,W,1,3600,15.0,0.0,0.0,0.0*23` -> `$PQTMCFGSVIN,OK*70`
   - Do **not** set the accuracy limit to 0 or 1. With 0 the survey never completes
     (Quectel staff, [F-43868], contradicting the spec text); with 1 almost no sample
     qualifies [F-29429].
   - The survey ends after it has collected `<MinDur>` qualifying samples, not after
     `<MinDur>` wall-clock seconds [F-29429], so it can take longer than an hour.
   - For the final permanent position use 12 h:
     `$PQTMCFGSVIN,W,1,43200,15.0,0.0,0.0,0.0*13` (43200 s is the module default and
     Quectel's suggestion for a long-term base [BS-SPEC p.8], [F-29429]).
2. Watch progress: `$PQTMCFGMSGRATE,W,PQTMSVINSTATUS,1,1*58`
   Output: `$PQTMSVINSTATUS,<MsgVer>,<TOW>,<Valid>,<Res0>,<Res1>,<Obs>,<CfgDur>,<MeanX>,<MeanY>,<MeanZ>,<MeanAcc>`
   with `<Valid>` 0 = invalid, 1 = in progress, 2 = valid; `<MeanAcc>` in metres [SERIES p.41].
   [SERIES] lists this message for DA/EA only; on the BS it is confirmed by forum users
   on firmware LC29HBSNR11A01S [F-50906], not by a Quectel document.
3. When `<Valid>` = 2, copy MeanX/MeanY/MeanZ from `$PQTMSVINSTATUS`; treat that as
   the source of truth. `$PQTMCFGSVIN,R*26` may not help: the Waveshare wiki shows it
   returning surveyed coordinates in mode 1, but several BS users on LC29HBSNR11A01S
   got `0.0000,0.0000,0.0000` back [F-43868]. Sanity-check the position on a map: one user's survey landed 6 km off [F-29429].
4. Turn the status message off: `$PQTMCFGMSGRATE,W,PQTMSVINSTATUS,0,1*59`
5. Lock the position (mode 2), substituting the surveyed values and recomputing the checksum:
   `$PQTMCFGSVIN,W,2,0,0.0,<X>,<Y>,<Z>*<checksum>`
   Do not paste coordinates from the protocol specification: its example is for a
   different geographic location. Use only a valid final-mount survey or an
   independently surveyed antenna-reference-point coordinate.
6. `$PQTMSAVEPAR*5A`, then power-cycle ("Reset the module after executing this command"
   [BS-SPEC p.9]).
7. After the power cycle, `$PQTMCFGSVIN,R*26` must return mode 2 with the same X/Y/Z.
   `--status` performs the checksummed firmware/mode/RTCM readback without writing
   receiver settings or local state. It requires only exclusive serial access (the
   `dialout` group on the base host) while the service is inactive; an active service
   still requires authorized stop/recheck/restore permission. Mutation and fixed-
   verification evidence requires root-only `/var/lib/rtk-base/`.
8. Store X/Y/Z only in root-only `/var/lib/rtk-base/` records on the base host,
   with firmware, serial path, survey evidence, and cold-cycle verification state.
   Do not put site coordinates or credentials in Git.
   `rtk-base-configure --lock X Y Z` requires a fresh `valid: 2` status and an exact
   match to that survey mean before it saves and reads back an accepted candidate.
   Use `--lock-arp X Y Z --arp-source 'independent survey reference'` only for an
   independently surveyed antenna reference point. Accepted candidates record their
   coordinate source and survey evidence or ARP reference. Older accepted-position
   records without that provenance are rejected by `--verify-fixed`; relock from a
   valid survey or independent ARP reference. A failed lock preserves
   the previous fixed and accepted records.
   `--verify-fixed --attest-receiver-cold-cycle` promotes it only after the
   operator has confirmed that both the base host and receiver lost power, the
   Linux boot ID changed, and the receiver reports matching mode-2 coordinates.
   Later startup checks use the promoted `fixed-verified` record. A warm reboot
   alone is not a receiver power cycle and must not promote the candidate.

The receiver was first reused in mode 2. Its fixed ECEF was read back consistently,
but it was **not independently confirmed** for the antenna phase center.
With the base and rover antennas placed side by side, the rover's independent DGPS
position differed from the base fixed coordinate by approximately 21 m horizontally
(and about 26 m in 3D). The cause is **unresolved**: a stale base coordinate, DGPS
error, or both. The antenna moving during the survey invalidates that survey, but
does not explain this side-by-side offset. That ECEF was replaced by the position of
section 5. Do not take a base position from DGPS: keep the mower on its existing external
corrections and complete a real final-mount base survey or an independently surveyed
antenna-reference-point coordinate, followed by lock and cold-cycle readback, before
any rover cutover.

A self-surveyed position is only accurate to roughly a metre in absolute terms (one
user reported 1.3 m after 24 h on an LC29HEA,
<https://forums.quectel.com/t/difference-in-position-accuracy-between-lc29h-bs-and-lc29h-da-in-bs-mode/31115>). That offset is constant, so the
mower's position relative to the base, and therefore relative to a map recorded with
this same base position, is still centimetre-level. It matters only if maps come from
an outside source (survey data, satellite imagery).

## 5. Corrections to the mower

- The DA rover accepts 1005/1006 and MSM4/MSM5/MSM7 [APP ch. 3.1]. Send it the base
  stream unmodified. The base emits 1005 (station ARP) and MSM7 1077/1087/1097/1117/1127
  for GPS/GLONASS/Galileo/QZSS/BeiDou, plus ephemeris 1019/1020/1042/1046; there is no
  1006, and 1005 alone carries the ARP the rover needs.
- Base-to-rover distance: Quectel says no more than 15 km [APP]; Waveshare says under
  50 km [WIKI]. A yard is far inside either.
- Host: the base runs on the **Pi Zero 2 W**, not the Orange Pi 4 Pro. Transport is raw
  RTCM3 on `tcp://<zero-lan-ip>:5017`; the rover is the Raspberry Pi 5 over the LAN/HaLow
  link. The backend's read-only `GET /api/v2/rtk/base` (fed by `RTK_BASE_ADDR`/`RTK_BASE_PORT`)
  reports whether that stream answers and which RTCM3 message types it carries.
- **Since 2026-12-23 the position below must not be used any more:** the base moves and needs a
  new one (runbook, "When the base moves"). As set up before the move,
  `systemd/rtk-base/rtk-base.service` was **enabled and active** on the Zero. The fixed
  position was locked and verified from the co-located LC29H(DA) rover's RTK-fixed solution
  against WardFontaine, with the ellipsoidal height from the base's own SVIN survey
  (coordinates root-only in `/var/lib/rtk-base/`, never in the repo). A 12 s capture
  decoded 131/131 RTCM3 frames with 0 CRC errors. The receiver binds `/dev/ttyUSB0` (the
  promoted record's serial path; the by-id symlink resolves to the same CP2102N).
  `systemd/rtk-base/lan.nft` uses `add table inet lawnberry_rtk` + `flush table inet
  lawnberry_rtk` because nft 1.0.6 (the Zero's version) rejects `destroy table inet …`;
  netpanel's `render_nft` emits the same pattern. The table allows loopback and the
  LAN/HaLow subnet (`192.168.1.0/24` on `br-ap`/`wlan0`) and drops other TCP 5017.
- The rover cutover is pending: measured 2026-12-09 the Pi 5 rover has `RTK_SOURCE=ntrip`,
  `RTK_BASE_ADDR` empty and GGA quality 4 on the external feed (WardFontaine). To cut over,
  set `RTK_BASE_ADDR` to the Zero's LAN IP in `/etc/default/rtk-ntrip` and restart
  `rtk-corrections`; revert if GGA quality 4 does not hold for 300 epochs within 20 min.
- Validate captures with `scripts/validate_rtcm_capture.py` and `pyrtcm==1.2.1`
  in an isolated environment.

## 6. Acceptance test

1. Capture 60 s of base output and decode it (RTKLIB or pyrtcm): 1005 present with the
   locked coordinates, MSM for each constellation (1 Hz per the [HW] feature table),
   ephemeris present. On this receiver, validated captures contain station ID 3335,
   matching ECEF, MSM7 1077/1087/1097/1117/1127 for every supported constellation,
   and ephemerides 1019/1020/1042/1046. Keep captures and
   position records root-only; do not copy them into the repository or world-readable
   temporary files. A time-bounded stream can start or end within an RTCM frame:
   resynchronize using CRC before parsing and ignore only an incomplete trailing frame.
2. Rover outdoors: GGA quality goes 1 -> 5 (float) -> 4 (fixed) within a few minutes.
3. Park the mower on a marked spot, power-cycle **both** base and rover, return to the
   spot: the reported position must repeat within a few centimetres. This is the test
   that proves the fixed base position is doing its job.

## 7. Still to confirm on the hardware

- Position C is unverified; A is the proven receiver path, B returned invalid bytes on the Orange Pi (the L76K case of section 2) and works on the Pi Zero.
- Measured defaults before restore: mode 2, 1005 enabled, MSM4 enabled, ephemerides off.
- Whether 1005 is emitted before the position is valid.
- Whether mode 1 restarts a survey at every power-up.
- Whether PAIR settings survive a full receiver power loss, rather than host reboots.
- A restart command for the BS: `$PAIR023*3B` is used by a forum user [F-43868] but is
  not in [BS-SPEC] or [SERIES]; a power cycle is the documented route.
- Whether the module emits RTCM with no antenna attached.
