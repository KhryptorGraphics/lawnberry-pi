# RTK Base Station Runbook: Waveshare LC29H(BS) HAT on Orange Pi

## As installed on the Orange Pi (2026-11-22)

State: prepared, **not working yet**. The module has never answered on the serial port, so nothing
below has been exercised with real data.

| Item | Value |
|---|---|
| Host | Orange Pi 4 Pro, `orangepi@192.168.1.140` (WiFi) |
| Serial port | `/dev/ttyS7` = UART7 on header pins 8 and 10, enabled with `uart7` in `/boot/orangepiEnv.txt` (backup beside it) |
| Service | `rtk-base.service`: `str2str`, the only owner of the port, serving NTRIP mountpoint `LAWNBASE` on port 2101 and a raw copy on port 5015 |
| Auto set-up | `rtk-base-autoconfig.timer` runs `/usr/local/sbin/rtk-base-configure` every 3 minutes until the module answers, then stops for good (`/var/lib/rtk-base/configured`) |
| What it sets | survey-in, 3600 s, 15.0 m limit; RTCM MSM7, 1005 and ephemeris on; saved to the module |
| Files | `systemd/rtk-base/` in this repository |

Measured: zero bytes from the module at 4800 to 921600 baud, and no reply to `$PQTMVERNO*58`. The
base variant sends nothing until asked and may send no RTCM without an antenna, but it should answer
a version query. The likely cause is the HAT's jumper block: **B routes the module to the 40-pin
header, A to USB**. Also check that the HAT's power LED is lit.

Once it answers (`sudo rtk-base-configure --status` prints the module version):

1. Outdoors with the antenna attached, the survey runs by itself. Check for data with
   `timeout 5 nc 127.0.0.1 5015 | xxd | head` (RTCM frames start `d3 00`).
2. On the Pi 5: `sudo rtk-source base` switches the mower from the public caster to this base;
   `sudo rtk-source public` switches back; `sudo rtk-source show` says which is in use.
3. A surveyed position moves a little on every survey. For a repeatable map, after one long survey
   lock it: `sudo rtk-base-configure --lock X Y Z` (ECEF metres), then leave the base where it is.

Not decided: survey length (Waveshare shows 3600 s, Quectel staff recommend 43200 s for a permanent
base). The Orange Pi also needs its HaLow card before it can serve the mower away from WiFi.


Goal: centimetre-level RTK on the mower. The base (LC29H(BS)) sends RTCM3 corrections
to the mower's rover (LC29H(DA)). Status of this document: written from vendor documents
on 2026-11-22, **not yet run against the hardware**. Items marked UNVERIFIED must be
checked on the bench before they are relied on.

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
3. Base streams RTCM 1005 + MSM + ephemeris at 115200 baud to the Orange Pi, which
   forwards it to the mower.
4. Rover GGA fix quality reads 4 (RTK fixed) in the mowing area.

## 2. Bench checks (indoors, antenna optional)

1. HAT jumper: yellow jumper at **B** for the 40-pin header UART, **A** for the USB port
   [WIKI]. Factory position and position C are not described on the wiki: look at the
   board before powering. Reading [SCH], the 4x2 header J1 can also bridge the USB
   bridge to the 40-pin header (probably "C"); with the jumper at B the USB port is
   not connected to the module, so USB and header cannot both talk to it at once.
   Power: 5 V from header pins 2/4 or USB, under 40 mA [WIKI].
   Header pins used [SCH]: 8/10 UART, 3/5 I2C, 7 (BCM4) WAKEUP, 12 (BCM18) PPS,
   13 (BCM27) WI/RES (reserved). Keep those GPIOs free on the Orange Pi. RESET is only
   on the push button.
2. Serial: 115200 baud default [WIKI]. Frame format (8N1) is not stated in the
   documents read; 8N1 is assumed.
3. Orange Pi: enable the UART that lands on header pins 8/10 (board-specific overlay,
   UNVERIFIED for this board) and make sure no serial console is attached to it.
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
Whether the PAIR settings survive a power cycle is UNVERIFIED: [BS-SPEC] says
`$PQTMSAVEPAR` saves "configurations set via $PQTM commands". If they do not survive,
have the Orange Pi service re-send the three PAIR commands at start.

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
   Example from the spec: `$PQTMCFGSVIN,W,2,0,0.0,-2472446.4619,4828304.1363,3343730.2653*34`
6. `$PQTMSAVEPAR*5A`, then power-cycle ("Reset the module after executing this command"
   [BS-SPEC p.9]).
7. After the power cycle, `$PQTMCFGSVIN,R*26` must return mode 2 with the same X/Y/Z.
8. Store X/Y/Z in this repo's configuration notes so the base can be restored after a
   `$PQTMRESTOREPAR*13` or a module replacement.

A self-surveyed position is only accurate to roughly a metre in absolute terms (one
user reported 1.3 m after 24 h on an LC29HEA,
<https://forums.quectel.com/t/difference-in-position-accuracy-between-lc29h-bs-and-lc29h-da-in-bs-mode/31115>). That offset is constant, so the
mower's position relative to the base, and therefore relative to a map recorded with
this same base position, is still centimetre-level. It matters only if maps come from
an outside source (survey data, satellite imagery).

## 5. Corrections to the mower

- The DA rover accepts 1005/1006 and MSM4/MSM5/MSM7 [APP ch. 3.1]. Send it the base
  stream unmodified.
- Base-to-rover distance: Quectel says no more than 15 km [APP]; Waveshare says under
  50 km [WIKI]. A yard is far inside either.
- Transport from the Orange Pi to the mower (NTRIP caster, TCP, or the HaLow link) is a
  project decision and is not covered by the vendor documents.

## 6. Acceptance test

1. Capture 60 s of base output and decode it (RTKLIB or pyrtcm): 1005 present with the
   locked coordinates, MSM for each constellation (1 Hz per the [HW] feature table),
   ephemeris present.
2. Rover outdoors: GGA quality goes 1 -> 5 (float) -> 4 (fixed) within a few minutes.
3. Park the mower on a marked spot, power-cycle **both** base and rover, return to the
   spot: the reported position must repeat within a few centimetres. This is the test
   that proves the fixed base position is doing its job.

## 7. Still to confirm on the hardware

- Factory jumper position and what position C does.
- Default RTCM set out of the box (query with the three PAIR get commands).
- Whether 1005 is emitted before the position is valid.
- Whether mode 1 restarts a survey at every power-up.
- Whether PAIR settings persist after `$PQTMSAVEPAR`.
- A restart command for the BS: `$PAIR023*3B` is used by a forum user [F-43868] but is
  not in [BS-SPEC] or [SERIES]; a power cycle is the documented route.
- Whether the module emits RTCM with no antenna attached.
