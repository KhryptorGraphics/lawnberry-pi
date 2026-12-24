# IMU: Sense HAT (LSM9DS1), and the BNO085

The IMU is the LSM9DS1 of a Raspberry Pi Sense HAT. It was fitted to the Pi 5 on 2026-12-04
(`imu.transport: lsm9ds1-i2c`) and moved to the Libre Alta on 2026-12-07; the Pi now reads its
stream (`imu.transport: remote-udp`, `imu-on-the-alta.md`). What was measured on the Pi is in
"Sense HAT (LSM9DS1)" below. The rest of this page is about the BNO085, the alternative on UART4:
**nothing about the BNO085 has been run against the sensor.** Its driver is correct by
construction and by test against the datasheet's example frame and hand-built frames;
every BNO085 statement that depends on the real board is marked UNVERIFIED.

Code: `backend/src/drivers/sensors/bno085_driver.py` (transports, staleness,
reader thread), `backend/src/drivers/sensors/lsm9ds1.py` (LSM9DS1 registers and the tilt
filter), `backend/src/drivers/sensors/bno085_rvc.py` (UART-RVC parser, mounting math).
Tests: `tests/unit/test_bno085_driver.py`, `tests/unit/test_lsm9ds1.py`.

## What the backend reports

| Situation | `read_orientation()` | driver `status()` | `GET /api/v2/tractor/state` |
|---|---|---|---|
| fresh sample (younger than `stale_after_s`, default 0.5 s; 0.2 s in the shipped config) | roll, pitch, `yaw_relative`, accel | `source: real` | `tilt.source: "real"`, `tilt_protection_active: true` |
| no transport configured, device node absent, library missing, sensor silent, sample stale | `None` | `source: unavailable` + `detail` | `tilt.source: "unavailable"`, `tilt_protection_active: false` |
| `SIM_MODE=1` | synthetic | `source: simulated` | `tilt.source: "simulated"` |

There is never a 0.0 standing in for a missing value, and a stale sample is
never handed out again: the tilt cutoff would read a frozen level mower.
The `detail` is in the journal (`IMU unavailable: ...`, one line each time
the cause changes; the tilt monitor adds its own single `Tilt sensor is not
reading` line) and in the telemetry `imu.detail` field.

The tractor state shows `real` only while the tilt monitor is running (it starts with the
tractor platform enabled or not); the monitor polls the IMU at 20 Hz.

## Sense HAT (LSM9DS1)

The HAT's LSM9DS1 answers at I2C 0x6A (accelerometer and gyroscope) and 0x1C
(magnetometer) on bus 1. On the Pi the HAT's ID EEPROM loaded the `rpi-sense` overlay, which
turned I2C1 on although `config.txt` has `dtparam=i2c_arm=off`. The Pi's driver
(`lsm9ds1-i2c`) checks `WHO_AM_I` (0x68) before writing anything, then sets 119 Hz, 500 dps,
+/-4 g and block data update. On the Alta `alta_imu` reads the chip instead, at 119 Hz,
245 dps and +/-2 g by default (`imu-on-the-alta.md`).
The magnetometer is not used: next to an engine and a steel deck, uncalibrated, it is not
a heading.

The chip gives rates and specific force, not angles; `lsm9ds1.TiltFilter` turns them into
roll, pitch and a relative yaw:

- the gyroscope carries the tilt from one sample to the next, so a tip-over shows at once;
- the accelerometer, low-passed and used only while it reads within 0.1 g of 1 g, pulls
  the tilt back to gravity (time constant 2 s once the gyroscope offset is known, 0.1 s
  before), so a second of braking moves the estimate by about 2 deg, not 6;
- the gyroscope's zero-rate offset is learned from any 1 s window in which the board is
  still. Until then `calibration_status` is `gyro_offset_unknown` and there is no yaw;
  after it, `gyro_offset_estimated` and a `yaw_relative` (`heading_reference:
  "power_on"`), never a `yaw`;
- a gap of more than 0.1 s between two samples (a stalled reader) or a reopened bus starts
  the filter again: the offset is learned anew and the yaw counts from a new zero under a
  new reference (`filter_restart_1`, `filter_restart_2`, ...), so the heading estimator
  drops its offset instead of taking the jump to the new zero for a turn. Over the Alta's
  stream the reference is `alta_<boot_id>_<epoch>` instead.

Measured on the Pi 5 bench, 2026-12-04, the HAT at rest in whatever pose the Pi stands in on
the bench (no mounting set), 75 s through the repository's driver
(`plan/2026-12-04-completion/RESULTS.md`):

| Quantity | Value |
|---|---|
| first reading after start | 0.06 s |
| gyroscope offset learned after | 2.0 s; offset (3.55, 4.19, -1.88) dps |
| roll, pitch | 103.8 deg (sd 0.19), -46.8 deg (sd 0.04): the board's own pose, no mounting set |
| specific force | 9.51 m/s^2 (0.97 g) |
| sample age, worst | 0.012 s |
| relative yaw drift | 0.15 deg/min over 73 s |
| samples refused as "not gravity" | 0 |

Not measured, all of it on the mower: the mounting (`imu.mounting` is the identity
placeholder), the tilt cutoff on the machine, and whether an idling engine leaves a still
window at all. If it does not, the offset is never learned: roll and pitch are still
reported, corrected toward gravity with the short 0.1 s constant (30 dps of offset then
costs about 3 deg), and there is no yaw. A smooth, steady rotation through the first still
window would be learned as offset.

While it sat on the Pi, the HAT shared GPIO3, GPIO8, GPIO23 and GPIO25 with the HaLow card and
the ToF XSHUT (`docs/tractor-platform.md`, Open decisions, row 18). Bench check (the journal on
the Pi; `i2cdetect` on the Alta, where the HAT is now):

```bash
journalctl -u lawnberry-backend -b | grep -i -E "imu unavailable|tilt sensor is not reading"
i2cdetect -y 1   # 1c, 46, 5c, 5f and 6a answer
```

Expected: no `IMU unavailable` line, and the telemetry `imu` block with `source: "real"`,
roll and pitch, `calibration_status: "gyro_offset_estimated"` a few seconds after start.
When the Alta's stream stops, the detail ends `(no datagram from the Alta IMU node)`
(`runbooks/imu-stream.md`). With a HAT on the Pi (`lsm9ds1-i2c`), `no LSM9DS1 at 0x6a on
/dev/i2c-1 (WHO_AM_I reads ...)` means another chip answers there, and `/dev/i2c-1 not
present` that the HAT's overlay did not load (HAT not seated, or its ID EEPROM not read at
boot).

## Transports

Set in `config/hardware.yaml`, section `imu:`. The driver opens **only** the
exact configured device, only if the node exists, and never falls back from one
transport to another.

| `transport` | Wire protocol | Needs | Gives |
|---|---|---|---|
| `remote-udp` | the Alta's sealed datagrams over the cable, 50 Hz (`imu-on-the-alta.md`); **in use** | the controller link key | roll, pitch, relative yaw, acceleration |
| `lsm9ds1-i2c` | a Sense HAT on the Pi's own I2C | `smbus2`, `/dev/i2c-<bus>` | roll, pitch, relative yaw, acceleration |
| `uart-rvc` | UART-RVC, 115200 8N1, 100 Hz, sensor talks unprompted | pyserial (installed) | roll, pitch, yaw relative to power-up, acceleration. No accuracy/calibration field exists in this mode. |
| `uart-shtp` | SH-2/SHTP over UART, 3 000 000 baud | `adafruit_bno08x` (in the `hardware` extra of `pyproject.toml`) | rotation vector (quaternion) -> roll, pitch, yaw; acceleration |
| `i2c` | SH-2/SHTP over I2C, 0x4A or 0x4B | `adafruit_bno08x`, `/dev/i2c-<bus>` | same as `uart-shtp` |

Without the library the SH-2 transports report `unavailable` with detail
`adafruit_bno08x not installed`. The SH-2 path is written against the library's
API as read from its source (adafruit-circuitpython-bno08x 1.3.3:
`BNO08X_UART(uart)`, `BNO08X_I2C(bus, address=)`, `enable_feature(
BNO_REPORT_ROTATION_VECTOR)`, `.quaternion` = (i, j, k, real)) and tested against
a fake with that surface. It has never talked to the real library or chip.
The library's UART class only calls `read`, `write` and `in_waiting` on the
port, all of which pyserial's `Serial` has; whether it keeps up at 3 Mbaud from
Python on the Pi is UNVERIFIED.
Calibration/accuracy is not read on this path (the library's
`calibration_status` sends a command on every call); it is reported as null.

### The chip decides the UART mode, not the config

The BNO08x samples its PS1/PS0 pins at reset (Hillcrest *BNO080 Datasheet*
1000-3927 v1.3, figure 1-5):

| PS1 | PS0 | Interface |
|---|---|---|
| 0 | 0 | I2C |
| 0 | 1 | UART-RVC |
| 1 | 0 | UART (SHTP) |
| 1 | 1 | SPI |

**Nobody has checked how this board is strapped.** `spec/hardware.yaml` says
UART4 at 3 000 000 baud, which implies PS1=1, PS0=0 (SHTP): `transport: uart-shtp`.
(The shipped config is `remote-udp`, the Alta's HAT.) If the board is strapped for RVC, set
`transport: uart-rvc` and `baud: 115200`. On the Adafruit breakout PS0 and PS1
are solder jumpers on the back, both open (= I2C) as delivered - UNVERIFIED for
the board on the mower.

### UART-RVC frame (verified against the datasheet)

Source: Hillcrest *BNO080 Datasheet* 1000-3927 v1.3, section 1.3.5.2, figure
1-25 (fetched from `cdn.sparkfun.com/assets/1/3/4/5/9/BNO080_Datasheet_v1.3.pdf`).
The `adafruit_bno08x_rvc` 1.0.24 source parses the same layout
(`unpack_from("<BhhhhhhBBBB")` after the header, checksum `sum(frame[0:16]) % 256`).

| Bytes | Field |
|---|---|
| 0-1 | header `0xAA 0xAA` |
| 2 | index, 0-255 |
| 3-4 | yaw, int16 LE, 0.01 deg, +/-180, rotation about Z **since reset** |
| 5-6 | pitch, int16 LE, 0.01 deg, +/-90, about Y |
| 7-8 | roll, int16 LE, 0.01 deg, +/-180, about X |
| 9-14 | acceleration X, Y, Z, int16 LE, mg |
| 15-17 | reserved, zero |
| 18 | checksum: bytes 2..17 summed, modulo 256 |

The datasheet's example `AA AA DE 01 00 92 FF 25 08 8D FE EC FF D1 03 00 00 00 E7`
(yaw 0.01, pitch -1.10, roll 20.85, accel -371/-20/977 mg) is a test fixture.
The parser resynchronises on a bad header or checksum by dropping one byte and
searching for the next `AA AA`; `rejected_frames` counts bad checksums.

## Heading: the IMU's yaw is not one

- UART-RVC yaw is relative to where the sensor pointed at power-up
  (`heading_reference: "power_on"`).
- The SH-2 rotation vector is magnetometer-referenced, but its sign convention
  on this mount and its calibration are unchecked
  (`heading_reference: "magnetic_unverified"`).

In both cases the value is published as `yaw_relative`, and `ImuReading.yaw`
stays null: a relative yaw used as a heading would steer the mower by an
arbitrary offset. Navigation takes its heading only from
`nav/heading_estimator.py` (`heading-and-fix-rules.md`): the relative yaw plus
an offset learned from the GPS course, or the course itself while driving
straight. With neither there is no heading, and a mission refuses to drive
(`HEADING_UNAVAILABLE`).

## Mounting orientation - UNVERIFIED

The board's axes relative to the mower are unknown. `imu.mounting` names, for
each mower axis (x forward, y left, z up), the sensor axis that points along it:

```yaml
mounting: { x: "+x", y: "+y", z: "+z" }   # identity: a placeholder, not a measurement
```

It must be a rotation (each sensor axis once, right-handed); anything else is
refused and the IMU reports `unavailable` with the reason. The remap is applied
to the rotation itself, not by swapping angles, so a board on its side or
upside down is handled.

**Until the owner tilts the mower and watches the read-out, roll/pitch signs and
axes are unverified.** What that means for the tilt cutoff, which trips on
`max(|roll|, |pitch|) >= limit`:

| Mounting error | Effect on the cutoff |
|---|---|
| roll and pitch swapped | none (it takes the larger) |
| sign of roll or pitch wrong | none (it takes the magnitude) |
| board turned a quarter or half turn about the vertical | none (that is a swap and/or sign) |
| board turned about the vertical by something else (e.g. 45 deg) | **under-reads**: a 30 deg roll shows as about 21 deg on each axis; the cutoff trips late |
| board not parallel to the deck (on edge, tilted bracket) | **wrong**: the real tilt axis lands partly or wholly on yaw, so a rollover may not trip, or level reads as tilted |
| board upside down | level reads as 180 deg roll: trips immediately and always |

In UART-RVC mode a board mounted with the sensor's X axis vertical sits at the
Euler singularity (pitch +/-90) and cannot be remapped reliably: mount it with
the sensor's Z axis vertical (up or down), or use SH-2.

## Wiring, as `spec/hardware.yaml` states it

- BNO085 on UART4: header pin 32 = TXD4 (GPIO12, Pi -> sensor RX), header pin
  33 = RXD4 (GPIO13, sensor TX -> Pi). `preferred_baud: 3000000`.
- UART-RVC only needs sensor TX -> Pi RXD4 (pin 33); the sensor ignores its RX.
- Header pin 32 / GPIO12 has this one role since ruling R24 (2026-12-04) removed the unused
  ToF interrupt rows from the spec.
- I2C (SH-2 at 0x4A/0x4B) cannot use the header's I2C1 on this Pi: `/boot/firmware/config.txt`
  has `dtparam=i2c_arm=off`, because GPIO3 is the HaLow card's WAKE line (`tractor-platform.md`,
  open decision 17). The Pi's software bus is bus 3 (`i2c_bus: 3`).

## What only the owner can do

Observed on the Pi (2026-11-22): only `/dev/ttyAMA0` (GPS, owned by
`rtk-gps-bridge`) and `/dev/ttyAMA10` (debug) exist; no UART4 overlay is
enabled; `adafruit_bno08x` is not in the venv. Read on 2026-12-24: `uart4-pi5` is
in its `config.txt`, `/dev/ttyAMA4` exists and the venv has `adafruit_bno08x`; the
sensor has still never been read. On another Pi:

1. **Enable UART4.** Add to `/boot/firmware/config.txt`:

   ```
   dtoverlay=uart4-pi5
   ```

   The overlay name is verified against this Pi's own
   `/boot/firmware/overlays/README` ("Name: uart4-pi5 - Enable uart 4 on GPIOs
   12-13. Pi 5 only") and `uart4-pi5.dtbo` is present. Do **not** use plain
   `uart4` (BCM2711 only, GPIOs 8-11). No overlay enabled in that `config.txt`
   claims GPIO12/13 (`halow-dw` takes SPI0 plus GPIO5 and GPIO25, read from the
   overlay itself). The port appears as `/dev/ttyAMA4` (check with `ls /dev/ttyAMA*`
   and put the real name in `imu.device`). UNVERIFIED: that no running process drives
   GPIO12/13 (`pinctrl` is not installed on the Pi, so the live pin state was not read).
2. **Cold power cycle** the Pi (power off, wait, power on). Never a warm reboot:
   the HaLow radio host does not survive one.
3. For SH-2 (`uart-shtp`) only: the library is in the `hardware` extra
   (`uv sync --all-extras`).

## Checking the strapping

With the backend stopped (a second reader on the port steals bytes), listen at
115200:

```bash
/apps/lawnberry-pi/.venv/bin/python - <<'EOF'
import serial
d = serial.Serial("/dev/ttyAMA4", 115200, timeout=2).read(190)
print(len(d), "bytes,", d.count(b"\xaa\xaa"), "RVC headers:", d[:38].hex(" "))
EOF
```

- about 190 bytes with about 10 `aa aa` headers, 19 bytes apart: the board is in
  **UART-RVC**. Use `transport: uart-rvc`, `baud: 115200`.
- nothing, or noise without a 19-byte rhythm: not RVC. Either SH-2 at 3 Mbaud
  (`transport: uart-shtp`), or the board is strapped for I2C/SPI, or the wiring
  is wrong. Looking at the PS0/PS1 jumpers is the direct check.

All of this is UNVERIFIED on the mower's board.

## Bench verification

After the overlay, the power cycle, the BNO085's `transport` in `config/hardware.yaml` and a
backend start:

```bash
journalctl -u lawnberry-backend -b | grep -i -E "imu unavailable|tilt sensor is not reading"
curl -s http://127.0.0.1:8081/api/v2/tractor/state | python3 -m json.tool | grep -A8 '"tilt"'
```

Expected, mower **level** on flat ground: neither line in the journal;
`"source": "real"`, `tilt_protection_active: true`, `roll_deg` and `pitch_deg`
both within a couple of degrees of 0, `age_s` well under 1.

Expected, mower **tilted**: lift the left wheels about 10 deg and `roll_deg`
moves by about 10 while `pitch_deg` stays put; raise the front and `pitch_deg`
moves while `roll_deg` stays put. Unplug the sensor: within a second the state
goes back to `"source": "unavailable"`, `tilt_protection_active: false`.

If instead you see `unavailable`, the journal's detail says which step failed:
`/dev/ttyAMA4 not present` (overlay/power cycle), `adafruit_bno08x not
installed`, or `no valid ... data from the sensor (check the PS0/PS1 strapping,
wiring and baud)`.

## Mounting calibration procedure

Blade off, engine off, mower on level ground.

1. Level: note roll and pitch. Both should be near 0. If one is near +/-90 or
   +/-180 the board is not flat with Z up: fix `mounting` first (step 4).
2. Lift the **left** side about 10 deg. The mower's roll must change by about
   10 and pitch by almost nothing. If pitch moved instead, x and y are swapped.
3. Lift the **front** about 10 deg. Pitch must change by about 10, roll by
   almost nothing. If both moved by about 7, the board is turned 45 deg about
   the vertical: remount it square to the mower; `mounting` only expresses
   quarter turns.
4. Write the `mounting` that makes steps 1-3 come out right, restart the
   backend, repeat 1-3.
5. Sign convention to settle on and record here once measured (UNVERIFIED which
   way the sensor reports): this project has not yet fixed whether "left side
   up" is positive or negative roll. The cutoff does not care; the display and
   any later use of the angles do.
6. Tilt past the limit in `config/limits.yaml` (`tilt_threshold_degrees`, 30)
   with the blade relay observed: the tilt interlock must latch.
