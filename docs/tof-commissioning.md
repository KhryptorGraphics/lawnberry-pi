# Fitting the ToF pair

The design puts two VL53L0X Time-of-Flight (laser) sensors on the front bumper: they are the
obstacle stop's own eyes (`backend/src/safety/obstacle_stop.py`), independent of the cameras. The
pair is **not on the mower yet** (2026-12-10). Everything needed to fit it is already in place, so
this is the whole procedure.

## What the software does while the pair is absent

`config/hardware.yaml` declares the block with `fitted: false`:

```yaml
sensors:
  tof_config:
    fitted: false          # true once the pair is wired
    bus: 3                 # /dev/i2c-3, the R22 software bus (GPIO22 SDA, GPIO23 SCL)
    left_address: 0x29
    right_address: 0x30
    ranging_mode: best_accuracy
    # left_shutdown_gpio: 17     # uncomment when fitted (header pin 11)
    # right_shutdown_gpio: 27    # uncomment when fitted (header pin 13)
    timing_budget_us: 200000
```

That one word decides three things, and none of them is silent:

| Surface | With `fitted: false` |
|---|---|
| I2C | nothing is opened, no XSHUT pin is driven, no error is logged |
| `GET /api/v2/health` | the `tof` sensor reads `not_fitted` and raises no level; `tof_sensors` says *declared with `fitted: false`* |
| `GET /api/v2/sensors/tof/status` | `status: "offline"`, `reason: "not fitted (...)"`, `left: null`, `right: null` |
| The obstacle guard | reads the pair as **unknown** and fails closed, so autonomous motion stays held |

The last row is the point: absence is not permission. The guard treats an unknown ToF exactly
like a blind one.

## Wiring

| Signal | Left sensor | Right sensor | Notes |
|---|---|---|---|
| VIN | 3V3 | 3V3 | the VL53L0X is a 2.8 V part; the breakout regulates |
| GND | GND | GND | common with the Pi |
| SDA | GPIO22 (header pin 15) | same bus | `spec/hardware.yaml` `pins.i2c_buses` |
| SCL | GPIO23 (header pin 16) | same bus | about 100 kHz (the overlay's default) |
| XSHUT | GPIO17 (header pin 11) | GPIO27 (header pin 13) | both sensors answer `0x29` until one is held in reset |

GPIO22 and GPIO23 have no pull-up resistors on the Pi: the bus needs the ones on the breakouts
(`deployment-guide.md`, "Software I2C bus").

Both parts leave the factory at `0x29`, so the addresses only separate after the XSHUT
sequence: hold both in reset, release the right one and move it to `0x30`, then release the left,
which stays at `0x29`. `ensure_pair_addressing()` in
`backend/src/drivers/sensors/vl53l0x_driver.py` does exactly that, and it is idempotent.

Check the bus first, with nothing running:

```bash
i2cdetect -y 3          # the Pi's software bus for GPIO22/23
```

## Enabling it

1. Wire the pair as above and check the bus: `i2cdetect -y 3` shows `29` (both sensors answer
   there until the XSHUT sequence has run; after step 4 it shows `29` and `30`).
2. Uncomment `left_shutdown_gpio` and `right_shutdown_gpio` in `config/hardware.yaml`.
3. Set `fitted: true` in the same block. A deploy replaces `config/hardware.yaml`
   ([`runbooks/deploy.md`](runbooks/deploy.md)): commit the change, or put the three keys under
   `sensors: tof_config:` in `config/hardware.local.yaml` on the Pi, which overlays it.
4. Run the commissioning check — it does the XSHUT sequence and reads three ranges per side:

```bash
cd /apps/lawnberry-pi
SIM_MODE=0 .venv/bin/python -m backend.src.cli.sensor_commands tof
```

Exit 0 means both sides answered with a range; exit 2 names the side that did not and what to
check (VIN/GND/SCL/SDA, then that side's XSHUT GPIO).

5. Restart the backend and confirm the surfaces flipped:

```bash
curl -s localhost:8081/api/v2/health | python3 -m json.tool | grep -A2 '"tof"'
curl -s localhost:8081/api/v2/sensors/tof/status
```

`tof` should read `online`, and `/api/v2/sensors/tof/status` `"status": "online"` with a
`last_distance_mm` on each side.

## Before the mower drives again

The pair is an obstacle stop, not a convenience: while its status is not `online`, autonomy is
held and the dashboard says why. Once it is online, the stopping distance still carries the
`UNVALIDATED M-43` warning in the log until it is measured on the mower at several speeds and
slopes, with a reviewer's sign-off. Only then put the numbers and `validated: true` in the
`obstacle_stop` block of `config/limits.yaml` and treat the stop as validated.

## Tests

```bash
SIM_MODE=1 pytest tests/unit/test_tof_commissioning.py tests/unit/test_unfitted_and_unavailable_sensors.py
```

They pin the shipped state (`fitted: false`), the not-fitted health mapping, the interface that
opens nothing, and the two commissioning outcomes.
