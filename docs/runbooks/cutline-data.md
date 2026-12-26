# Pictures of this lawn for the cut line

1. **Mount** the Pi Camera and the antenna for good. Moved later, steps 2 to 4 start again.
2. **Lens:** record (`capture/start`, [field trials](field-trials.md)) a 9 x 6 inner-corner board of 25 mm squares moved through the whole picture, near and far, tilted about 30 degrees both ways (held flat, the lens cannot be measured and is refused). Then, on the Pi in `/apps/lawnberry-pi`:
   `.venv/bin/python scripts/camera_calibrate.py lens data/captures/NAME/frames` (`NAME.rejected` if the stop said so).
3. **Mount:** lay the board flat on level ground ahead of the mower, its long side pointing straight ahead, at two places. Measure to the board's middle from the point midway between the drive wheels:
   `.venv/bin/python scripts/camera_calibrate.py mount --board a.jpg AHEAD LEFT --board b.jpg AHEAD LEFT` (metres; pictures from a recording).
4. **Antenna and front:** `antenna_ahead_m`, `antenna_right_m` and `mower_front_m` in `config/limits.local.yaml` ([how](../coverage-and-fence.md)).
5. **Drive**, once the [field trials](field-trials.md) allow the blade: empty lawn, tall grass, straight rows. Record every mow from before the blade goes on until 15 s after it is off. A mow without a recording spoils that growth. Record a second growth another week; it is the check. Pictures fill the disk: look at `df -h` after the first minute.
6. **Label** on the [GPU machine](../gpu-machines.md), with the recordings in `DATA/captures/` and `map_configuration_v2.json` in `DATA`, the Pi's `limits.yaml`, `limits.local.yaml` and `cutline.yaml` in `config/`:
   `nice -n 19 "$(python3 -m gpu_host env training)/bin/python" -m workshop.cutline_autolabel GROWTH1 GROWTH2 --data DATA --out CACHE/mower` (two recordings of one growth: `A+B`).
   The first time it stops, names what is missing and writes `look.jpg`: read the outline of the mower off it into `camera.hidden` in `config/cutline.yaml`.
7. **Look** at `sheet.jpg` (blue cut, orange uncut) and `report.json`. Take out a picture with a person, a toy or a wrong colour: `--skip RUN:000123`, into a new folder. The pictures show the yard: keep them private.
