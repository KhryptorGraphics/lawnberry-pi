# Coverage plans and the fence: the size of the mower

The GPS gives one position: that of its antenna. The fence has to hold the whole machine. This page
says how much room that takes, which three values to measure, what they change, and how a mow is
planned. Everything here is calculated and simulated; nothing has been driven.

## What the fence keeps

No part of the mower comes closer than `geofence_margin_m` (0.5 m) to the saved boundary or to an
exclusion zone. Closer than that while a mission drives, the E-stop latches; a start is refused when
the mower or a leg of its path would be. The sizes are those of the 77603 (manual 3473-450C, page
3-4): 152 cm cut, 182 cm wide with the discharge deflector down, 203 cm long.

**As shipped, the antenna's place is not measured.** It is then taken to be anywhere on the machine,
and the machine to face any way. The antenna stays

    2.73 m (the machine's diagonal) + geofence_margin_m + speed x geofence_reaction_s

from every edge: 3.2 m standing or turning, 3.6 m at 0.4 m/s, and 4.3 m for coverage passes. A lawn
has to be more than 8.7 m wide.

**With the antenna measured** the software knows the point the mower turns about, and with the
heading how the machine lies on the map. The figures for a measured antenna, here and below,
take the front end as measured too (`mower_front_m` 1.5 m). With that unmeasured the front
counts as the whole length: turning then needs 2.8 m from every edge, and a lawn more than
6.1 m wide.

- *Turning on the spot* it is a circle about that point: 2.4 m from every edge. A lawn has to be more
  than 5.2 m wide.
- *Driving* it is its true outline at its heading, straight ahead and in the curve its levers
  command, up to where it would have stopped. That lets it drive along an edge with the turning
  point 1.6 m from it.
- The outline is widened for a heading that is `geofence_heading_error_deg` (5) off and a position
  that is `geofence_position_error_m` (0.05) off. A heading that says itself that it is less certain
  is a missing heading: the mower holds, then pauses.
- The compass is compared with the direction of travel on every straight stretch and corrected by
  the difference. One that is more than twice the 5 degrees off is not used at all.

The code: `nav/mower_outline.py`, `nav/fence_limits.py`, `nav/outline_fence.py`.

## Measuring

Do this with the box, the tower and the antenna fitted, the deflector down, on level ground, engine
off and the key out. The first two are needed together; one alone counts as not measured.

1. **Turning point.** Mark the ground below the middle of each drive wheel. The turning point is
   halfway between the two marks. Draw the line through both marks.
2. **`antenna_ahead_m`.** Drop a plumb line from the middle of the antenna and mark the ground.
   Measure from that mark square to the line through the wheels. Ahead of the line is positive,
   behind it negative.
3. **`antenna_right_m`.** Measure along that line, from the turning point to the foot of the last
   measurement. To the right of the driver is positive, to the left negative.
4. **`mower_front_m`.** From the line through the wheels straight ahead to a plumb line at the front
   end. Not measured, the front is taken to be the whole length ahead.
5. **`mower_length_m`, `mower_width_m`, `mower_track_m`.** Over everything, including the box at the
   back and the deflector. The track is the distance between the two wheel marks.
6. **Check.** Measure from the turning point to the farthest corner of the machine. The reach the
   software uses must not be smaller:

       python -c "from backend.src.nav.mower_outline import MowerOutline; print(MowerOutline.load().reach_m)"

Write the values into `config/limits.local.yaml` (laid over `limits.yaml`; not in git, a deploy keeps
it) and restart the backend. It holds these measurements only: another key, or a size smaller than
the deck, holds the mower platform off, and the backend says which file and why. A wrong sign puts
the outline on the wrong side of the antenna: before the first mow, stand the mower with its right
side 2 m from a taught edge and compare the distance on the map with a tape.

Where the antenna sits hardly matters once it is measured: 1 m behind the turning point costs 1 %
of a small lawn and half a percent of a large one.

## How a mow is planned

- **What to mow.** No zone chosen: the whole yard, every boundary. A mowing zone drawn on the Maps
  page: only that zone. Every pass stays inside the zone; where the mower turns at its edge, its
  front sweeps up to 1.1 m past it. Exclusion zones are left out of both.
- **Antenna measured: laps, then rows.** One or two laps along every edge and round every bed, then
  the rows. The rows end where the mower can turn on the spot; the laps cut what lies outside. Beside
  the fence the mower drives at 0.24 m/s, never turns on the spot, and keeps its left side to the
  fence: the grass goes inwards. The mow begins with a straight 6 m inside the lawn, on which the
  compass is checked.
- **A crooked edge** (sharp bays, corners under 90 degrees) is driven along a calmer line that cuts
  across the bays, or left to the rows. The share says what that costs.
- **Antenna not measured: rows only**, wherever the mower may turn.
- **The mower follows the line** between two waypoints once the antenna is measured, not merely the
  direction of the next one. In simulation 95 % of the way is within 0.12 m of it with a compass up to
  4 degrees off (R28 allows 0.25 m).
- **Rows** are at most 1.27 m apart. At that distance a mower that is as far off its line as R28
  allows (`coverage_cross_track_m`) leaves half a percent of the ground between them.
- **What cannot be mowed is said,** in the preview and when a mow starts: the share of the mowable
  area, and each part with no way for the mower to it. A mower with a measured antenna passes a neck
  3.6 m wide; one without needs 9 m.
- **Refused, with the reason,** never cut short: a zone where nothing can be mowed, a zone that is
  not on the map, a map that cannot be read, and a plan of more than 2,000 waypoints. For the last,
  draw smaller mowing zones and mow them one after the other.
- The preview on the Maps page uses the same planner and refuses with the same words.

### How much is mowed

R27 asks for 97 % of the mowable area: the lawn less its beds and less 0.5 m along every edge. What
the plan itself leaves is a strip along the edges, 0.4 m wide inside that area, and the corners.

| Lawn | As shipped | Antenna measured | Measured, and the heading good to 2 degrees |
|---|---|---|---|
| 20 x 16 m | 37 % | 86 % | 89 % |
| 30 x 20 m | 51 % | 91 % | 93 % |
| L, 30 x 20 m | 33 % | 86 % | 90 % |
| 30 x 20 m with a 4 x 4 m bed in the middle | 12 %, and part of it named | 89 % | 92 % |
| 40 x 53 m | 73 % | 96 % | 97 % |
| 60 x 80 m | 81 % | 97 % | 98 % |

So 97 % is reached on a lawn from about 55 x 73 m. On a smaller one it needs a smaller strip. That
strip is 0.9 m from the edge, made of 0.5 m fence margin and 0.4 m for errors: the mower's own right
to be 5 degrees and 5 cm off, 0.15 m for steering (`coverage_tracking_error_m`), and its way to a
stop. The last column is `geofence_heading_error_deg: 2` and `coverage_tracking_error_m: 0.08`: set
them only when the field trials have shown such errors.

Mow the strip and the corners by hand, or widen the taught boundary where the ground allows it.

## A yard that was planned before

Saved maps and jobs load as before; no file changes. The next plan of the same yard is different:

| Lawn | Before | Now, as shipped | Now, antenna measured |
|---|---|---|---|
| 20 x 16 m | 87 %, 476 m | 33 %, 87 m | 76 %, 237 m |
| 30 x 20 m | 92 %, 963 m | 47 %, 225 m | 83 %, 448 m |
| L, 30 x 20 m | 88 %, 693 m | 29 %, 125 m | 77 %, 330 m |
| 30 x 20 m with a 4 x 4 m bed in the middle | 89 %, 1009 m | 11 %, 55 m | 78 %, 462 m |

Share of the whole lawn a 1.52 m deck cuts, and the distance mowed. "Before" cut more because the
machine left the fence: its front corners swung 0.6 m past the boundary and into the bed at the row
ends.

- A saved mission or a taught path that brings the machine too close to an edge is refused at its
  start. Teach warns about such a path before it is saved; with the antenna measured it warns
  earlier than the start check refuses.
- Where a mission starts, the mower has to stand 3.2 m inside (2.4 m with the antenna measured) if it
  has to turn there: drive it in by hand first. A return to base asks for 3.6 m (2.8 m) where the
  mower stands and at Home.
- A taught path is the antenna's track. With the antenna measured the mower drives it with its
  turning point, so it is off by the antenna's distance from that point. Teach it again, or keep the
  antenna near the turning point.

## Saving the map

`PUT /api/v2/map/configuration` answers

| Answer | When |
|---|---|
| 200 | Written. Exclusion and mowing zones inside the boundary, and several lawns that do not overlap, are fine. |
| 400 | Two boundaries overlap, a zone is not completely inside the boundary, or an outline crosses itself or has fewer than three corners. `detail` names the zone. |
| 409 | `based_on` (the `updated_at` of the map that was edited) is not the map now saved: a zone was taught, or another browser saved. Nothing is written. |
| 500 | The file could not be written. The map saved before is unchanged. |

The editor shows the reason, takes the refused change back and keeps the drawing. After a 409 it has
loaded the current map: check it and save again.
