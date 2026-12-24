# Maps Configuration Guide

The maps use free and open sources only. There is no API key and no Google code; a Google key or
`google` provider saved by an older version is not used, and Settings offers to remove the key.

## Table of Contents

1. [Map sources](#map-sources)
2. [Downloading imagery for your lawn](#downloading-imagery-for-your-lawn)
3. [GPS policy](#gps-policy)
4. [Troubleshooting](#troubleshooting)

## Map sources

Settings > Maps picks the style the maps open on.

| Style | Source |
| --- | --- |
| Satellite (default) | USGS The National Map orthoimagery (about 2 m per pixel), plus downloaded USDA NAIP tiles |
| Hybrid | the same with USGS labels and contours |
| Standard | OpenStreetMap |
| Terrain | OpenTopoMap |

The browser loads these straight from the sources, so the computer showing the map needs internet;
only downloaded imagery comes from the mower. USGS and NAIP imagery covers the United States.

## Downloading imagery for your lawn

NAIP (0.3 to 0.6 m per pixel) is slow to serve, so the mower fetches an area once. On the Maps page
use **Download around the boundary**, or give a latitude, longitude and size and use **Download this
area**. One download runs at a time, of at most 64 blocks (about a 1.5 km square); the cache holds
500 MB. The tiles go to `data/map_tiles/naip/`, listed in `data/map_imagery_v2.json`, and the UI
server serves them at `/map-tiles`. There is no delete button.

```bash
curl http://localhost:8081/api/v2/map/imagery    # regions, cache size, the running download
```

The same page draws the boundary and the zones (Teach records them by driving). The picture can be a
metre or more off: the boundary of record is the one recorded from the mower's RTK position.

## GPS policy

Settings > GPS Policy (`GET`/`PUT /api/v2/settings/gps-policy`):

| Field | Range | Shown before a save |
| --- | --- | --- |
| `max_accuracy_m` | 0.05 to 2 m | 2 |
| `max_fix_age_s` | 1 to 120 s | 10 |
| `enabled` | on or off | on |

A saved, enabled policy is the mission fix gate: a position worse than `max_accuracy_m` holds the
levers at neutral, and after `max_fix_age_s` of lost time the mission pauses until you resume it.
**Until a policy is saved, `config/limits.yaml` applies** (`position_max_accuracy_m: 2.0`,
`sensor_loss_grace_s: 2.0`), whatever the page shows: saving it unchanged lengthens the hold from 2 s
to 10 s. The policy cannot loosen the other rules: driving needs an RTK fix (`autonomy_min_fix`)
with corrections no older than `rtk_max_correction_age_s`. There is no dead-reckoning setting.

```bash
curl http://localhost:8081/api/v2/settings/gps-policy
```

For the receiver and its corrections see [`gps-ntrip-setup.md`](gps-ntrip-setup.md) and
[`runbooks/rtk-base.md`](runbooks/rtk-base.md).

## Troubleshooting

- **Aerial tiles do not load:** check the browser's internet connection. Downloaded areas still show
  when you zoom in.
- **A download failed:** run it again; blocks already fetched are kept.
- **"The imagery cache is full":** remove `data/map_tiles/naip/` and `data/map_imagery_v2.json`, then
  download what you need.
- **No position on the map:** see the RTK page (`/rtk`), or
  `curl http://localhost:8081/api/v2/sensors/gps/status`.
