"""Locally hosted aerial imagery for the map views (v2).

Owner decision 2026-11-22: map imagery must be free and open, and sharp enough
to draw on. The source is the USDA National Agriculture Imagery Program (NAIP)
mosaic published by the USGS National Map (public domain, 0.3 to 0.6 m ground
sample distance depending on the state and year).

The USGS image service takes 10 to 40 s per request, so it is never used as a
live tile source. Instead the operator downloads the imagery for an area once;
this module fetches it in 1024 px blocks, cuts each block into standard 256 px
XYZ tiles at zoom 19 and writes them under ``<data dir>/map_tiles/naip``. The
frontend server serves that directory as static files (``/map-tiles``), so tile
traffic never reaches this process.

Nothing here touches the mower: it downloads pictures and writes files.
The upstream URL is a constant; the client supplies numbers only.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import math
import os
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ...core.off_loop import Lane, store
from ..deps import require_operator_auth

logger = logging.getLogger(__name__)

_TILES = Lane("map-tiles")  # cutting a block takes a processor for a while
router = APIRouter()

SOURCE = {
    "id": "usgs-naip",
    "name": "USDA NAIP aerial imagery (USGS National Map)",
    "attribution": "USDA NAIP, USGS The National Map",
    "licence": "Public domain (US Government work)",
    "host": "imagery.nationalmap.gov",
    "coverage": "United States",
    "ground_sample_m": "0.3 to 0.6",
    "ground_sample_note": "varies by state and year",
}
WMS_URL = "https://imagery.nationalmap.gov/arcgis/services/USGSNAIPImagery/ImageServer/WMSServer"
WMS_LAYER = "USGSNAIPImagery:NaturalColor"

ZOOM = 19  # about 0.23 m per pixel at 40 degrees north: at or above the source detail
TILE_PX = 256
BLOCK_TILES = 4  # one upstream request = 4 x 4 tiles = 1024 px
MAX_BLOCKS = 64  # per download: at most 1024 tiles, roughly a 1.5 km square at mid latitudes
MAX_CACHE_BYTES = 500 * 1024 * 1024
FETCH_TIMEOUT_S = 120.0
FETCH_ATTEMPTS = 3
CONCURRENCY = 2
TILE_URL_TEMPLATE = "/map-tiles/naip/{z}/{x}/{y}.jpg"

_EARTH_R = 6378137.0
_ORIGIN = math.pi * _EARTH_R
_INDEX_FILE = "map_imagery_v2.json"

Fetcher = Callable[[tuple[float, float, float, float], int], Awaitable[bytes]]


class ImageryError(Exception):
    """A download that cannot be completed; the message is for the operator."""


def _data_dir() -> Path:
    return Path(os.getenv("LAWNBERRY_DATA_DIR", "./data"))


def tiles_dir() -> Path:
    return _data_dir() / "map_tiles" / "naip"


def tile_path(x: int, y: int) -> Path:
    return tiles_dir() / str(ZOOM) / str(x) / f"{y}.jpg"


def lonlat_to_tile(lon: float, lat: float, zoom: int = ZOOM) -> tuple[int, int]:
    n = 2**zoom
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n)
    return min(max(x, 0), n - 1), min(max(y, 0), n - 1)


def tile_bounds_3857(
    x: int, y: int, span_tiles: int = 1, zoom: int = ZOOM
) -> tuple[float, float, float, float]:
    """(minx, miny, maxx, maxy) in EPSG:3857 of a square of tiles whose top-left is x, y."""
    size = 2 * _ORIGIN / 2**zoom
    minx = -_ORIGIN + x * size
    maxy = _ORIGIN - y * size
    return (minx, maxy - span_tiles * size, minx + span_tiles * size, maxy)


def _tile_lonlat(x: int, y: int, zoom: int = ZOOM) -> tuple[float, float]:
    """Longitude and latitude of a tile's top-left corner."""
    n = 2**zoom
    lon = x / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    return lon, lat


def blocks_for_bbox(west: float, south: float, east: float, north: float) -> list[tuple[int, int]]:
    """Top-left tile of every block that touches the box, aligned to the block grid."""
    x0, y0 = lonlat_to_tile(west, north)
    x1, y1 = lonlat_to_tile(east, south)
    bx0, by0 = x0 // BLOCK_TILES, y0 // BLOCK_TILES
    bx1, by1 = x1 // BLOCK_TILES, y1 // BLOCK_TILES
    return [
        (bx * BLOCK_TILES, by * BLOCK_TILES)
        for by in range(by0, by1 + 1)
        for bx in range(bx0, bx1 + 1)
    ]


def _block_done(bx: int, by: int) -> bool:
    return all(
        tile_path(bx + dx, by + dy).exists()
        for dx in range(BLOCK_TILES)
        for dy in range(BLOCK_TILES)
    )


def slice_block(image_bytes: bytes, bx: int, by: int) -> tuple[int, int]:
    """Cut one block picture into tiles on disk. Returns (tiles written, bytes written).

    Raises ImageryError for a picture that is not the expected size or is blank
    (the service answers a black picture where it has no imagery).
    """
    from PIL import Image  # lazy: keeps the module importable without Pillow

    side = BLOCK_TILES * TILE_PX
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise ImageryError("The imagery server did not answer with a picture.") from exc
    if image.size != (side, side):
        raise ImageryError(f"The imagery server answered a {image.size} picture, not {side} px.")
    if max(high for _low, high in image.getextrema()) < 8:
        raise ImageryError(
            "The imagery server has no picture for this area (NAIP covers the United States)."
        )
    written = size = 0
    for dx in range(BLOCK_TILES):
        for dy in range(BLOCK_TILES):
            path = tile_path(bx + dx, by + dy)
            path.parent.mkdir(parents=True, exist_ok=True)
            tile = image.crop((dx * TILE_PX, dy * TILE_PX, (dx + 1) * TILE_PX, (dy + 1) * TILE_PX))
            tmp = path.with_suffix(".tmp")
            tile.save(tmp, "JPEG", quality=88)
            os.replace(tmp, path)
            written += 1
            size += path.stat().st_size
    return written, size


async def fetch_block(bounds: tuple[float, float, float, float], side_px: int) -> bytes:
    """One picture from the USGS NAIP service. The URL is fixed; only numbers vary."""
    import httpx  # lazy, as elsewhere in the backend

    params = {
        "service": "WMS",
        "request": "GetMap",
        "version": "1.3.0",
        "layers": WMS_LAYER,
        "styles": "",
        "format": "image/jpeg",
        "crs": "EPSG:3857",
        "width": str(side_px),
        "height": str(side_px),
        "bbox": ",".join(f"{v:.3f}" for v in bounds),
    }
    last: Exception | None = None
    async with httpx.AsyncClient(
        timeout=FETCH_TIMEOUT_S, headers={"User-Agent": "map-tile-cache"}
    ) as client:
        for attempt in range(FETCH_ATTEMPTS):
            try:
                response = await client.get(WMS_URL, params=params)
                ctype = response.headers.get("content-type", "")
                if response.status_code == 200 and ctype.startswith("image/"):
                    return response.content
                last = ImageryError(
                    f"The imagery server answered HTTP {response.status_code} "
                    f"({ctype or 'no type'})."
                )
            except httpx.HTTPError as exc:
                last = exc
            await asyncio.sleep(2.0 * (attempt + 1))
    raise ImageryError(f"The imagery server could not be reached: {last}")


# --- index of downloaded regions ---------------------------------------------


def _load_index() -> dict[str, Any]:
    path = _data_dir() / _INDEX_FILE
    try:
        data = json.loads(path.read_text())
        if isinstance(data, dict) and isinstance(data.get("regions"), list):
            return data
    except FileNotFoundError:
        pass
    except (OSError, ValueError):
        logger.exception("Map imagery index is unreadable; treating it as empty")
    return {"regions": []}


def _save_index(index: dict[str, Any]) -> None:
    path = _data_dir() / _INDEX_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(index, indent=2))
    os.replace(tmp, path)


def _add_region(region: dict[str, Any]) -> None:
    index = _load_index()
    index["regions"].append(region)
    _save_index(index)


def _cache_bytes(index: dict[str, Any]) -> int:
    return sum(int(r.get("bytes") or 0) for r in index["regions"])


# --- the one download job ----------------------------------------------------


class _Job:
    def __init__(self) -> None:
        self.state = "idle"  # idle | running | done | failed
        self.blocks_total = 0
        self.blocks_done = 0
        self.tiles_written = 0
        self.error: str | None = None
        self.started_at: str | None = None
        self.finished_at: str | None = None
        self.bbox: list[float] | None = None
        self.task: asyncio.Task | None = None

    def view(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "blocks_total": self.blocks_total,
            "blocks_done": self.blocks_done,
            "tiles_written": self.tiles_written,
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "bbox": self.bbox,
        }


_job = _Job()
_fetcher: Fetcher = fetch_block  # tests replace this; production never does


async def run_download(bbox: list[float], blocks: list[tuple[int, int]]) -> None:
    """Fetch and cut every block, then record the region. Sets the job state."""
    _job.state = "running"
    _job.blocks_total = len(blocks)
    _job.blocks_done = _job.tiles_written = 0
    _job.error = None
    _job.bbox = bbox
    _job.started_at = datetime.now(UTC).isoformat()
    _job.finished_at = None
    gate = asyncio.Semaphore(CONCURRENCY)
    side = BLOCK_TILES * TILE_PX
    total_bytes = 0

    async def one(bx: int, by: int) -> None:
        nonlocal total_bytes
        async with gate:
            if not await _TILES.run(
                _block_done, bx, by
            ):  # a repeat download resumes where it stopped
                picture = await _fetcher(tile_bounds_3857(bx, by, BLOCK_TILES), side)
                written, size = await _TILES.run(slice_block, picture, bx, by)
                _job.tiles_written += written
                total_bytes += size
            _job.blocks_done += 1

    try:
        # A TaskGroup cancels the other blocks when one fails, so a job that reads
        # "failed" is not still fetching.
        async with asyncio.TaskGroup() as group:
            for bx, by in blocks:
                group.create_task(one(bx, by))
        xs = [b[0] for b in blocks]
        ys = [b[1] for b in blocks]
        west, north = _tile_lonlat(min(xs), min(ys))
        east, south = _tile_lonlat(max(xs) + BLOCK_TILES, max(ys) + BLOCK_TILES)
        region = {
            "id": str(uuid.uuid4()),
            "bbox": [west, south, east, north],
            "requested_bbox": bbox,
            "zoom": ZOOM,
            "tiles": len(blocks) * BLOCK_TILES * BLOCK_TILES,
            "bytes": total_bytes,
            "downloaded_at": datetime.now(UTC).isoformat(),
            "source": SOURCE["id"],
        }
        await store.run(_add_region, region)
        _job.state = "done"
    except* ImageryError as group_exc:
        _job.state, _job.error = "failed", str(group_exc.exceptions[0])
    except* Exception as group_exc:  # a failed write: say so, never hang "running"
        logger.exception("Map imagery download failed")
        _job.state, _job.error = "failed", f"The download failed: {group_exc.exceptions[0]}"
    finally:
        _job.finished_at = datetime.now(UTC).isoformat()


# --- routes ------------------------------------------------------------------


class DownloadRequest(BaseModel):
    bbox: list[float] = Field(..., description="[west, south, east, north] in degrees")


def _refuse(status: int, detail: str, field: str | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"detail": detail, "errors": [{"field": field, "message": detail}]},
    )


@router.get("/map/imagery")
@store.route
def get_map_imagery() -> dict[str, Any]:
    index = _load_index()
    return {
        "source": SOURCE,
        "tile_url_template": TILE_URL_TEMPLATE,
        "zoom": ZOOM,
        "regions": index["regions"],
        "cache_bytes": _cache_bytes(index),
        "job": _job.view(),
        "limits": {
            "max_blocks": MAX_BLOCKS,
            "max_tiles": MAX_BLOCKS * BLOCK_TILES * BLOCK_TILES,
            "max_cache_bytes": MAX_CACHE_BYTES,
        },
        "note": (
            "Imagery is fetched from the USGS server only when a download is asked for, "
            "then served from this mower. The picture is a planning aid; the boundary of "
            "record is the one recorded or drawn from the mower's RTK position."
        ),
    }


@router.post("/map/imagery/download", dependencies=[Depends(require_operator_auth)])
async def download_map_imagery(body: DownloadRequest) -> JSONResponse:
    box = body.bbox
    if len(box) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in box):
        return _refuse(422, "bbox must be four finite numbers: west, south, east, north.", "bbox")
    west, south, east, north = (float(v) for v in box)
    if not (-180 <= west < east <= 180 and -85 <= south < north <= 85):
        return _refuse(422, "bbox is not a valid west < east, south < north box.", "bbox")
    blocks = blocks_for_bbox(west, south, east, north)
    if len(blocks) > MAX_BLOCKS:
        return _refuse(
            422,
            f"The area is too large: {len(blocks)} blocks, the limit is {MAX_BLOCKS} "
            "(about a 1.5 km square). Download a smaller area.",
            "bbox",
        )
    index = await store.run(_load_index)
    if _job.state == "running":  # nothing is awaited from here until it is set below
        return _refuse(409, "An imagery download is already running.")
    if _cache_bytes(index) >= MAX_CACHE_BYTES:
        return _refuse(409, "The imagery cache is full (500 MB).")
    _job.state = "running"  # before the task starts, so a second request is refused
    _job.task = asyncio.create_task(run_download([west, south, east, north], blocks))
    job = {**_job.view(), "blocks_total": len(blocks)}
    return JSONResponse(status_code=202, content={"job": job})
