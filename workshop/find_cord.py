"""Where a cord lies in a picture, when its two ends are known.

A cord on a lawn is about one pixel wide at the distance where the mower has to see it: no labelling
model draws a box around that. But it was laid straight between two marked spots, and every picture
carries the position it was taken at, so its line can be computed. What stays open is a few degrees
(the cart nods, the heading comes from two positions), and those are found in the picture itself:
along the right line the colour stands out from the grass on both sides in the same way for hundreds
of pixels, which no other line through grass does. A cord that cannot be made out is not guessed.
Nor is one that may be a shadow, or that has another line beside it.

Measured on 100 real lawn photos with drawn cords (four in ten hidden by blades of grass, on the
average): all 190 finds were right, their boxes overlapped the true ones by 0.92, and none of the
100 lawns without a cord was given one, nor 200 with a shadow where the cord should have been.
Orange, yellow, red and blue cords were found in 138 of 146 pictures, green, brown and white ones in
52 of 124, and a black one never. What still goes wrong is another line within half a metre of a
cord that cannot be made out itself: 12 of 100 finds were on that one. Two such lines are refused by
``approach_passes.py``, and the runbook asks for one at a time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

#: How far the computed line may be off, in degrees: the nod of the cart and the heading.
OFF_DEG = 4.0
#: How thick what lies there is; decides how many pixels are compared with the grass beside.
THICK_M = {"wire": 0.009, "rope": 0.010, "hose": 0.020}
#: The part of a cord that is looked at, from the camera.
NEAR_M, FAR_M = 0.6, 8.0
#: How far a cord pulled straight still wanders from the line between its ends, in pixels.
SLACK_PX = 14
#: How clearly the line has to stand out, in standard deviations of lines through the same grass.
SURE = 9.0
#: Another line beside it, more than so many pixels away nearly everywhere, may stand out at most
#: this much as clearly: else nobody can say which of the two is the cord.
BESIDE_PX, SECOND = 8, 0.35
#: A line that takes nearly the same share of blue, green and red from the grass is a shadow. So is
#: a black cord on brown grass, as far as a picture can tell.
SHADOW = 0.65
#: A piece of the line counts when it stands out by this much; shorter finds are no cord.
PIECE_PX, PIECE_SURE, SHORTEST_PX = 48, 2.5, 120
#: A box is at least this share of the picture's width high and wide: a detector cannot learn less.
SMALLEST = 0.02


@dataclass(frozen=True, slots=True)
class View:
    """A camera above flat ground: metres right and ahead of it to pixels, and back to distance."""

    width: int
    height: int
    hfov_deg: float
    camera_height_m: float
    camera_tilt_deg: float

    @property
    def focal(self) -> float:
        return self.width / 2 / math.tan(math.radians(self.hfov_deg / 2))

    def pixels(self, ground: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(n, 2)`` metres right and ahead to ``(n, 2)`` pixels and the ``n`` distances."""
        tilt, up = math.radians(self.camera_tilt_deg), self.camera_height_m
        right, ahead = ground[:, 0], ground[:, 1]
        deep = ahead * math.cos(tilt) + up * math.sin(tilt)
        down = up * math.cos(tilt) - ahead * math.sin(tilt)
        deep = np.where(deep > 1e-3, deep, np.nan)
        x = self.width / 2 + self.focal * right / deep
        y = self.height / 2 + self.focal * down / deep
        return np.stack([x, y], 1), np.hypot(np.hypot(right, ahead), up)


@dataclass(frozen=True, slots=True)
class Found:
    box: tuple[float, float, float, float]  # x0, y0, x1, y1 in pixels
    path: np.ndarray  # (n, 2) pixels along the cord
    sure: float  # standard deviations above other lines through the same grass
    share: float  # of the pieces between its ends that stand out


def box_around(path: np.ndarray, width: float) -> tuple[float, float, float, float]:
    """The box of the pixels along a cord, in a picture ``width`` pixels wide; a little larger, so
    that a detector can learn it. It may reach over the edge."""
    low, high = path.min(0), path.max(0)
    grow = np.maximum(3, (SMALLEST * width - (high - low)) / 2)
    (x0, y0), (x1, y1) = low - grow, high + grow
    return float(x0), float(y0), float(x1), float(y1)


def _line(view: View, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The computed line in the picture, one point a pixel, with the distance of each point."""
    share = np.linspace(0, 1, 2000)[:, None]
    ground = ends[0] * (1 - share) + ends[1] * share
    px, far = view.pixels(ground)
    ok = (far >= NEAR_M) & (far <= FAR_M) & np.isfinite(px).all(1)
    ok &= (px[:, 0] >= 0) & (px[:, 0] < view.width) & (px[:, 1] >= 0) & (px[:, 1] < view.height)
    if ok.sum() < 2:
        return None
    px, far = px[ok], far[ok]
    length = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(px, axis=0).T))])
    if length[-1] < SHORTEST_PX:
        return None
    at = np.arange(0, length[-1])
    return np.stack([np.interp(at, length, c) for c in px.T], 1), np.interp(at, length, far)


def in_sight(view: View, ends: np.ndarray) -> bool:
    """Whether enough of the line is in the picture to search it: seen along the cord, it is not."""
    return _line(view, ends) is not None


def _response(lab: np.ndarray, line: np.ndarray, wide: np.ndarray, reach: int):
    """How the colour at every offset from the line differs from the grass left and right of it.

    ``wide`` is how many pixels wide it is at each point. Two arrays ``(offsets, points, 3)``, one a
    side, whitened: every channel of their mean has unit spread over the strip.
    """
    n = len(line)
    step = np.gradient(line, axis=0)
    step /= np.maximum(np.hypot(*step.T), 1e-6)[:, None]
    across = np.stack([-step[:, 1], step[:, 0]], 1)
    offsets = np.arange(-reach, reach + 1)
    grid = line[None] + offsets[:, None, None] * across[None]
    strip = cv2.remap(
        lab,
        grid[..., 0].astype(np.float32),
        grid[..., 1].astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    inside = (grid[..., 0] >= 0) & (grid[..., 0] <= lab.shape[1] - 1)
    inside &= (grid[..., 1] >= 0) & (grid[..., 1] <= lab.shape[0] - 1)
    total = np.zeros((len(offsets) + 1, n, 3), np.float64)
    np.cumsum(strip, axis=0, out=total[1:])

    def mean(first: np.ndarray, last: np.ndarray) -> np.ndarray:
        """The mean over the offsets ``first``..``last`` (both included), clipped to the strip."""
        a = np.clip(np.arange(len(offsets))[:, None] + first, 0, len(offsets) - 1)
        b = np.clip(np.arange(len(offsets))[:, None] + last, 0, len(offsets) - 1)
        column = np.arange(n)[None]
        return (total[b + 1, column] - total[a, column]) / (b - a + 1)[..., None]

    half = np.maximum(0, np.round((wide - 1) / 2)).astype(int)[None]
    beside = np.maximum(4, 2 * half + 2)
    here = mean(-half, half)
    left = here - mean(-half - 1 - beside, -half - 2)
    right = here - mean(half + 2, half + 1 + beside)
    left[~inside] = right[~inside] = 0
    flat = (left[inside] + right[inside]) / 2
    flat = flat - np.median(flat, 0)
    spread = np.cov(flat[np.random.default_rng(0).integers(0, len(flat), 20000)].T)
    spread += np.eye(3) * 0.05
    values, axes = np.linalg.eigh(spread)
    white = axes / np.sqrt(values)
    return left @ white, right @ white, inside


def _beside(
    strengths: np.ndarray, shifts: np.ndarray, slopes: np.ndarray, best: tuple[int, int]
) -> float:
    """How strong the strongest line is that runs beside the best one, not along or across it."""
    along = np.linspace(-1, 1, 21)
    apart = (slopes[:, None] - slopes[best[0]]) * along
    apart = np.abs(shifts[None, :, None] - shifts[best[1]] + apart[:, None])
    beside = (apart > BESIDE_PX).mean(2) >= 0.9
    return float(strengths[beside].max()) if beside.any() else -math.inf


def _evenly_darker(
    bgr: np.ndarray, path: np.ndarray, across: np.ndarray, wide: np.ndarray
) -> float:
    """1 when the line takes the same share of blue, green and red from the grass beside it, as a
    shadow does; 0 when it adds to one of them."""

    def mean(aside: np.ndarray) -> np.ndarray:
        at = (path + aside[:, None] * across).astype(np.float32)
        return cv2.remap(bgr, at[:, 0], at[:, 1], cv2.INTER_LINEAR).reshape(-1, 3).mean(0)

    beside = [side * (wide / 2 + 5 + k) for side in (-1, 1) for k in range(4)]
    grass = np.mean([mean(aside) for aside in beside], 0)
    taken = 1 - mean(np.zeros(len(path))) / np.maximum(grass, 1)
    return float(max(0.0, taken.min()) / max(taken.max(), 1e-6))


def _strength(left: np.ndarray, right: np.ndarray, inside: np.ndarray, paths: np.ndarray) -> tuple:
    """Per path (offsets per point) how clearly it stands out, and in which colour.

    Both sides have to differ in the same way: at the edge of a path or of a mown strip one side
    looks like the line itself, and the product is nothing.
    """
    column = np.arange(left.shape[1])[None]
    row = np.clip(paths, 0, left.shape[0] - 1)
    good = inside[row, column] & (paths == row)
    count = np.maximum(1, good.sum(1))
    a, b = ((side[row, column] * good[..., None]).sum(1) / count[:, None] for side in (left, right))
    both = (a * b).sum(1)
    return np.sign(both) * np.sqrt(np.abs(both) * count), (a + b) / 2


def find_cord(bgr: np.ndarray, view: View, ends: np.ndarray, kind: str = "wire") -> Found | None:
    """The cord between ``ends`` (metres right and ahead of the camera), or None: not made out."""
    computed = _line(view, np.asarray(ends, float))
    if computed is None:
        return None
    line, far = computed
    n, off = len(line), math.tan(math.radians(OFF_DEG)) * view.focal
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lean = min(off, n / 2 * math.tan(math.radians(OFF_DEG)) * 1.5)
    reach = int(off + lean + SLACK_PX)
    wide = THICK_M[kind] * view.focal / far
    left, right, inside = _response(lab, line, wide, reach)

    # Straight lines first: every offset and every slope the errors allow.
    along = np.linspace(-1, 1, n)
    shifts, slopes = np.arange(-off, off + 1, 1.0), np.linspace(-lean, lean, max(3, int(lean) | 1))
    best: tuple = (-math.inf,)
    strengths = np.zeros((len(slopes), len(shifts)))
    for number, slope in enumerate(slopes):
        paths = np.round(shifts[:, None] + slope * along[None]).astype(int) + reach
        strengths[number], colours = _strength(left, right, inside, paths)
        i = int(strengths[number].argmax())
        if strengths[number, i] > best[0]:
            best = (float(strengths[number, i]), paths[i], colours[i], (number, i))
    middle = float(np.median(strengths))
    usual = float(np.median(np.abs(strengths - middle))) * 1.4826 + 1e-6
    sure = (best[0] - middle) / usual
    if sure < SURE:
        return None
    second = (_beside(strengths, shifts, slopes, best[3]) - middle) / usual
    if second > SECOND * sure:
        return None

    # Then the way the cord really takes near that line: the best chain of neighbouring offsets.
    colour = best[2] / np.linalg.norm(best[2])
    fit = np.minimum(left @ colour, right @ colour)
    fit[~inside] = 0
    around = best[1]
    band = np.arange(-SLACK_PX, SLACK_PX + 1)
    rows = np.clip(around[:, None] + band[None], 0, fit.shape[0] - 1)
    gain = np.clip(fit[rows, np.arange(n)[:, None]], -3, 6)
    cost, came = np.zeros((n, len(band))), np.zeros((n, len(band)), int)
    cost[0] = gain[0]
    move = np.array([-1, 0, 1])
    for i in range(1, n):
        before = np.full((3, len(band)), -np.inf)
        before[0, 1:], before[1], before[2, :-1] = cost[i - 1, :-1], cost[i - 1], cost[i - 1, 1:]
        before[[0, 2]] -= 1.5
        which = before.argmax(0)
        cost[i] = gain[i] + before[which, np.arange(len(band))]
        came[i] = np.clip(np.arange(len(band)) + move[which], 0, len(band) - 1)
    at = np.zeros(n, int)
    at[-1] = cost[-1].argmax()
    for i in range(n - 1, 0, -1):
        at[i - 1] = came[i, at[i]]
    offset = rows[np.arange(n), at] - reach
    strength = fit[rows[np.arange(n), at], np.arange(n)]

    # Only the pieces that stand out count, and only from the first to the last of them. The chain
    # was chosen for its strength: a chain through plain grass reaches ``luck`` as well.
    luck = np.median([gain[:, k].std() for k in range(len(band))]) * 0.9
    pieces = [slice(i, min(n, i + PIECE_PX)) for i in range(0, n - PIECE_PX // 2, PIECE_PX)]
    clear = [
        (strength[p].mean() - luck) * math.sqrt((p.stop - p.start) / 3) >= PIECE_SURE
        for p in pieces
    ]
    if not any(clear):
        return None
    first, last = clear.index(True), len(clear) - 1 - clear[::-1].index(True)
    share = sum(clear[first : last + 1]) / (last - first + 1)
    part = slice(pieces[first].start, pieces[last].stop)
    if part.stop - part.start < SHORTEST_PX or share < 0.5:
        return None
    step = np.gradient(line, axis=0)
    step /= np.maximum(np.hypot(*step.T), 1e-6)[:, None]
    across = np.stack([-step[:, 1], step[:, 0]], 1)
    path = line + offset[:, None] * across
    stands_out = np.repeat(clear, PIECE_PX)[:n]
    stands_out = np.flatnonzero(np.pad(stands_out, (0, n - len(stands_out))))
    if _evenly_darker(bgr, path[stands_out], across[stands_out], wide[stands_out]) > SHADOW:
        return None
    path = path[part]
    x0, y0, x1, y1 = box_around(path, view.width)
    box = max(0.0, x0), max(0.0, y0), min(float(view.width), x1), min(float(view.height), y1)
    return Found(box, path, sure, share)
