"""Transit legs between coverage passes, routed inside the mowable region.

The planner's passes end on the edge of the region it may mow (the boundary shrunk by the
coverage inset, less every exclusion zone grown by it). A straight join between two passes
can leave that region: across a flower bed, across the notch of an L-shaped lawn, or from
one lawn to another. ``TransitRouter`` answers the shortest path that stays inside it, or
that there is none.
"""

from __future__ import annotations

import heapq
import math
from typing import Any

XY = tuple[float, float]
_TOL_M = 0.01  # a point on the region's edge counts as inside it


def _vertices(geom: Any) -> list[XY]:
    """Every corner of a shapely Polygon / MultiPolygon (outer rings and holes)."""
    points: list[XY] = []
    for poly in getattr(geom, "geoms", [geom]):
        if poly.is_empty or poly.geom_type != "Polygon":
            continue
        for ring in (poly.exterior, *poly.interiors):
            points.extend((float(x), float(y)) for x, y in list(ring.coords)[:-1])
    return points


class TransitRouter:
    """Shortest path between two points that stays inside ``region`` (shapely, metres).

    The mower counts a waypoint as reached ``corner_clearance_m`` short of it and turns
    there, so it cuts every corner by up to that much. Turn points are therefore the
    corners of the region shrunk by that clearance, and the legs between them stay inside
    the shrunk region; only the first and last leg (from and to a pass end, which lies on
    the region's edge) use the region itself.

    ponytail: a plain visibility graph, n segment tests for each corner the search looks
    from, kept for the next transit. Fine for a yard of a few hundred corners; use a
    navigation mesh if maps grow past that.
    """

    def __init__(self, region: Any, corner_clearance_m: float) -> None:
        from shapely.prepared import prep  # type: ignore

        self._region = prep(region.buffer(_TOL_M))
        core = region.buffer(-max(0.0, corner_clearance_m), join_style=2)
        self._turns = core
        self._core = prep(core.buffer(_TOL_M))
        self._nodes = _vertices(core)
        self._edges: dict[int, list[tuple[int, float]]] = {}

    @staticmethod
    def _covers(area: Any, a: XY, b: XY) -> bool:
        from shapely.geometry import LineString, Point  # type: ignore

        return bool(area.covers(Point(a) if a == b else LineString([a, b])))

    def inside(self, a: XY, b: XY) -> bool:
        """True when the straight leg ``a`` -> ``b`` stays inside the region."""
        return self._covers(self._region, a, b)

    def _seen_from(self, i: int) -> list[tuple[int, float]]:
        """(corner, distance) of every corner in a straight line inside the region from ``i``."""
        if i not in self._edges:
            here = self._nodes[i]
            self._edges[i] = [
                (j, math.dist(here, node))
                for j, node in enumerate(self._nodes)
                if j != i and self._covers(self._core, here, node)
            ]
        return self._edges[i]

    def route(self, a: XY, b: XY) -> list[XY] | None:
        """Turn points of the shortest path ``a`` -> ``b`` inside the region.

        ``[]`` when the straight leg is inside; ``None`` when there is no path.
        """
        if self.inside(a, b):
            return []
        nodes = self._nodes
        dist = {i: math.dist(a, n) for i, n in enumerate(nodes) if self.inside(a, n)}
        to_goal = {i: math.dist(n, b) for i, n in enumerate(nodes) if self.inside(n, b)}
        if not dist or not to_goal:
            return None
        # A*: nearest first, by the way so far plus the straight line to ``b``.
        ahead = [math.dist(n, b) for n in nodes]
        heap = [(d + ahead[i], d, i) for i, d in dist.items()]
        heapq.heapify(heap)
        prev: dict[int, int] = {}
        done: set[int] = set()
        best, last = math.inf, None
        while heap:
            least, d, i = heapq.heappop(heap)
            if least >= best:
                break
            if i in done:
                continue
            done.add(i)
            if i in to_goal and d + to_goal[i] < best:
                best, last = d + to_goal[i], i
            for j, length in self._seen_from(i):
                if d + length < dist.get(j, math.inf):
                    dist[j], prev[j] = d + length, i
                    heapq.heappush(heap, (d + length + ahead[j], d + length, j))
        if last is None:
            return None
        path = [nodes[last]]
        while last in prev:
            last = prev[last]
            path.append(nodes[last])
        return path[::-1]

    def _entries(self, p: XY) -> list[XY]:
        """Where a path from ``p`` joins the region: ``p`` itself when it lies inside, else
        the nearest point of each part of the region shrunk by the corner clearance."""
        from shapely.geometry import Point  # type: ignore
        from shapely.ops import nearest_points  # type: ignore

        point = Point(p)
        if self._region.covers(point):
            return [p]
        parts = [g for g in getattr(self._turns, "geoms", [self._turns]) if not g.is_empty]
        nearest = (nearest_points(part, point)[0] for part in parts)
        return [(float(q.x), float(q.y)) for q in nearest]

    def route_from_edge(self, a: XY, b: XY, reach: Any) -> list[XY] | None:
        """``route`` for ends that may lie outside the region but inside ``reach``.

        ``reach`` is the wider area a leg may touch at all. An end outside the region joins
        it by the shortest leg first, so the path never runs along the edge of ``reach``.
        """
        from shapely.prepared import prep  # type: ignore

        allowed = prep(reach.buffer(_TOL_M))
        best: list[XY] | None = None
        shortest = math.inf
        for start in self._entries(a):
            if not self._covers(allowed, a, start):
                continue
            for end in self._entries(b):
                if not self._covers(allowed, end, b):
                    continue
                between = self.route(start, end)
                if between is None:
                    continue
                points = [a, start, *between, end, b]
                length = sum(math.dist(p, q) for p, q in zip(points, points[1:], strict=False))
                if length < shortest:
                    via = [p for p in points[1:-1] if p not in (a, b)]
                    best, shortest = list(dict.fromkeys(via)), length
        return best


__all__ = ["TransitRouter"]
