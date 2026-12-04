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

    ponytail: a plain visibility graph, O(n^2) segment tests, built once on the first
    transit that needs it. Fine for a yard of a few hundred corners; use a navigation
    mesh if maps grow past that.
    """

    def __init__(self, region: Any, corner_clearance_m: float) -> None:
        from shapely.prepared import prep  # type: ignore

        self._region = prep(region.buffer(_TOL_M))
        core = region.buffer(-max(0.0, corner_clearance_m), join_style=2)
        self._core = prep(core.buffer(_TOL_M))
        self._nodes = _vertices(core)
        self._edges: list[list[tuple[int, float]]] | None = None

    @staticmethod
    def _covers(area: Any, a: XY, b: XY) -> bool:
        from shapely.geometry import LineString, Point  # type: ignore

        return bool(area.covers(Point(a) if a == b else LineString([a, b])))

    def inside(self, a: XY, b: XY) -> bool:
        """True when the straight leg ``a`` -> ``b`` stays inside the region."""
        return self._covers(self._region, a, b)

    def _visibility(self) -> list[list[tuple[int, float]]]:
        nodes = self._nodes
        edges: list[list[tuple[int, float]]] = [[] for _ in nodes]
        for i, a in enumerate(nodes):
            for j in range(i + 1, len(nodes)):
                if self._covers(self._core, a, nodes[j]):
                    length = math.dist(a, nodes[j])
                    edges[i].append((j, length))
                    edges[j].append((i, length))
        return edges

    def route(self, a: XY, b: XY) -> list[XY] | None:
        """Turn points of the shortest path ``a`` -> ``b`` inside the region.

        ``[]`` when the straight leg is inside; ``None`` when there is no path.
        """
        if self.inside(a, b):
            return []
        if self._edges is None:
            self._edges = self._visibility()
        nodes = self._nodes
        dist = {i: math.dist(a, n) for i, n in enumerate(nodes) if self.inside(a, n)}
        to_goal = {i: math.dist(n, b) for i, n in enumerate(nodes) if self.inside(n, b)}
        if not dist or not to_goal:
            return None
        heap = [(d, i) for i, d in dist.items()]
        heapq.heapify(heap)
        prev: dict[int, int] = {}
        done: set[int] = set()
        best, last = math.inf, None
        while heap:
            d, i = heapq.heappop(heap)
            if d >= best:
                break
            if i in done:
                continue
            done.add(i)
            if i in to_goal and d + to_goal[i] < best:
                best, last = d + to_goal[i], i
            for j, length in self._edges[i]:
                if d + length < dist.get(j, math.inf):
                    dist[j], prev[j] = d + length, i
                    heapq.heappush(heap, (d + length, j))
        if last is None:
            return None
        path = [nodes[last]]
        while last in prev:
            last = prev[last]
            path.append(nodes[last])
        return path[::-1]


__all__ = ["TransitRouter"]
