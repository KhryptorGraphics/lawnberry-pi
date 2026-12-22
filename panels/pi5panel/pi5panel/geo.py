"""WGS84 geodesy: ECEF, geodetic and local east/north/up. Ported from gps-admin's geo.py."""

from __future__ import annotations

import math

A = 6378137.0
F = 1 / 298.257223563
E2 = F * (2 - F)


def geodetic_to_ecef(lat: float, lon: float, h: float) -> tuple[float, float, float]:
    la, lo = math.radians(lat), math.radians(lon)
    n = A / math.sqrt(1 - E2 * math.sin(la) ** 2)
    return (
        (n + h) * math.cos(la) * math.cos(lo),
        (n + h) * math.cos(la) * math.sin(lo),
        (n * (1 - E2) + h) * math.sin(la),
    )


def ecef_to_geodetic(x: float, y: float, z: float) -> tuple[float, float, float]:
    """Latitude and longitude in degrees, ellipsoidal height in metres."""
    p = math.hypot(x, y)
    lat = math.atan2(z, p * (1 - E2))
    n = A
    for _ in range(6):
        n = A / math.sqrt(1 - E2 * math.sin(lat) ** 2)
        lat = math.atan2(z + E2 * n * math.sin(lat), p)
    return math.degrees(lat), math.degrees(math.atan2(y, x)), p / math.cos(lat) - n


def _rotation(lat: float, lon: float) -> tuple[float, float, float, float]:
    la, lo = math.radians(lat), math.radians(lon)
    return math.sin(la), math.cos(la), math.sin(lo), math.cos(lo)


def ecef_to_enu(
    lat: float, lon: float, d: tuple[float, float, float]
) -> tuple[float, float, float]:
    """Rotate an ECEF difference vector into east/north/up at (lat, lon)."""
    sla, cla, slo, clo = _rotation(lat, lon)
    return (
        -slo * d[0] + clo * d[1],
        -sla * clo * d[0] - sla * slo * d[1] + cla * d[2],
        cla * clo * d[0] + cla * slo * d[1] + sla * d[2],
    )


def enu_to_ecef(
    lat: float, lon: float, enu: tuple[float, float, float]
) -> tuple[float, float, float]:
    """Rotate an east/north/up vector at (lat, lon) into an ECEF difference vector."""
    sla, cla, slo, clo = _rotation(lat, lon)
    e, n, u = enu
    return (
        -slo * e - sla * clo * n + cla * clo * u,
        clo * e - sla * slo * n + cla * slo * u,
        cla * n + sla * u,
    )


def enu(
    origin: tuple[float, float, float], point: tuple[float, float, float]
) -> tuple[float, float, float]:
    """East/north/up in metres of `point` seen from `origin`; both are (lat, lon, height)."""
    a, b = geodetic_to_ecef(*origin), geodetic_to_ecef(*point)
    return ecef_to_enu(origin[0], origin[1], (b[0] - a[0], b[1] - a[1], b[2] - a[2]))


def metres_per_degree(lat: float, h: float) -> tuple[float, float]:
    """Metres per degree of latitude and per degree of longitude at (lat, h)."""
    la = math.radians(lat)
    w = math.sqrt(1 - E2 * math.sin(la) ** 2)
    return math.radians(A * (1 - E2) / w**3 + h), math.radians((A / w + h) * math.cos(la))


def distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    """Straight-line distance in metres between two (lat, lon, height) points."""
    return math.dist(geodetic_to_ecef(*a), geodetic_to_ecef(*b))
