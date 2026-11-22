"""Weather endpoints (v2).

Thin HTTP layer over :mod:`backend.src.services.weather_service`. The service
prefers on-board BME280 readings and otherwise reports ``source="unavailable"`` with null
measurements. The OpenWeather branch is dead: these routes pass no coordinates, and
``OpenWeatherClient.fetch_current`` returns None even with an API key, so nothing is sent to
a third party and ``source`` is never ``"openweather"``. Under SIM_MODE the BME280 values are
synthetic, which ``simulated`` says.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from ...services.weather_service import weather_service

router = APIRouter()


@router.get("/weather/current")
async def weather_current() -> dict[str, Any]:
    """Return the latest environmental snapshot.

    Shape: ``{timestamp, source, temperature_c, humidity_percent, pressure_hpa}`` plus
    ``available``, ``reason``, ``simulated``, ``provides`` and ``provides_note``.
    """
    return weather_service.annotate(await weather_service.get_current_async())


@router.get("/weather/planning-advice")
async def weather_planning_advice() -> dict[str, Any]:
    """Return mowing advice derived from the current conditions."""
    current = weather_service.annotate(await weather_service.get_current_async())
    advice = weather_service.get_planning_advice(current)
    return {**advice, "available": current["available"], "simulated": current["simulated"]}
