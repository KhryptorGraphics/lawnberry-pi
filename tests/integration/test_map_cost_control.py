"""Integration tests for the map provider settings.

The adaptive-throttling, cost-threshold, tile-caching, key-validation and provider-performance
placeholders were deleted: no code implements them (the tile service went with the alignment
line), so they could only skip or fail by design.
"""

import httpx
import pytest


@pytest.mark.asyncio
async def test_open_aerial_imagery_is_the_default_provider(tmp_path, monkeypatch):
    """Maps are free and open source by default: OSM provider, aerial (satellite) style."""
    from backend.src.main import app

    # An empty data directory, so the answer is the backend's default, not a saved choice.
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/v2/settings/maps")
        assert response.status_code == 200

        maps = response.json()
        assert maps["provider"] == "osm", "Open imagery should be the default provider"
        assert maps["style"] == "satellite", "Maps should open on aerial imagery"
        assert maps["api_key"]["configured"] is False and maps["bypass_external"] is False


@pytest.mark.asyncio
async def test_osm_fallback_when_google_unavailable():
    """Test automatic fallback to OSM when Google Maps unavailable."""
    from backend.src.main import app

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # This test should verify:
        # 1. Detection of Google Maps API errors/limits
        # 2. Automatic switch to OSM provider
        # 3. Notification to user about fallback
        # 4. Continued map functionality with OSM

        # For now, test that OSM can be manually selected
        settings_update = {"ui": {"map_provider": "osm"}}

        response = await client.put("/api/v2/settings/system", json=settings_update)
        assert response.status_code == 200

        # Verify setting was applied
        verify_response = await client.get("/api/v2/settings/system")
        assert verify_response.status_code == 200

        updated_settings = verify_response.json()
        ui_settings = updated_settings.get("ui", {})
        assert ui_settings.get("map_provider") == "osm"


@pytest.mark.asyncio
async def test_map_provider_switching_preserves_zones():
    """Test that switching map providers preserves defined zones."""
    from backend.src.main import app

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Create a test zone with Google Maps
        test_zone = [
            {
                "id": "provider-test-zone",
                "name": "Provider Switch Test",
                "polygon": [
                    {"latitude": 40.7128, "longitude": -74.0060},
                    {"latitude": 40.7129, "longitude": -74.0060},
                    {"latitude": 40.7129, "longitude": -74.0059},
                    {"latitude": 40.7128, "longitude": -74.0059},
                ],
                "priority": 1,
                "exclusion_zone": False,
            }
        ]

        zone_response = await client.post("/api/v2/map/zones", json=test_zone)
        assert zone_response.status_code == 200

        # Switch to OSM
        settings_update = {"ui": {"map_provider": "osm"}}
        settings_response = await client.put("/api/v2/settings/system", json=settings_update)
        assert settings_response.status_code == 200

        # Verify zone still exists
        zones_response = await client.get("/api/v2/map/zones")
        assert zones_response.status_code == 200

        zones = zones_response.json()
        test_zone_exists = any(z["id"] == "provider-test-zone" for z in zones)
        assert test_zone_exists, "Zone should persist across provider changes"
