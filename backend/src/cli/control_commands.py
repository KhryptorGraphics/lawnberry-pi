from __future__ import annotations

import asyncio
import os

try:
    import typer  # type: ignore
except Exception:
    typer = None  # type: ignore


async def _get_client(base_url: str, app=None):
    import httpx

    if app is not None:
        transport = httpx.ASGITransport(app=app)
        return httpx.AsyncClient(transport=transport, base_url=base_url)
    return httpx.AsyncClient(base_url=base_url)


async def emergency_stop(app=None, base_url: str | None = None):
    base_url = base_url or os.getenv("LAWNBERRY_API_URL", "http://localhost:8000")
    async with await _get_client(base_url, app) as client:
        r = await client.post("/api/v2/control/emergency-stop")
        return {"status_code": r.status_code, "body": r.json() if r.text else {}}


def main():  # pragma: no cover - runtime CLI
    if typer is None:
        print("Typer is not installed; CLI not available.")
        return
    app = typer.Typer(help="LawnBerry control commands")

    @app.command(name="emergency")
    def emergency_cmd(
        base_url: str = typer.Option("http://localhost:8000", help="API base URL"),
    ):
        from backend.src.main import app as fastapi_app

        res = asyncio.run(emergency_stop(app=fastapi_app, base_url=base_url))
        print(res)

    app()


if __name__ == "__main__":  # pragma: no cover
    main()
