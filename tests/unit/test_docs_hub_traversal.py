"""The docs hub serves files under its root only, not under a sibling that shares its prefix (F58).

The check compared strings: ``str(resolved).startswith(str(root))``, so
``/x/docs-private/secret.md`` passed for the root ``/x/docs``. A symlink inside the docs folder
that points at such a sibling is the realistic way in (``..`` is refused before resolving).
"""

from __future__ import annotations

import httpx
from fastapi import FastAPI

from backend.src.api import rest as rest_module


def _client() -> httpx.AsyncClient:
    app = FastAPI()
    app.include_router(rest_module.router, prefix="/api/v2")
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


async def test_a_symlink_into_a_sibling_that_shares_the_root_prefix_is_refused(
    tmp_path, monkeypatch
):
    docs = tmp_path / "docs"
    private = tmp_path / "docs-private"
    docs.mkdir()
    private.mkdir()
    (private / "secret.md").write_text("api key", encoding="utf-8")
    (docs / "readme.md").write_text("# Readme", encoding="utf-8")
    (docs / "leak").symlink_to(private, target_is_directory=True)
    monkeypatch.setattr(rest_module, "_docs_root", lambda: docs)

    async with _client() as http:
        leaked = await http.get("/api/v2/docs/leak/secret.md")
        served = await http.get("/api/v2/docs/readme.md")

    assert leaked.status_code == 403, leaked.text
    assert "api key" not in leaked.text
    assert served.status_code == 200 and "Readme" in served.text
