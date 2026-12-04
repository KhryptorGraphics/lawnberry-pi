"""LAWNBERRY_DATA_DIR / _LOG_DIR / _CONFIG_DIR are honoured; the defaults are unchanged."""

from pathlib import Path

from backend.src.core.config_loader import ConfigLoader
from backend.src.core.observability import LogConfig
from backend.src.core.persistence import PersistenceLayer


def test_overrides_are_honoured(tmp_path, monkeypatch):
    monkeypatch.setenv("LAWNBERRY_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("LAWNBERRY_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("LAWNBERRY_CONFIG_DIR", str(tmp_path / "config"))

    assert PersistenceLayer().db_path == tmp_path / "data" / "lawnberry.db"
    assert (tmp_path / "data" / "lawnberry.db").exists()
    assert LogConfig().log_file_path == str(tmp_path / "logs" / "lawnberry.log")
    # config/logging.yaml names ./logs/... itself: the override still wins
    configured = LogConfig(log_file_path="./logs/lawnberry.log")
    assert configured.log_file_path == str(tmp_path / "logs" / "lawnberry.log")
    loader = ConfigLoader()
    assert loader.config_dir == str(tmp_path / "config")
    assert loader.limits_path == str(tmp_path / "config" / "limits.yaml")


def test_defaults_are_unchanged(tmp_path, monkeypatch):
    for name in ("LAWNBERRY_DATA_DIR", "LAWNBERRY_LOG_DIR", "LAWNBERRY_CONFIG_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)  # never write into the repository
    assert PersistenceLayer().db_path == Path("data/lawnberry.db")
    assert LogConfig().log_file_path == "logs/lawnberry.log"
    assert ConfigLoader().config_dir == str(tmp_path / "config")
