from datetime import UTC, datetime
from typing import Any

from ..models.auth_security_config import AuthSecurityConfig

# Global shared state
# These were previously in backend/src/api/rest.py

# Global safety state
_safety_state = {"emergency_stop_active": False}

# Simple in-memory overrides for debug injections (SIM_MODE-friendly)
_debug_overrides: dict[str, Any] = {}

# Manual control unlock sessions
_manual_control_sessions: dict[str, dict[str, Any]] = {}

# Security settings (auth levels, MFA options)
_security_settings = AuthSecurityConfig()
_security_last_modified: datetime = datetime.now(UTC)
