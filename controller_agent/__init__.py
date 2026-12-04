"""LawnBerry backup-controller agent (Libre Alta side of the dual-controller heartbeat).

Standalone: standard library only, Python 3.10+, no import from the LawnBerry
repository. OBSERVE-ONLY: it exchanges the heartbeat, runs the failover state
machine and reports. It has no GPIO, I2C, relay or servo code path.

Run with ``python3 -m controller_agent --config /etc/lawnberry/controller-agent.json``.
"""

__all__: list[str] = []
