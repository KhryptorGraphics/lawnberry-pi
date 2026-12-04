"""THE OUTPUT SEAM. The only place the backup controller's stop outputs may ever be added.

Today this module commands nothing. It returns what the design says the
surviving backup controller would do on a latched fault, each entry marked
``performed: False``. There is deliberately no GPIO, I2C, relay or PCA9685
import anywhere in this package: the relay pins, the Alta's I2C bus and address
and the engine-stop contact form are undecided (docs/tractor-platform.md "Open
decisions"), and the systemd unit runs with ``PrivateDevices=yes``.

Design sources (docs/2026-10-30-software-only-dual-controller-failover-design.md):
line 121 revoke permissions, line 122 PTO OFF and ENGINE OFF on the survivor's
own outputs, line 123 levers NEUTRAL and throttle IDLE only on interfaces the
survivor controls, otherwise NEUTRAL_NOT_COMMANDABLE.
"""

from __future__ import annotations

from typing import Any

AUTHORITY = "observe"

_WHY = "observe-only: no output is wired or decided for the backup controller"

DOCUMENTED_FAULT_RESPONSE: tuple[tuple[str, str], ...] = (
    ("revoke_permissions", "Revoke run, starter, PTO and movement permission."),
    ("pto_off", "Revoke the backup controller's PTO permission (blades OFF)."),
    ("engine_off", "Request ENGINE OFF on the backup controller's own stop output."),
    ("throttle_idle", "Request throttle IDLE."),
    ("steering_neutral", "Take the steering multiplexer to neutral-only, else report it."),
)


def fault_response(reason: str) -> list[dict[str, Any]]:
    """What a latched fault would command. Performs nothing; every entry says so.

    When real outputs exist, drive them here and set ``performed`` from the
    result of each command. Nothing else in the package needs to change.
    """
    actions = [
        {"action": name, "description": text, "performed": False, "detail": _WHY, "reason": reason}
        for name, text in DOCUMENTED_FAULT_RESPONSE
    ]
    actions[-1]["report"] = "NEUTRAL_NOT_COMMANDABLE"
    return actions
