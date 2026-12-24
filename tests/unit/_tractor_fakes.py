"""Fakes for the actuation-safety tests (not a test module).

``StallablePCA9685`` models the PCA9685 the way the stop sequence has to be reasoned about: the
registers are "last write wins", every landed pulse is logged with a timestamp, and a chosen write
can be stalled until the test releases it -- and, like the real driver (the I2C transfer runs on
its one writer thread), a stalled write that the service abandons still lands later. Like the real
driver it honours ``hold``/``release`` (a stop pins the safe pulse) and ``set_pwm_us`` returns the
pulse that was written.
"""

from __future__ import annotations

import asyncio
import time

from backend.src.models.tractor_control import EngineState
from backend.src.services.tractor_service import TractorControlService

LEFT, THROTTLE, RIGHT = 0, 1, 2  # default PCA9685 channels
#: What the registers hold once every servo is at neutral / idle (default calibration).
NEUTRAL = {LEFT: 1500, RIGHT: 1500, THROTTLE: 1000}


class StallablePCA9685:
    """A PCA9685 stand-in with last-write-wins registers and stallable writes."""

    def __init__(self) -> None:
        self.regs: dict[int, int] = {}
        #: Every pulse that reached the chip, in landing order: ``(monotonic time, channel, us)``.
        self.log: list[tuple[float, int, int]] = []
        #: Set when a stalled write has started (it is "on the bus" but has not landed).
        self.stalled = asyncio.Event()
        self.fail_channels: set[int] = set()
        self._gates: dict[tuple[int, int], asyncio.Event] = {}
        self._hold: dict[int, int] = {}
        self._tasks: list[asyncio.Future] = []

    def stall(self, channel: int, us: int) -> asyncio.Event:
        """Hang the next write of exactly this pulse until the returned event is set."""
        gate = asyncio.Event()
        self._gates[(channel, us)] = gate
        return gate

    def hold(self, channel: int, us: int) -> None:
        self._hold[channel] = us

    def release(self) -> None:
        self._hold.clear()

    async def initialize(self) -> None:
        pass

    async def set_pwm_us(self, channel: int, us: int) -> int:
        us = self._hold.get(channel, us)
        if channel in self.fail_channels:
            raise OSError("simulated I2C bus fault")
        gate = self._gates.pop((channel, us), None)
        if gate is None:
            self._land(channel, us)
            return us
        self.stalled.set()
        landing = asyncio.ensure_future(self._land_after(gate, channel, us))
        self._tasks.append(landing)
        await asyncio.shield(landing)  # abandoning the await does not stop the transfer
        return us

    async def _land_after(self, gate: asyncio.Event, channel: int, us: int) -> None:
        await gate.wait()
        self._land(channel, us)

    def _land(self, channel: int, us: int) -> None:
        self.regs[channel] = us
        self.log.append((time.monotonic(), channel, us))

    def writes(self, channel: int) -> list[int]:
        return [us for _, ch, us in self.log if ch == channel]

    def release_all(self) -> None:
        for gate in self._gates.values():
            gate.set()
        self._gates.clear()


def alta_heard(svc: TractorControlService) -> TractorControlService:
    """``svc`` with a second controller that is always heard.

    Losing the Alta stops the mower (owner ruling R36), so a tractor without a controller link
    refuses to authorise. A test that is not about that link says with this that it is up.
    """
    svc.attach_peer_link(lambda: None)
    return svc


def alta_configured(monkeypatch) -> None:
    """The controller link's settings, as the deployed Pi has them in its ``.env``.

    Outside SIM_MODE the platform does not enable without them. Nothing is sent to these
    addresses unless a test starts the link.
    """
    for name, value in {
        "ROLE": "primary",
        "ADDRESS": "127.0.0.1",
        "PEER_ADDRESS": "127.0.0.2",
        "LINK_TRANSPORT": "ethernet",
        "LINK_PORT": "47800",
        "LINK_KEY": "test-key",
    }.items():
        monkeypatch.setenv(f"LAWNBERRY_CONTROLLER_{name}", value)


def mowing_tractor(
    *, pca: StallablePCA9685 | None = None, config: dict | None = None
) -> tuple[TractorControlService, StallablePCA9685]:
    """An enabled, authorized tractor with its engine 'running' on a stallable PCA9685.

    The command deadman holds for 10 s unless ``config`` says otherwise: these tests are
    about the stops, not about a command lapsing under them.
    """
    long_hold = {"command_deadman": {"default_hold_ms": 10_000, "max_hold_ms": 10_000}}
    svc = alta_heard(TractorControlService(config={"enabled": True, **long_hold, **(config or {})}))
    chip = pca or StallablePCA9685()
    svc._pca9685 = chip
    svc.authorize()
    svc.state.engine = EngineState.RUNNING  # the mark a calibrated voltage would set
    return svc, chip


async def start_mowing(svc: TractorControlService, levers: float = 0.6) -> None:
    """Blade on and both levers forward."""
    assert (await svc.engage_blade(True, source="operator"))["status"] == "ok"
    moved = await svc.set_levers(levers, levers, source="operator")
    assert moved["status"] == "ok" and svc.state.blade_engaged and svc.state.moving, moved


def is_stopped(svc: TractorControlService) -> bool:
    return (
        svc.state.emergency_stop_active
        and svc.blade_pto.state is False
        and svc.state.left_lever == 0.0
        and svc.state.right_lever == 0.0
    )


async def wait_until(predicate, timeout: float = 2.0, step: float = 0.005) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        assert asyncio.get_running_loop().time() < deadline, "condition never became true"
        await asyncio.sleep(step)
