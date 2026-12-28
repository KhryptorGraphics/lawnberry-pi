"""The real backend on a servo board and relay pins that outlive it (not a test).

The register file of ``pca9685_chip.Chip`` and the pin levels of ``gpio_chip.GpioChip`` live in two
files under ``RIG_DIR``, shared by every process that maps them: like the real parts they keep
their state when the process that wrote it dies. A relay pin belongs to one process at a time.

``app`` is ``backend.src.main:app`` with more routes: drive the outputs, block the event loop, hold
a response open, tell the longest gap between two beats, make the disk slow.
``test_backend_unit_outputs.py`` starts it in its unit, where importing ``smbus2`` or ``lgpio``
gives the shared board and pins; ``scripts/stop_time_bench.py`` with ``SIM_MODE=1``, where every
sensor is simulated and only these outputs are "real".
"""

from __future__ import annotations

import fcntl
import mmap
import os
import sys
import types
from pathlib import Path

from gpio_chip import GpioChip, GpioError
from pca9685_chip import Chip, install

BUS, ADDRESS = 3, 0x41
RIG_DIR = Path(os.environ.get("RIG_DIR", "."))


def shared(path: Path, size: int) -> mmap.mmap:
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        os.ftruncate(fd, size)
        return mmap.mmap(fd, size)
    finally:
        os.close(fd)


def write_fakes(directory: Path) -> None:
    """Modules that make ``smbus2`` and ``lgpio`` the shared board and pins for whoever has
    ``directory`` first in its PYTHONPATH."""
    directory.mkdir()
    for name in ("smbus2", "lgpio"):
        text = "import outputs_rig\noutputs_rig.install_hardware()\n"
        (directory / f"{name}.py").write_text(text)


class SharedChip(Chip):
    def __init__(self, directory: Path = RIG_DIR) -> None:
        self.regs = shared(directory / "pca9685.bin", 256)
        self.mode1_writes = []


class SharedGpio(GpioChip):
    def __init__(self, directory: Path = RIG_DIR) -> None:
        super().__init__()
        self.directory = directory
        self.levels = shared(directory / "gpio.bin", 54)
        self.claims: dict[int, int] = {}  # pin -> the descriptor whose lock is the claim

    def gpio_claim_output(self, handle: int, gpio: int, level: int = 0, flags: int = 0) -> int:
        fd = self.claims.get(gpio)
        if fd is None:
            fd = os.open(self.directory / f"gpio{gpio}.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            raise GpioError("'GPIO busy'") from None
        self.claims[gpio] = fd
        return super().gpio_claim_output(handle, gpio, level, flags)


def install_hardware() -> None:
    """Make this process's ``smbus2`` and ``lgpio`` the shared board and pins."""
    into = types.SimpleNamespace(setitem=lambda modules, name, value: modules.update({name: value}))
    install(into, SharedChip())
    SharedGpio().install(into)
    real = sys.modules["smbus2"].SMBus

    def one_board(method):
        def call(self, address, *args):
            if (self.number, address) != (BUS, ADDRESS):
                raise OSError(121, "Remote I/O error")
            return method(self, address, *args)

        return call

    class OneBoard(real):
        def __init__(self, bus: int) -> None:
            super().__init__(bus)
            self.number = bus

        write_byte_data = one_board(real.write_byte_data)
        write_i2c_block_data = one_board(real.write_i2c_block_data)
        read_i2c_block_data = one_board(real.read_i2c_block_data)

    sys.modules["smbus2"].SMBus = OneBoard


def _app():
    import asyncio
    import functools
    import time

    install_hardware()
    # Outside SIM_MODE the backend looks for a GPS receiver and cameras on this host: none here.
    for library in ("serial", "cv2", "picamera2", "hailo_platform"):
        sys.modules[library] = None

    from fastapi.responses import StreamingResponse

    from backend.src.cli.outputs_guard import GuardLink
    from backend.src.core.simulation import is_simulation_mode
    from backend.src.drivers.actuators import pca9685_driver, tractor_actuators
    from backend.src.drivers.sensors import gps_driver
    from backend.src.main import app
    from backend.src.services import tractor_service as tractor_module

    tractor_module.i2c_bus_fault = lambda bus: None  # this host has no /dev/i2c-3 of its own
    if is_simulation_mode():
        for driver in (pca9685_driver, tractor_actuators):
            driver.is_simulation_mode = lambda: False
        # Without the age of its corrections no RTK fix counts, and no mission starts.
        gps_driver.GpsReading = functools.partial(gps_driver.GpsReading, correction_age_s=1.0)

    if "RIG_GUARD_LIMIT_S" in os.environ:  # to see gaps that would end the backend
        connect = GuardLink.__init__

        def patient(link: GuardLink, outputs: dict, limit_s: float) -> None:
            connect(link, outputs, float(os.environ["RIG_GUARD_LIMIT_S"]))

        GuardLink.__init__ = patient

    beats: list[float] = []
    send_beat = GuardLink.beat

    def beat(link: GuardLink, in_use: bool) -> None:
        beats.append(time.monotonic())
        send_beat(link, in_use)

    GuardLink.beat = beat

    @app.post("/rig/beats", include_in_schema=False)
    async def longest_gap_since_the_last_call() -> dict:
        gaps = sorted(b - a for a, b in zip(beats, beats[1:], strict=False))
        del beats[:-1]
        return {
            "beats": len(gaps),
            "longest_ms": round(1000 * gaps[-1], 1) if gaps else None,
            "over_150_ms": sum(gap > 0.15 for gap in gaps),
            "over_250_ms": sum(gap > 0.25 for gap in gaps),
        }

    disk = {"late_s": 0.0}
    data = tuple(os.environ[key] for key in ("LAWNBERRY_DATA_DIR", "LAWNBERRY_LOG_DIR"))

    def slow_disk(event: str, args: tuple) -> None:
        if disk["late_s"] and event in ("open", "sqlite3.connect"):
            if str(args[0]).startswith(data):
                time.sleep(disk["late_s"])

    sys.addaudithook(slow_disk)

    @app.post("/rig/disk", include_in_schema=False)
    async def make_the_disk_slow(late_s: float) -> dict:
        disk["late_s"] = late_s
        return {}

    @app.post("/rig/drive", include_in_schema=False)
    async def drive() -> dict:
        """Both levers forward, full throttle, both relays on: what a dead process leaves behind.

        After a held event loop the watchdog latches a stop the moment the loop turns again, and
        while a stop runs the writer puts neutral in the place of every pulse (``_begin_stop``).
        The servos are written directly here, not through ``set_levers``, which would refuse: so
        that stop is let begin and end first. Without the wait the first lever stayed neutral
        whenever the request overtook the stop.
        """
        tractor = tractor_module.get_tractor_service()
        await asyncio.sleep(0.05)  # a stop that is due has begun by now
        for _ in range(500):
            if not tractor.stop_pending:
                break
            await asyncio.sleep(0.01)
        tractor.state.authorized = True
        tractor.blade_pto.set(True)
        tractor.engine_kill.set(True)
        for name, value in (("left_lever", 0.8), ("right_lever", 0.8), ("throttle", 1.0)):
            await tractor._apply_servo(getattr(tractor, name), value, name)
        await asyncio.sleep(0.3)  # the beat has asked for the short limit
        return {"enabled": tractor.enabled}

    @app.post("/rig/block", include_in_schema=False)
    async def block(seconds: float) -> dict:
        time.sleep(seconds)  # noqa: ASYNC251 - the fault itself
        return {}

    @app.get("/rig/stream", include_in_schema=False)
    async def stream() -> StreamingResponse:
        async def forever():
            while True:
                yield b"."
                await asyncio.sleep(0.05)

        return StreamingResponse(forever())

    return app


def __getattr__(name: str):
    """``app``, built when uvicorn asks for it: the test and the helper import only the chips."""
    if name != "app":
        raise AttributeError(name)
    return _app()
