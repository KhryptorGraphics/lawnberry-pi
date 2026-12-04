"""What a GNSS epoch is and when it is a fix (audit GPS-03/06/07/09/10, finish F29).

Ported as rules onto the trunk's ``EpochAssembler`` (the finish branch's ``_Assembler`` and
``EpochClock`` classes are not carried over):

- RTK's typical 3 cm / 20 cm is used without a GST only while the GGA reports corrections at most
  30 s old; an RTK digit with stale or no corrections has no accuracy.
- An epoch is new only when its UTC moves forward: a frozen receiver repeating one epoch is
  published once, an older time is refused, midnight is forward.
- A coordinate outside its range, a hemisphere of the wrong axis or half a position is no position.
- A void RMC (or an RMC mode that disowns the fix) vetoes the GGA's fix; a quality outside
  single/DGPS/RTK carries no position.
"""

from __future__ import annotations

from functools import reduce

import pytest

from backend.src.drivers.sensors import nmea_feed
from backend.src.drivers.sensors.nmea_feed import (
    TIMELINE_RESET_S,
    EpochAssembler,
    NmeaFeed,
    gga_correction_age,
    parse_nmea_coord,
    parse_utc_seconds,
)
from backend.src.models.sensor_data import GpsMode


def nmea(body: str) -> str:
    return f"${body}*{reduce(lambda a, b: a ^ b, body.encode(), 0):02X}"


def gga(
    utc: str,
    quality: int | str = 4,
    age: str = "1.0",
    lat: str = "4807.038",
    ns: str = "N",
    lon: str = "01131.000",
    ew: str = "E",
    alt: str = "545.4",
) -> str:
    return nmea(f"GNGGA,{utc},{lat},{ns},{lon},{ew},{quality},12,0.9,{alt},M,46.9,M,{age},0000")


def rmc(utc: str, status: str = "A", mode: str = "R") -> str:
    return nmea(f"GNRMC,{utc},{status},4807.038,N,01131.000,E,0.02,0.00,221126,,,{mode},V")


def gst(utc: str, sd: float = 0.6) -> str:
    return nmea(f"GNGST,{utc},0.010,0.020,0.030,0.000,{sd},{sd},0.050")


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def one(*lines: str, clock: Clock | None = None):
    asm = EpochAssembler(GpsMode.LC29H_UART, clock=clock or Clock())
    out = None
    for line in lines:
        out = asm.feed(line) or out
    return out


# ------------------------------------------------------------------ GPS-06: corrections


@pytest.mark.parametrize(
    ("age", "typical"),
    [("1.0", True), ("0.0", True), ("30.0", True), ("30.1", False), ("999.0", False),
     ("", False), ("nan", False), ("-1.0", False)],
)  # fmt: skip
@pytest.mark.parametrize(("quality", "figure"), [(4, 0.03), (5, 0.20)])
def test_the_typical_rtk_figure_needs_corrections_that_are_there_and_recent(
    age, typical, quality, figure
):
    fix = one(gga("120000.00", quality=quality, age=age), rmc("120000.00"))
    assert fix.rtk_status in ("RTK_FIXED", "RTK_FLOAT") and fix.latitude is not None
    if typical:
        assert fix.accuracy == pytest.approx(figure) and fix.accuracy_source == "assumed_rtk"
    else:
        assert fix.accuracy is None and fix.accuracy_source == "unknown"


def test_a_gst_still_counts_for_an_rtk_fix_without_an_age_of_corrections():
    fix = one(gga("120000.00", age=""), rmc("120000.00"), gst("120000.00", 0.03))
    assert fix.accuracy == pytest.approx(0.03 * 2**0.5) and fix.accuracy_source == "gst"


def test_the_correction_age_limit_is_the_callers():
    lines = (gga("120000.00", age="10.0"), rmc("120000.00"))
    strict = EpochAssembler(GpsMode.LC29H_UART, max_correction_age_s=5.0)
    assert [strict.feed(x) for x in lines][-1].accuracy is None
    loose = EpochAssembler(GpsMode.LC29H_UART, max_correction_age_s=10.0)
    assert [loose.feed(x) for x in lines][-1].accuracy == pytest.approx(0.03)
    assert gga_correction_age(gga("1", age="2.5")) == 2.5 and gga_correction_age(gga("1")) == 1.0


# ------------------------------------------------------------------ GPS-03: time


def test_the_utc_field_is_seconds_of_the_day():
    assert parse_utc_seconds("000000.00") == 0.0
    assert parse_utc_seconds("235959.50") == pytest.approx(86399.5)
    for bad in ("", "1.000", "246000", "12a000", "126000.00", "120000.nan"):
        assert parse_utc_seconds(bad) is None, bad


def test_a_frozen_receiver_that_repeats_one_epoch_is_published_once():
    asm = EpochAssembler(GpsMode.LC29H_UART, clock=Clock())
    published = [asm.feed(x) for x in (gga("120000.00"), rmc("120000.00"))]
    assert published[-1] is not None
    for _ in range(20):  # the same epoch over and over: never a new fix
        assert asm.feed(gga("120000.00")) is None
        assert asm.feed(rmc("120000.00")) is None
    assert asm.refused == 40


def test_an_older_time_after_a_newer_one_is_not_a_new_fix():
    clock = Clock()
    asm = EpochAssembler(GpsMode.LC29H_UART, clock=clock)
    for t in ("120000.00", "120001.00"):
        asm.feed(gga(t))
        assert asm.feed(rmc(t)) is not None
    clock.t += 1.0
    assert asm.feed(gga("115959.00")) is None and asm.feed(rmc("115959.00")) is None
    # and the epoch that does follow is still taken
    asm.feed(gga("120002.00"))
    assert asm.feed(rmc("120002.00")) is not None


def test_the_midnight_wrap_is_time_going_on():
    asm = EpochAssembler(GpsMode.LC29H_UART, clock=Clock())
    asm.feed(gga("235959.00"))
    assert asm.feed(rmc("235959.00")) is not None
    asm.feed(gga("000000.00"))
    assert asm.feed(rmc("000000.00")) is not None


def test_a_receiver_whose_clock_really_went_back_is_followed_after_the_reset_time():
    clock = Clock()
    asm = EpochAssembler(GpsMode.LC29H_UART, clock=clock)
    asm.feed(gga("120000.00"))
    asm.feed(rmc("120000.00"))
    clock.t += TIMELINE_RESET_S / 2
    assert asm.feed(gga("080000.00")) is None
    clock.t += TIMELINE_RESET_S
    asm.feed(gga("080001.00"))
    assert asm.feed(rmc("080001.00")) is not None, "a new time line after a real reset"


def test_an_epoch_with_no_time_carries_no_position():
    fix = one(gga(""), rmc(""))
    assert fix is not None and fix.latitude is None and fix.rtk_status == "NO_FIX"


def test_a_frozen_stream_is_reported_not_just_silent():
    clock = Clock()
    lines = [gga("120000.00"), rmc("120000.00")] + [gga("120000.00")] * 50

    class Port:
        def readline(self, _n):
            clock.t += 0.2
            return (lines.pop(0) + "\r\n").encode() if lines else b""

        def close(self):
            pass

    said: list[str] = []
    feed = NmeaFeed(
        lambda: Port(), GpsMode.LC29H_UART, diag=lambda r, m: said.append(r), clock=clock
    )
    while lines:
        feed._step()
    assert "frozen" in said and "silent" not in said
    _fix, age = feed.snapshot()
    assert age > nmea_feed.SILENCE_REOPEN_S, "the frozen epoch was not re-published as fresh"


# ------------------------------------------------------------------ GPS-10: coordinates


@pytest.mark.parametrize(
    "position",
    [{"lat": "9959.999"}, {"lat": "4860.000"}, {"lon": "19959.999"}, {"ew": "N"}, {"ns": "E"},
     {"lat": ""}, {"lon": ""}, {"lat": "", "lon": ""}, {"lat": "nan"}, {"lat": "-4807.0"}],
)  # fmt: skip
def test_a_fix_whose_coordinates_are_not_a_position_is_no_fix(position):
    fix = one(gga("120000.00", quality=1, **position), rmc("120000.00", mode="A"))
    assert fix.rtk_status == "NO_FIX"
    assert fix.latitude is None and fix.longitude is None and fix.accuracy is None


def test_a_good_coordinate_keeps_the_sign_of_its_hemisphere():
    assert parse_nmea_coord("4807.038", "S", "lat") == pytest.approx(-48.1173)
    assert parse_nmea_coord("01131.000", "W", "lon") == pytest.approx(-11.516667)
    assert parse_nmea_coord("17959.999", "E", "lon") == pytest.approx(179.99998, abs=1e-5)
    assert parse_nmea_coord("01131.000", "N", "lon") is None


def test_a_bad_altitude_alone_is_not_a_reason_to_lose_the_fix():
    fix = one(gga("120000.00", quality=1, alt="nan"), rmc("120000.00", mode="A"))
    assert fix.rtk_status == "GPS_FIX" and fix.altitude is None
    assert fix.latitude == pytest.approx(48.1173)


# ------------------------------------------------------------------ GPS-07 / GPS-09: status


@pytest.mark.parametrize(
    ("quality", "status"),
    [(0, "NO_FIX"), (3, "NO_FIX"), (6, "DEAD_RECKONING"), (7, "MANUAL"), (8, "SIMULATION"),
     (9, "NO_FIX"), (44, "NO_FIX"), ("x", "NO_FIX"), ("", "NO_FIX")],
)  # fmt: skip
def test_a_quality_that_is_not_a_usable_fix_carries_no_position(quality, status):
    fix = one(gga("120000.00", quality=quality), rmc("120000.00", mode="A"), gst("120000.00"))
    assert fix.rtk_status == status
    assert fix.latitude is None and fix.longitude is None and fix.accuracy is None
    assert fix.satellites == 12, "what the receiver does say is still reported"


@pytest.mark.parametrize(("quality", "status"), [(1, "GPS_FIX"), (2, "DGPS"), (4, "RTK_FIXED")])
def test_a_usable_quality_with_a_valid_position_yields_it(quality, status):
    fix = one(gga("120000.00", quality=quality), rmc("120000.00", mode="A"))
    assert fix.rtk_status == status and fix.latitude == pytest.approx(48.1173)


@pytest.mark.parametrize(
    ("kwargs", "status"),
    [({"status": "V"}, "NO_FIX"), ({"status": "V", "mode": "A"}, "NO_FIX"),
     ({"status": "x"}, "NO_FIX"), ({"mode": "N"}, "NO_FIX"), ({"mode": "S"}, "SIMULATION"),
     ({"mode": "E"}, "DEAD_RECKONING"), ({"mode": "M"}, "MANUAL"), ({"mode": "Z"}, "NO_FIX")],
)  # fmt: skip
def test_an_rmc_that_disowns_the_fix_vetoes_a_gga_that_claims_one(kwargs, status):
    fix = one(gga("120000.00", quality=4), rmc("120000.00", **kwargs))
    assert fix.rtk_status == status and fix.latitude is None and fix.accuracy is None


@pytest.mark.parametrize("mode", ["A", "D", "F", "P", "R", ""])
def test_a_lower_but_real_rmc_mode_is_no_veto(mode):
    fix = one(gga("120000.00", quality=4), rmc("120000.00", mode=mode))
    assert fix.rtk_status == "RTK_FIXED" and fix.latitude is not None
