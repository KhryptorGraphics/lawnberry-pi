"""Real command output recorded on the boards, replayed to the HaLow link monitor.

The files are in ``tests/fixtures/halow/``: each is the stdout and stderr one command printed
on one board (the comment above each recording names the board and the command). They are
read as they were recorded, so a test runs the service's real parsing and rules against what
the radios, the routing tables and ``ping`` actually said.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "halow"


@dataclass(frozen=True)
class Recording:
    """The stdout and stderr one command printed on one board, and its exit status."""

    file: str
    rc: int

    @property
    def output(self) -> str:
        return (FIXTURES / self.file).read_text(encoding="utf-8")


# Recorded 2026-12-07 unless the name says otherwise.
#: Pi 5 (192.168.1.60): `iw dev halow0 link`, associated to the Orange Pi 4 Pro AP.
IW_PI5 = Recording("pi5-iw-link-orangepi4pro.txt", 0)
#: Alta (192.168.1.63): `iw dev halow0 link`, the same AP; its newer iw prints tabs.
IW_ALTA = Recording("alta-iw-link-orangepi4pro.txt", 0)
#: Pi 5 on 2026-11-07, associated to the retired Pi Zero AP "giggahalow"
#: (hardware/halow/alta-pi/sweep-evidence/0m-20261107T170701Z/cl-iface.txt).
IW_PI5_PI_ZERO = Recording("pi5-iw-link-giggahalow-20261107.txt", 0)
#: Orange Pi (192.168.1.61): `iw dev wlp1s0 link`, a managed station with no association.
IW_NOT_CONNECTED = Recording("orangepi-wlp1s0-iw-link-not-connected.txt", 0)
#: The development workstation: `iw dev halow0 link` where no such interface exists.
IW_NO_DEVICE = Recording("workstation-iw-link-no-such-device.txt", 237)
#: Pi 5: `ip route get 192.168.1.61` -> dev wlan0 (its Wi-Fi has the lower metric).
ROUTE_PI5 = Recording("pi5-ip-route-get-ap.txt", 0)
#: Alta: `ip route get 192.168.1.61` -> dev wlx3c330000831e (its USB Wi-Fi).
ROUTE_ALTA = Recording("alta-ip-route-get-ap.txt", 0)
#: Pi 5: `ip route get 192.0.2.1` -> via 192.168.1.1 dev wlan0.
ROUTE_PI5_UNANSWERED = Recording("pi5-ip-route-get-documentation-address.txt", 0)
#: Pi 5: `ping -I halow0 -c 3 -W 3 192.168.1.61`, three replies.
PING_PI5 = Recording("pi5-ping-bound-ap.txt", 0)
#: Alta: `ping -I halow0 -c 3 -W 3 192.168.1.61`, three replies.
PING_ALTA = Recording("alta-ping-bound-ap.txt", 0)
#: Pi 5: `ping -I halow0 -c 3 -W 3 192.0.2.1` (a documentation address nothing answers).
PING_NO_REPLY = Recording("pi5-ping-bound-no-reply.txt", 1)
#: The address of that recording.
UNANSWERED = "192.0.2.1"
#: Pi 5: `setpriv --no-new-privs ping -I halow0 -c 3 -W 3 192.168.1.61`: the backend's
#: sandbox (NoNewPrivileges) without the unit's CAP_NET_RAW grant.
PING_NO_CAP = Recording("pi5-ping-bound-no-cap-net-raw.txt", 2)
#: Pi 5: `ip -4 -o addr show dev halow0`, holding 10.41.254.3/16 besides its LAN lease.
ADDR_PI5 = Recording("pi5-ip-addr-halow0.txt", 0)
#: Alta: `ip -4 -o addr show dev halow0`, its LAN lease only.
ADDR_ALTA = Recording("alta-ip-addr-halow0.txt", 0)

#: The access point's address and SSID as the stations see them.
AP = "192.168.1.61"
AP_SSID = "orangepi4pro-halow0"
AP_BSSID = "a8:dd:9f:4d:c6:b1"


#: The house router, as the Pi 5's HaLow lease names it.
ROUTER = "192.168.1.1"


class RecordedHost:
    """Answers the service's commands with recorded output and keeps what it ran.

    ``default_route`` is what `ip -4 route show table main default dev halow0` prints (empty:
    the lease brought no gateway), ``beyond`` what a ping to any address but the access point
    and :data:`UNANSWERED` says.

    ``iw``, ``route``, ``ping`` and ``addr`` choose the recording each command
    answers with; ``associated=False`` is the recorded ``Not connected.``. The
    two privileged ladder commands (``ip addr add``, ``systemctl restart``) are
    recorded and answered as succeeding, so the ladder tests see what the
    service would do.
    """

    def __init__(
        self,
        *,
        iw: Recording = IW_PI5,
        associated: bool = True,
        route: Recording = ROUTE_PI5,
        ping: Recording = PING_PI5,
        addr: Recording = ADDR_PI5,
        driver: str = "morse_spi",
        interfaces: list[str] | None = None,
        halow_interface: str = "halow0",
        ping_output: str | None = None,
        default_route: str = "",
        beyond: Recording = PING_PI5,
    ) -> None:
        self.iw = iw if associated else IW_NOT_CONNECTED
        self.route = route
        self.ping = ping
        self.addr = addr
        self.driver = driver
        self.halow_interface = halow_interface
        self.interfaces = interfaces if interfaces is not None else ["eth0", "halow0", "wlan0"]
        self.ping_output = ping_output
        self.default_route = default_route
        self.beyond = beyond
        self.commands: list[list[str]] = []

    @property
    def associated(self) -> bool:
        return self.iw is not IW_NOT_CONNECTED

    @associated.setter
    def associated(self, value: bool) -> None:
        self.iw = IW_PI5 if value else IW_NOT_CONNECTED

    def run(self, cmd: list[str], timeout: float) -> tuple[int, str]:
        self.commands.append(cmd)
        joined = " ".join(cmd)
        if joined.startswith("iw dev"):
            return self.iw.rc, self.iw.output
        if joined.startswith("ip route get"):
            return self.route.rc, self.route.output
        if joined.startswith("ip -4 route show table main default dev"):
            return 0, self.default_route
        if joined.startswith("ip -4 -o addr show"):
            return self.addr.rc, self.addr.output
        if joined.startswith("ip addr add"):
            return 0, ""
        if joined.startswith("ping"):
            if self.ping_output is not None:
                return (0 if " 0 received" not in self.ping_output else 1), self.ping_output
            answer = self.ping if cmd[-1] in (AP, UNANSWERED) else self.beyond
            return answer.rc, answer.output
        if joined.startswith("systemctl restart"):
            return 0, ""
        return 1, f"unhandled command: {joined}"

    def driver_of(self, interface: str) -> str:
        # Only the interface named by ``halow_interface`` is bound to the radio.
        if interface == self.halow_interface:
            return self.driver
        return "other_driver"

    def list_interfaces(self) -> list[str]:
        return list(self.interfaces)

    def ran(self, prefix: str) -> bool:
        return any(" ".join(cmd).startswith(prefix) for cmd in self.commands)

    def pings(self) -> list[list[str]]:
        return [cmd for cmd in self.commands if cmd[0] == "ping"]
