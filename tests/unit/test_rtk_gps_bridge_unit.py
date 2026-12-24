"""systemd/rtk-rover/rtk-gps-bridge.service: who may reach the GNSS receiver's two ports.

str2str listens on every address, and what arrives on TCP 5016 is written to the receiver. The
unit's IP filter is read the way systemd applies it (systemd.resource-control(5)): an address in
IPAddressAllow= may connect, any other is refused when IPAddressDeny= covers it.
"""

from __future__ import annotations

import ipaddress
import re
from pathlib import Path

import pytest

UNIT = Path(__file__).resolve().parents[2] / "systemd/rtk-rover/rtk-gps-bridge.service"
SYMBOLS = {
    "any": ("0.0.0.0/0", "::/0"),
    "localhost": ("127.0.0.0/8", "::1/128"),
    "link-local": ("169.254.0.0/16", "fe80::/64"),
    "multicast": ("224.0.0.0/4", "ff00::/8"),
}


def service_values(key: str) -> list[str]:
    section = UNIT.read_text().split("[Service]")[1].split("\n[")[0]
    return re.findall(rf"^{key}=(.*)$", section, re.MULTILINE)


def covered(key: str, address: str) -> bool:
    networks: list[str] = []
    for value in service_values(key):
        words = value.split()
        if not words:  # an empty assignment clears what came before
            networks = []
        for word in words:
            networks.extend(SYMBOLS.get(word, (word,)))
    ip = ipaddress.ip_address(address)
    return any(
        ip in network
        for network in map(ipaddress.ip_network, networks)
        if network.version == ip.version
    )


def may_connect(address: str) -> bool:
    return covered("IPAddressAllow", address) or not covered("IPAddressDeny", address)


@pytest.mark.parametrize("address", ["127.0.0.1", "::1"])
def test_this_machine_reaches_both_ports(address):
    (command,) = service_values("ExecStart")
    assert re.findall(r"tcpsvr://[^: ]*:(\d+)", command) == ["5015", "5016"]
    assert may_connect(address)


@pytest.mark.parametrize("address", ["192.0.2.64", "10.73.56.2", "2001:db8::1", "fe80::1"])
def test_no_other_machine_writes_to_the_receiver(address):
    assert not may_connect(address)
