"""How the relay tells the LAN where the access point's clients are."""

import socket
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from netpanel import ap

RELAY_MAC = "02:00:00:00:00:36"
PI, ALTA = "02:00:00:00:00:60", "a8:dd:9f:4d:c6:17"
EVERYONE = "ff:ff:ff:ff:ff:ff"
STATIONS = f"""Station {PI.upper()} (on halow0)
\tinactive time:\t620 ms
\tsignal:  \t-48 dBm
Station {ALTA} (on halow0)
\tinactive time:\t{{alta_idle}} ms
\tsignal:  \t-36 dBm
"""


class Wire:
    """Stands in for the raw socket and reads the ARP frames back."""

    def __init__(self):
        self.said = []

    def __call__(self, *_args):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def bind(self, address):
        self.interface = address[0]

    def send(self, frame):
        def mac(raw):
            return ":".join(f"{byte:02x}" for byte in raw)

        kind, hardware, protocol, hlen, plen, operation = struct.unpack("!HHHBBH", frame[12:22])
        assert (kind, hardware, protocol, hlen, plen, operation) == (0x0806, 1, 0x0800, 6, 4, 2), "not an ARP reply"
        self.said.append(
            {
                "to": mac(frame[0:6]),
                "from": mac(frame[6:12]),
                "ip": socket.inet_ntoa(frame[28:32]),
                "is_at": mac(frame[22:28]),
                "asked_by": socket.inet_ntoa(frame[38:42]),
            }
        )


class RelayAnnouncementTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.net = Path(folder.name)
        for path in ("br-ap/brif/halow0", "halow0/phy80211", "wlan0"):
            (self.net / path).mkdir(parents=True)
        (self.net / "wlan0/address").write_text(RELAY_MAC + "\n")
        self.alta_idle = 1300
        self.wire = Wire()
        self.on_bridge = [
            {"dst": "192.168.1.245", "lladdr": PI, "state": ["REACHABLE"]},
            {"dst": "192.168.1.93", "lladdr": ALTA, "state": ["STALE"]},
        ]
        self.on_uplink = [
            {"dst": "192.168.1.64", "lladdr": "02:00:00:00:00:64", "state": ["REACHABLE"]},
            {"dst": "192.168.1.70", "state": ["FAILED"]},
        ]
        for name, value in {"NET": self.net, "_run": self.run_command, "_json": self.read_json}.items():
            patch = mock.patch.object(ap, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        patch = mock.patch.object(ap.socket, "socket", self.wire)
        patch.start()
        self.addCleanup(patch.stop)

    def run_command(self, argv, **_options):
        text = STATIONS.format(alta_idle=self.alta_idle) if argv[:2] == ["iw", "dev"] else ""
        return mock.Mock(stdout=text, stderr="", returncode=0)

    def read_json(self, argv):
        return self.on_bridge if argv[-1] == ap.BRIDGE else self.on_uplink

    def round(self, known=None):
        known = {} if known is None else known
        present = ap._present_macs()
        ap._sync_clients("wlan0", "192.168.1.36/24", known, present)
        ap._announce("wlan0", known, present)
        return known

    def test_clients_are_announced_to_everyone_and_to_each_neighbour(self):
        self.round()
        self.assertEqual(self.wire.interface, "wlan0")
        self.assertEqual(
            {(said["ip"], said["to"], said["asked_by"]) for said in self.wire.said},
            {
                ("192.168.1.245", EVERYONE, "192.168.1.245"),
                ("192.168.1.93", EVERYONE, "192.168.1.93"),
                ("192.168.1.245", "02:00:00:00:00:64", "192.168.1.64"),
                ("192.168.1.93", "02:00:00:00:00:64", "192.168.1.64"),
            },
        )
        self.assertEqual({said["is_at"] for said in self.wire.said}, {RELAY_MAC})
        self.assertEqual({said["from"] for said in self.wire.said}, {RELAY_MAC})

    def test_the_page_lists_a_client_at_the_address_the_relay_serves(self):
        self.on_bridge.append({"dst": "10.73.56.1", "lladdr": PI, "state": ["STALE"]})   # its cable to the Alta
        with mock.patch.object(ap, "relay_state", lambda: {"uplink": "wlan0", "address": "192.168.1.36/24"}):
            clients = ap._clients({"ap_iface": "halow0", "kind": "halow"})
        self.assertEqual({c["mac"]: c["ip"] for c in clients}, {PI: "192.168.1.245", ALTA: "192.168.1.93"})

    def test_a_client_that_moved_to_another_access_point_is_not_claimed(self):
        # hostapd still lists it for minutes; the other access point announces it by now.
        self.alta_idle = 40_000
        known = self.round()
        self.assertIn("192.168.1.93", known)
        self.assertEqual({said["ip"] for said in self.wire.said}, {"192.168.1.245"})

    def test_an_uplink_that_vanished_does_not_end_the_relay(self):
        known = {"192.168.1.245": PI}
        (self.net / "wlan0/address").unlink()
        ap._announce("wlan0", known, ap._present_macs())
        self.assertEqual(self.wire.said, [])


if __name__ == "__main__":
    unittest.main()
