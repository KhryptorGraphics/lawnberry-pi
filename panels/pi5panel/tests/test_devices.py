"""The Devices tab lists what /sys and /dev show; it never opens or scans anything."""

import os
import tempfile
import unittest

from fakes import make_root, write

from pi5panel.devices import Devices


class DevicesTests(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.roots = make_root(self._dir.name)
        self.devices = Devices(
            sys_root=self.roots["sys"], dev_root=self.roots["dev"], wall=lambda: 7.0
        )

    def test_pci_names_the_hailo_and_the_driver(self):
        by_address = {d["address"]: d for d in self.devices.pci()}
        hailo = by_address["0001:01:00.0"]
        self.assertEqual(hailo["name"], "Hailo-8 AI accelerator")
        self.assertEqual(hailo["driver"], "hailo")
        self.assertEqual(hailo["class"], "Co-processor")
        self.assertEqual(by_address["0001:00:00.0"]["class"], "PCI bridge")
        self.assertEqual(by_address["0002:01:00.0"]["name"], "Raspberry Pi RP1 I/O controller")

    def test_an_unknown_pci_device_shows_its_ids(self):
        path = os.path.join(self.roots["sys"], "bus/pci/devices/0003:00:00.0")
        for name, value in (("vendor", "0xabcd"), ("device", "0x1234"), ("class", "0x999999")):
            write(os.path.join(path, name), value + "\n")
        entry = next(d for d in self.devices.pci() if d["address"] == "0003:00:00.0")
        self.assertEqual(
            (entry["name"], entry["vendor"], entry["device"]), ("", "0xabcd", "0x1234")
        )
        self.assertEqual(entry["driver"], "")

    def test_usb_lists_devices_not_interfaces_and_flags_hubs(self):
        os.makedirs(
            os.path.join(self.roots["sys"], "bus/usb/devices/1-1:1.0")
        )  # an interface: no idVendor
        usb = {d["bus_path"]: d for d in self.devices.usb()}
        self.assertEqual(set(usb), {"usb1", "1-1"})
        self.assertTrue(usb["usb1"]["hub"])
        self.assertFalse(usb["1-1"]["hub"])
        self.assertEqual(usb["1-1"]["product"], "3D USB Camera")
        self.assertEqual(usb["1-1"]["speed_mbps"], "480")

    def test_serial_ports_resolve_their_target(self):
        (port,) = self.devices.serial()
        self.assertEqual(port["id"], "usb-Silicon_Labs_CP2102N-if00-port0")
        self.assertTrue(port["device"].endswith("ttyUSB0"))

    def test_video_nodes_sort_numerically(self):
        nodes = [v["node"] for v in self.devices.video()]
        self.assertEqual(nodes, ["/dev/video0", "/dev/video1", "/dev/video2", "/dev/video20"])
        self.assertTrue(all(v["present"] for v in self.devices.video()))

    def test_a_video_name_without_a_device_node_is_not_present(self):
        os.unlink(os.path.join(self.roots["dev"], "video2"))
        entry = next(v for v in self.devices.video() if v["node"] == "/dev/video2")
        self.assertFalse(entry["present"])

    def test_i2c_buses_are_listed_never_scanned(self):
        buses = self.devices.i2c()
        self.assertEqual([b["bus"] for b in buses], ["/dev/i2c-11", "/dev/i2c-13", "/dev/i2c-14"])
        self.assertEqual(buses[2]["name"], "rp1-i2c")

    def test_no_i2c_bus_means_an_empty_list(self):
        with tempfile.TemporaryDirectory() as empty:
            self.assertEqual(Devices(sys_root=empty, dev_root=empty).i2c(), [])

    def test_accelerators(self):
        self.assertEqual(self.devices.accelerators(), [{"node": "/dev/hailo0", "present": True}])
        os.unlink(os.path.join(self.roots["dev"], "hailo0"))
        self.assertEqual(self.devices.accelerators(), [])

    def test_state_has_every_group_and_a_read_time(self):
        state = self.devices.state()
        self.assertEqual(
            set(state), {"pci", "usb", "serial", "video", "i2c", "accelerators", "read_at"}
        )
        self.assertEqual(state["read_at"], 7.0)


if __name__ == "__main__":
    unittest.main()
