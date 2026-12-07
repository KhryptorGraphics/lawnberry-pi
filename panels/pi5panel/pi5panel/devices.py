"""The Devices tab: what is attached to this Pi, read from /sys and /dev (list only).

PCI devices (the Hailo-8 sits on PCIe), USB devices, serial ports by id, video nodes
and I2C buses. Nothing is probed or opened: a bus is listed, never scanned.
"""

from __future__ import annotations

import glob
import os
import time

from .files import read_text

# (vendor, device) -> name, for the parts this Pi carries; others show their IDs.
PCI_NAMES = {
    ("0x1e60", "0x2864"): "Hailo-8 AI accelerator",
    ("0x1e60", "0x45c4"): "Hailo-8L AI accelerator",
    ("0x14e4", "0x2712"): "Broadcom BCM2712 PCIe bridge",
    ("0x1de4", "0x0001"): "Raspberry Pi RP1 I/O controller",
}
PCI_CLASSES = {
    "0x0604": "PCI bridge",
    "0x0200": "Ethernet controller",
    "0x0b40": "Co-processor",
    "0x1200": "Processing accelerator",
    "0x0108": "NVMe controller",
}
USB_HUB_CLASS = "09"


class Devices:
    def __init__(self, *, sys_root: str = "/sys", dev_root: str = "/dev", wall=time.time):
        self._sys = sys_root
        self._dev = dev_root
        self._wall = wall

    def _read(self, *parts: str) -> str:
        return read_text(os.path.join(*parts)).strip()

    def pci(self) -> list[dict]:
        devices = []
        for path in sorted(glob.glob(os.path.join(self._sys, "bus/pci/devices/*"))):
            vendor, device = self._read(path, "vendor"), self._read(path, "device")
            klass = self._read(path, "class")
            try:
                driver = os.path.basename(os.readlink(os.path.join(path, "driver")))
            except OSError:
                driver = ""
            devices.append(
                {
                    "address": os.path.basename(path),
                    "vendor": vendor,
                    "device": device,
                    "name": PCI_NAMES.get((vendor, device), ""),
                    "class": PCI_CLASSES.get(klass[:6], klass),
                    "driver": driver,
                }
            )
        return devices

    def usb(self) -> list[dict]:
        devices = []
        for path in sorted(glob.glob(os.path.join(self._sys, "bus/usb/devices/*"))):
            vendor = self._read(path, "idVendor")
            if not vendor:
                continue  # an interface, not a device
            devices.append(
                {
                    "bus_path": os.path.basename(path),
                    "vendor": vendor,
                    "product_id": self._read(path, "idProduct"),
                    "manufacturer": self._read(path, "manufacturer"),
                    "product": self._read(path, "product"),
                    "speed_mbps": self._read(path, "speed"),
                    "hub": self._read(path, "bDeviceClass") == USB_HUB_CLASS,
                }
            )
        return devices

    def serial(self) -> list[dict]:
        ports = []
        for path in sorted(glob.glob(os.path.join(self._dev, "serial/by-id/*"))):
            target = os.path.realpath(path)
            ports.append({"id": os.path.basename(path), "device": target})
        return ports

    def video(self) -> list[dict]:
        nodes = []
        for path in glob.glob(os.path.join(self._sys, "class/video4linux/video*")):
            name = os.path.basename(path)
            number = name[5:]
            nodes.append(
                {
                    "node": f"/dev/{name}",
                    "name": self._read(path, "name"),
                    "present": os.path.exists(os.path.join(self._dev, name)),
                    "_sort": int(number) if number.isdigit() else 1 << 30,
                }
            )
        nodes.sort(key=lambda n: n.pop("_sort"))
        return nodes

    def i2c(self) -> list[dict]:
        buses = []
        for path in glob.glob(os.path.join(self._dev, "i2c-*")):
            name = os.path.basename(path)
            number = name[4:]
            buses.append(
                {
                    "bus": f"/dev/{name}",
                    "name": self._read(self._sys, "class/i2c-dev", name, "name")
                    or self._read(self._sys, "bus/i2c/devices", name, "name"),
                    "_sort": int(number) if number.isdigit() else 1 << 30,
                }
            )
        buses.sort(key=lambda b: b.pop("_sort"))
        return buses

    def accelerators(self) -> list[dict]:
        return [
            {"node": "/dev/" + os.path.basename(path), "present": True}
            for path in sorted(glob.glob(os.path.join(self._dev, "hailo*")))
        ]

    def state(self) -> dict:
        return {
            "pci": self.pci(),
            "usb": self.usb(),
            "serial": self.serial(),
            "video": self.video(),
            "i2c": self.i2c(),
            "accelerators": self.accelerators(),
            "read_at": self._wall(),
        }
