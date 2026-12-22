"""I2C bus scan: which IMU-type chips answer, identified by their ID
registers. The scan only reads; addresses a kernel driver owns ("UU") are
reported, never touched. Live data comes from lawnberry-imu over its socket.
"""

from __future__ import annotations

import glob
import os
import re
import threading
import time

from alta_imu.sampler import I2cBus

# Adapters that are not general-purpose buses (HDMI DDC carries the monitor's EDID).
_SKIP_ADAPTER = re.compile(r"hdmi|ddc|dp aux|edid", re.IGNORECASE)

# address -> what usually lives there
KNOWN_ADDRESSES = {
    0x18: ["LIS3DH", "BMI088 accelerometer"],
    0x19: ["LIS3DH", "BMI088 accelerometer"],
    0x1C: ["LSM9DS1/LIS3MDL magnetometer"],
    0x1D: ["ADXL345 (alt. address)", "LSM303D/LSM9DS0"],
    0x1E: ["LSM9DS1/LIS3MDL magnetometer (alt. address)"],
    0x28: ["BNO055"],
    0x29: ["BNO055 (alt. address)"],
    0x4A: ["BNO080/BNO085/BNO086"],
    0x4B: ["BNO080/BNO085/BNO086"],
    0x53: ["ADXL345"],
    0x68: ["MPU-6050/6500/9250", "ICM-20948", "BMI160/BMI270"],
    0x69: ["MPU-6050/6500/9250 (AD0 high)", "ICM-20948", "BMI160/BMI270"],
    0x6A: ["LSM9DS1", "LSM6DS family"],
    0x6B: ["LSM9DS1", "LSM6DS family"],
}
# Other parts worth naming when they show up next to an IMU.
OTHER_ADDRESSES = {
    0x46: "Sense HAT LED matrix / joystick (ATtiny88)",
    0x50: "EEPROM (HAT ID EEPROM?)",
    0x5C: "LPS25H pressure sensor",
    0x5F: "HTS221 humidity / temperature sensor",
}
# address sets that identify a whole board
BOARDS = (
    ({0x1C, 0x46, 0x5C, 0x5F, 0x6A}, "Raspberry Pi Sense HAT (LSM9DS1 IMU, LPS25H pressure, HTS221 humidity, "
                                     "LED matrix and joystick)"),
)

# (addresses, identification register, {value: chip}). Tried in order; the
# first match identifies the device.
PROBES = (
    ((0x6A, 0x6B), 0x0F, {0x68: "LSM9DS1 accelerometer/gyroscope"}),
    ((0x1C, 0x1E), 0x0F, {0x3D: "LSM9DS1/LIS3MDL magnetometer"}),
    ((0x68, 0x69), 0x75, {0x68: "MPU-6050", 0x70: "MPU-6500", 0x71: "MPU-9250", 0x73: "MPU-9255",
                          0x19: "MPU-6886"}),
    ((0x68, 0x69), 0x00, {0xEA: "ICM-20948", 0xD1: "BMI160", 0x24: "BMI270"}),
    ((0x6A, 0x6B), 0x0F, {0x69: "LSM6DS3/LSM6DS33", 0x6A: "LSM6DSL/LSM6DS3TR-C",
                          0x6B: "LSM6DSR/LSM6DSM/ISM330DHCX", 0x6C: "LSM6DSO/LSM6DSOX"}),
    ((0x53, 0x1D), 0x00, {0xE5: "ADXL345"}),
    ((0x28, 0x29), 0x00, {0xA0: "BNO055"}),
    ((0x18, 0x19), 0x0F, {0x33: "LIS3DH"}),
    ((0x18, 0x19), 0x00, {0x1E: "BMI088 accelerometer"}),
)
BNO08X_ADDRESSES = (0x4A, 0x4B)


def parse_i2cdetect(text: str) -> dict[int, str]:
    """`i2cdetect -y N` -> {address: "found" | "driver"}."""
    found = {}
    for line in text.splitlines():
        row, sep, cells = line.partition(":")
        if not sep or not re.fullmatch(r"[0-7]0", row.strip()):
            continue
        base = int(row.strip(), 16)
        # Each cell is three characters wide; the first row starts with blanks.
        for index in range(16):
            cell = cells[1 + 3 * index:3 + 3 * index].strip()
            if cell == "UU":
                found[base + index] = "driver"
            elif re.fullmatch(r"[0-9a-f]{2}", cell):
                found[base + index] = "found"
    return found


class I2cDev:
    """Identification reads through /dev/i2c-N (combined transfers, so the
    Sense HAT sampler on the same bus cannot interleave)."""

    def __init__(self, dev_dir: str = "/dev"):
        self.dev_dir = dev_dir

    def read(self, bus: int, address: int, register: int, length: int) -> bytes:
        handle = I2cBus(os.path.join(self.dev_dir, f"i2c-{bus}"))
        try:
            return handle.read(address, register, length)
        finally:
            handle.close()


class Imu:
    def __init__(self, runner, *, i2c=None, sys_root: str = "/sys", dev_root: str = "/dev"):
        self._run = runner
        self._i2c = i2c or I2cDev(dev_root)
        self._sys = sys_root
        self._dev = dev_root
        self._lock = threading.Lock()
        self._scan: dict | None = None

    def buses(self) -> list[dict]:
        buses = []
        for path in glob.glob(os.path.join(self._sys, "bus/i2c/devices/i2c-*")):
            suffix = os.path.basename(path)[4:]
            if not suffix.isdigit():
                continue
            try:
                with open(os.path.join(path, "name"), encoding="utf-8", errors="replace") as handle:
                    name = handle.read().strip()
            except OSError:
                name = ""
            buses.append({"bus": int(suffix), "name": name,
                          "skipped": "display (HDMI) bus, not scanned" if _SKIP_ADAPTER.search(name) else ""})
        buses.sort(key=lambda bus: bus["bus"])
        return buses

    def _identify(self, bus: int, address: int) -> dict:
        device = {"address": f"0x{address:02x}", "candidates": KNOWN_ADDRESSES.get(address, []),
                  "chip": "", "note": OTHER_ADDRESSES.get(address, "")}
        if address in BNO08X_ADDRESSES:
            device["chip"] = "BNO08x (likely)"
            device["note"] = "BNO08x sensors speak the SHTP packet protocol; identified by address only."
            return device
        for addresses, register, ids in PROBES:
            if address not in addresses:
                continue
            try:
                value = self._i2c.read(bus, address, register, 1)[0]
            except OSError as exc:
                device["note"] = f"Identification read failed: {exc.strerror or exc}"
                return device
            if value in ids:
                device["chip"] = ids[value]
                return device
        if not device["candidates"]:
            return device
        if not device["note"]:
            device["note"] = "Responds at a known IMU address, but no identification register matched."
        return device

    def _do_scan(self) -> dict:
        buses = self.buses()
        for bus in buses:
            bus["devices"] = []
            if bus["skipped"]:
                continue
            result = self._run(["i2cdetect", "-y", str(bus["bus"])], timeout=20)
            if result.returncode != 0:
                bus["error"] = result.stderr.strip() or f"i2cdetect failed (exit {result.returncode})"
                continue
            found = parse_i2cdetect(result.stdout)
            bus["board"] = next((name for addresses, name in BOARDS if addresses <= set(found)), "")
            for address, how in sorted(found.items()):
                if how == "driver":
                    bus["devices"].append({"address": f"0x{address:02x}",
                                           "candidates": KNOWN_ADDRESSES.get(address, []), "chip": "",
                                           "note": "A kernel driver owns this address."})
                else:
                    bus["devices"].append(self._identify(bus["bus"], address))
        return {"buses": buses, "scanned_at": time.time()}

    def _serial_ports(self) -> list[str]:
        ports = []
        for pattern in ("ttyAML*", "ttyS*", "ttyUSB*", "ttyACM*"):
            ports += sorted(os.path.basename(p) for p in glob.glob(os.path.join(self._dev, pattern)))
        return ports

    def _overlays(self) -> list[str]:
        result = self._run(["ldto", "active"], timeout=10)
        if result.returncode != 0:
            return []
        return [line.strip() for line in result.stdout.splitlines() if line.strip() and not line.startswith("#")]

    def state(self, rescan: bool = False) -> dict:
        """The last scan (made on first use and on `rescan`)."""
        with self._lock:
            if rescan or self._scan is None:
                self._scan = self._do_scan()
            scan = self._scan
        scannable = [bus for bus in scan["buses"] if not bus["skipped"]]
        imus = [device for bus in scannable for device in bus["devices"] if device["candidates"]]
        return {
            **scan,
            "detected": imus,
            "header_bus": bool(scannable),
            "serial_ports": self._serial_ports(),
            "overlays": self._overlays(),
        }
