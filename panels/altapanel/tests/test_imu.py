import os
import tempfile
import unittest

from fakes import I2CDETECT_MPU, FakeI2c, FakeRunner
from altapanel.imu import Imu, parse_i2cdetect


def detect_output(*addresses, driver=()):
    """Build `i2cdetect -y N` output with devices at the given addresses."""
    lines = ["     0  1  2  3  4  5  6  7  8  9  a  b  c  d  e  f"]
    for row in range(0, 0x80, 0x10):
        cells = []
        for address in range(row, row + 16):
            if address < 0x03 or address > 0x77:
                cells.append("  ")
            elif address in driver:
                cells.append("UU")
            elif address in addresses:
                cells.append(f"{address:02x}")
            else:
                cells.append("--")
        lines.append(f"{row:02x}: " + " ".join(cells))
    return "\n".join(lines) + "\n"


class ParseTest(unittest.TestCase):
    def test_real_layout(self):
        self.assertEqual(parse_i2cdetect(I2CDETECT_MPU), {0x50: "driver", 0x68: "found"})

    def test_edges_and_noise(self):
        found = parse_i2cdetect(detect_output(0x03, 0x4A, 0x77, driver=(0x1D,)))
        self.assertEqual(found, {0x03: "found", 0x1D: "driver", 0x4A: "found", 0x77: "found"})
        self.assertEqual(parse_i2cdetect("Error: Could not open file\n"), {})


class ImuCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.sys_root = os.path.join(self.dir.name, "sys")
        self.dev_root = os.path.join(self.dir.name, "dev")
        os.makedirs(self.dev_root)
        for name in ("ttyAML0", "ttyS1"):
            open(os.path.join(self.dev_root, name), "w").close()
        self.runner = FakeRunner()

    def adapter(self, bus, name):
        path = os.path.join(self.sys_root, f"bus/i2c/devices/i2c-{bus}")
        os.makedirs(path)
        with open(os.path.join(path, "name"), "w") as handle:
            handle.write(name + "\n")

    def imu(self, devices):
        self.i2c = FakeI2c(devices)
        return Imu(self.runner, i2c=self.i2c, sys_root=self.sys_root, dev_root=self.dev_root)


class DetectionTest(ImuCase):
    def test_only_the_hdmi_bus(self):
        """The Alta as found: just the HDMI DDC adapter, which is never scanned."""
        self.adapter(0, "DesignWare HDMI")
        state = self.imu({}).state()
        self.assertFalse(state["header_bus"])
        self.assertEqual(state["buses"][0]["skipped"], "display (HDMI) bus, not scanned")
        self.assertEqual(state["detected"], [])
        self.assertEqual(self.runner.argvs("i2cdetect"), [])
        self.assertEqual(state["serial_ports"], ["ttyAML0", "ttyS1"])
        self.assertEqual(state["overlays"], ["halow", "i2c-2"])

    def test_sense_hat(self):
        """The HAT on the Alta: identified chips, the board, and no read of the LED controller."""
        self.adapter(1, "Meson I2C adapter")
        self.runner.i2c = {1: detect_output(0x1C, 0x46, 0x5C, 0x5F, 0x6A)}
        state = self.imu({(1, 0x6A): {0x0F: 0x68}, (1, 0x1C): {0x0F: 0x3D}}).state()
        self.assertIn("Sense HAT", state["buses"][0]["board"])
        names = {d["address"]: d["chip"] or d["note"] for d in state["buses"][0]["devices"]}
        self.assertEqual(names["0x6a"], "LSM9DS1 accelerometer/gyroscope")
        self.assertEqual(names["0x1c"], "LSM9DS1/LIS3MDL magnetometer")
        self.assertIn("LED matrix", names["0x46"])
        self.assertEqual({address for _, address, _, _ in self.i2c.reads}, {0x1C, 0x6A})

    def test_identification_by_register(self):
        self.adapter(1, "ffd1c000.i2c")
        self.runner.i2c = {1: detect_output(0x4A, 0x53, 0x68, 0x6A, 0x28, 0x50, driver=(0x69,))}
        imu = self.imu({
            (1, 0x68): {0x75: 0x71},                    # MPU-9250
            (1, 0x6A): {0x0F: 0x6C},                    # LSM6DSO
            (1, 0x53): {0x00: 0xE5},                    # ADXL345
            (1, 0x28): {0x00: 0xA0},                    # BNO055
        })
        state = imu.state()
        chips = {d["address"]: d["chip"] for d in state["buses"][0]["devices"]}
        self.assertEqual(chips, {"0x28": "BNO055", "0x4a": "BNO08x (likely)", "0x50": "", "0x53": "ADXL345",
                                 "0x68": "MPU-9250", "0x69": "", "0x6a": "LSM6DSO/LSM6DSOX"})
        self.assertEqual({d["address"] for d in state["detected"]}, {"0x28", "0x4a", "0x53", "0x68", "0x69", "0x6a"})
        # Never touched: the BNO08x (SHTP), the driver-owned address, the non-IMU 0x50.
        touched = {address for _, address, _, _ in self.i2c.reads}
        self.assertFalse(touched & {0x4A, 0x69, 0x50})

    def test_unknown_id_and_driver_owned(self):
        self.adapter(1, "i2c")
        self.runner.i2c = {1: detect_output(0x68, driver=(0x6B,))}
        state = self.imu({(1, 0x68): {0x75: 0x00, 0x00: 0x00}}).state()
        devices = {d["address"]: d for d in state["buses"][0]["devices"]}
        self.assertEqual(devices["0x68"]["chip"], "")
        self.assertIn("no identification register matched", devices["0x68"]["note"])
        self.assertIn("kernel driver", devices["0x6b"]["note"])
        self.assertNotIn(0x6B, {address for _, address, _, _ in self.i2c.reads})

    def test_scan_is_kept_until_a_rescan(self):
        self.adapter(1, "i2c")
        self.runner.i2c = {1: detect_output()}
        imu = self.imu({})
        imu.state()
        imu.state()
        self.assertEqual(len(self.runner.argvs("i2cdetect")), 1)
        imu.state(rescan=True)
        self.assertEqual(len(self.runner.argvs("i2cdetect")), 2)

    def test_i2cdetect_failure_is_reported(self):
        self.adapter(2, "i2c")
        state = self.imu({}).state()
        self.assertIn("Could not open", state["buses"][0]["error"])


if __name__ == "__main__":
    unittest.main()
