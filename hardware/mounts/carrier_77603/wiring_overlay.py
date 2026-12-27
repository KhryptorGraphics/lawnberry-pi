#!/usr/bin/env python3
# ruff: noqa: E501, E741
"""Draw the wiring diagram over the top view of the loaded, flat carrier.

Usage: python3 wiring_overlay.py   (after probe_carrier.py has rendered prev_carrier_flat_loaded.png)

Reads prev_carrier_flat_loaded.png, writes prev_carrier_flat_loaded_wiring.png.

Every line on the picture is one cable, labelled in plain words with what to connect, and coded
(P1, S5 ...) to the table beside it, which gives the pins, channels, addresses and values the
architecture documents, the owner's rulings and the configs state. Nothing here is terminal-level
installation wiring: docs/2026-10-30-dual-controller-electrical-model.md calls itself conditional.
Sources: EM = dual-controller-electrical-model, ID = integrated-hardware-and-control-decisions,
CH = config/hardware.yaml, MR = hardware/mounts/README, "ruling R.." and "conflict C1" =
plan/2026-11-22-alignment/00-decisions.md.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
SRC = HERE / "prev_carrier_flat_loaded.png"
OUT = HERE / "prev_carrier_flat_loaded_wiring.png"
X0, X1, Y0, Y1 = -192.0, 195.1, -198.3, 61.5  # flat-pose extents of the carrier, model mm
MARGIN = (620, 330, 620, 380)  # left, top, right, bottom, px round the render
MODEL_PX = 2600  # the carrier is enlarged to this width
TABLE_W = 1900
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
COL = {
    "P": (200, 30, 30),
    "I": (20, 90, 200),
    "S": (225, 120, 0),
    "R": (20, 140, 60),
    "D": (130, 50, 170),
    "A": (90, 90, 90),
}
GROUP = {
    "P": "POWER",
    "I": "I2C DATA BUS",
    "S": "SERVO SIGNAL",
    "R": "RELAYS",
    "D": "DATA LINKS",
    "A": "ANTENNA (RF)",
}
STATE = {
    "ok": ("READY", (20, 130, 60)),
    "check": ("CHECK FIRST", (205, 120, 0)),
    "tbd": ("NOT DECIDED", (190, 30, 30)),
}
ON = {  # unit -> model (x, y) where its wires attach
    "PI": (-30, 40),
    "ALTA": (-30, 4),
    "STACK": (-3, 22),
    "K_PI": (23, -152),
    "K_ALTA": (-23, -152),
    "PCA_PI": (157, -147),
    "PCA_ALTA": (157, -177),
    "MUX": (101, -162),
    "USBC_PI": (103, -102),
    "USBC_ALTA": (-105, -102),
    "INA": (-149, -121),
    "STEER_L": (-108, -161),
    "STEER_R": (-163, -161),
    "SMA": (163, -193),
}
LABELS = {  # unit -> (name and part, dx, dy px)
    "PI": (
        "RASPBERRY PI 5 (top of the stack)\nwith AI HAT+, LC29H(DA) GPS, HT-HC01P HaLow",
        150,
        -105,
    ),
    "ALTA": ("LIBRE ALTA AML-A311D-CC (bottom of the stack)\nwith Seeed WM6108 HaLow", 150, 95),
    "K_PI": ("RELAY K-PI\nHiLetgo 5 V 30 A", 20, 150),
    "K_ALTA": ("RELAY K-ALTA\nHiLetgo 5 V 30 A", -20, 150),
    "PCA_PI": ("PCA9685 PI (servo driver, 0x41)", 60, -75),
    "PCA_ALTA": ("PCA9685 ALTA (servo driver)", 60, 78),
    "MUX": ("POLOLU #2806\nservo multiplexer", -150, 150),
    "USBC_PI": ("USB-C CONVERTER (PI)\nmodel unknown", 0, -115),
    "USBC_ALTA": ("USB-C CONVERTER (ALTA)\nmodel unknown", 0, -115),
    "INA": ("INA3221 power monitor 0x40\n(Adafruit #6062?)", -70, -95),
    "STEER_L": ("STEERING CONVERTER L\nmodel unknown", 70, 125),
    "STEER_R": ("STEERING CONVERTER R\nmodel unknown", -70, 125),
    "SMA": ("3 ANTENNA JACKS\nPI / GNSS / ALTA", 120, 75),
}
# What each link says on the picture, and how settled it is: "ok" = the documents give it,
# "check" = given but must be measured or bench-tested first, "tbd" = nothing decides it yet.
SHORT = {
    "P1": ("12 V battery -> Pi converter", "check"),
    "P2": ("USB-C plug, 5 V -> Pi 5", "check"),
    "P3": ("12 V battery -> Alta converter", "check"),
    "P4": ("USB-C plug, 5 V -> Alta", "check"),
    "P5": ("12 V in; servo power out -> LEFT servo", "check"),
    "P6": ("12 V in; servo power out -> RIGHT servo", "check"),
    "P7": ("3.3 V + GND -> VCC, GND", "check"),
    "P8": ("3.3 V + GND -> VCC, GND", "check"),
    "P9": ("5 V from a controller -> VM/VS", "tbd"),
    "P10": ("5 V from a controller -> both coils", "tbd"),
    "P11": ("5 V from a controller -> servo", "tbd"),
    "P12": ("2 sense wires from the shunt", "check"),
    "I1": ("Pi pins 15 (SDA), 16 (SCL) -> servo driver", "check"),
    "I2": ("SDA + SCL -> power monitor", "check"),
    "I3": ("SDA + SCL (bus, address?)", "tbd"),
    "S1": ("CH0 -> M1 (left)", "ok"),
    "S2": ("CH2 -> M2 (right)", "ok"),
    "S3": ("CH0 -> S1 (left, neutral only)", "ok"),
    "S4": ("CH2 -> S2 (right, neutral only)", "ok"),
    "S5": ("CH3 -> SEL (chooses Pi or Alta)", "check"),
    "S6": ("OUT1 -> LEFT servo signal", "check"),
    "S7": ("OUT2 -> RIGHT servo signal", "check"),
    "S8": ("Pi CH1 -> throttle servo signal", "check"),
    "R1": ("Pi pin 37 (GPIO26) -> relay IN", "check"),
    "R2": ("Alta GPIO (which pin?) -> relay IN", "tbd"),
    "R3": ("permit only, cannot engage (C1)", "tbd"),
    "D1": ("Ethernet cable, Pi <-> Alta", "ok"),
    "D2": ("Pi HaLow board on the Pi header", "ok"),
    "D3": ("Alta HaLow board on the Alta header", "check"),
    "D4": ("GPS board on the Pi header", "ok"),
    "D5": ("AI board: ribbon to the Pi", "ok"),
    "D6": ("camera ribbon + USB -> Pi", "ok"),
    "A1": ("Pi HaLow -> jack PI", "ok"),
    "A2": ("GPS -> jack GNSS", "ok"),
    "A3": ("Alta HaLow -> jack ALTA", "ok"),
}
HOWTO = [
    "HOW TO READ THIS",
    "1. Every coloured line is one cable or one set of wires. Its colour says what it carries (key at the top).",
    "2. The label on a line says what to connect, from where to where.",
    "3. The dot on each label: green = ready to wire, orange = check or measure first, red = not decided yet.",
    "4. Each code (P1, S5 ...) is a row in the table on the right, with the exact values and where they come from.",
    "5. Pink boxes: the 5 V comes from a controller's header (ruling R21), but which one is not decided. Do not power the relays, the multiplexer or the throttle servo until it is.",
    "",
    "SUGGESTED ORDER",
    "A. Screw every board on while the carrier lies flat.",
    "B. Stack: plug the HaLow, AI and GPS boards together (D2-D5), then the Ethernet cable (D1).",
    "C. With NO power connected: the data bus (I1-I3), then the servo signals (S1-S8).",
    "    I1 goes to Pi pins 15 (SDA) and 16 (SCL), never 3 and 5: GPIO3 is the HaLow card's WAKE line.",
    "    Pins 15 and 16 have no pull-ups on the Pi: measure SDA and SCL at idle (not done yet).",
    "D. Fold the carrier and fit the three antenna leads to the jacks PI, GNSS, ALTA (A1-A3).",
    "E. Power last, one branch at a time, each through its own fuse: P1 to P6, then P12.",
    "F. Relays (R1-R3) and every red item: only after the open decisions are settled.",
]
ROWS = [
    (
        "P1",
        "Battery 12 V -> fuse -> USB-C converter (Pi)",
        "12 V nominal; every branch fused, ratings not assigned",
        "to verify (ID:31)",
    ),
    (
        "P2",
        "USB-C converter (Pi) -> Pi 5 USB-C",
        "about 5.1 V / 5 A needed",
        "rating to verify (ID:20)",
    ),
    ("P3", "Battery 12 V -> fuse -> USB-C converter (Alta)", "12 V nominal", "to verify (ID:31)"),
    (
        "P4",
        "USB-C converter (Alta) -> Alta USB-C",
        "5 V; current not stated",
        "rating to verify (ID:32)",
    ),
    (
        "P5",
        "Battery -> STEER CONV L -> LEFT servo power",
        "own converter per servo; output voltage: read the label",
        "to verify (EM:40, ID:33)",
    ),
    (
        "P6",
        "Battery -> STEER CONV R -> RIGHT servo power",
        "never through a PCA9685 V+ or the mux VM",
        "to verify (EM:41)",
    ),
    (
        "P7",
        "Pi 3.3 V -> PCA9685 (Pi) VCC",
        "logic supply only; V+ terminal left empty",
        "bench check (ID:34)",
    ),
    (
        "P8",
        "Alta 3.3 V -> PCA9685 (Alta) VCC",
        "logic supply only; V+ terminal left empty",
        "bench check (ID:34)",
    ),
    (
        "P9",
        "Controller 5 V header -> Pololu mux VM (and VS)",
        "VM 2.5-16 V, S inputs use VS; which controller: open",
        "ruling R21",
    ),
    (
        "P10",
        "Controller 5 V header -> relay coil supply, both relays",
        "not raw 12 V, not 3.3 V GPIO; which controller: open",
        "ruling R21",
    ),
    (
        "P11",
        "Controller 5 V header -> MG995 throttle servo power",
        "a stalled servo can brown out the controller; which: open",
        "ruling R21",
    ),
    (
        "P12",
        "Battery shunt -> INA3221 sense inputs",
        "battery is channel 3; 50 A / 75 mV shunt (0.0015 ohm)",
        "spec/hardware.yaml",
    ),
    (
        "I1",
        "SDA 15 (GPIO22), SCL 16 (GPIO23) -> PCA9685 (Pi)",
        "bus 3, address 0x41; no pull-ups on the Pi: measure",
        "ruling R22",
    ),
    ("I2", "Pi I2C bus 3, carried on from the PCA9685 -> INA3221", "address 0x40", "ruling R22"),
    (
        "I3",
        "Alta I2C -> PCA9685 (Alta)",
        "own bus; bus number and address TBD",
        "hypothesis (EM:29)",
    ),
    ("S1", "PCA9685 (Pi) CH0 -> mux M1", "left steering, master input, 50 Hz", "model (EM:29)"),
    ("S2", "PCA9685 (Pi) CH2 -> mux M2", "right steering, master input", "model (EM:30)"),
    (
        "S3",
        "PCA9685 (Alta) CH0 -> mux S1",
        "left steering, slave input: NEUTRAL ONLY",
        "model (EM:48)",
    ),
    (
        "S4",
        "PCA9685 (Alta) CH2 -> mux S2",
        "right steering, slave input: NEUTRAL ONLY",
        "model (EM:48)",
    ),
    (
        "S5",
        "PCA9685 (Alta) CH3 -> mux SEL",
        "1000 us = Pi drives, 2000 us = Alta; only the Alta writes SEL",
        "bench gate (EM:44)",
    ),
    (
        "S6",
        "mux OUT1 -> LEFT servo signal",
        "signal only; FAILMODE jumper OFF, EN not driven",
        "bench pending (EM:35)",
    ),
    ("S7", "mux OUT2 -> RIGHT servo signal", "signal only", "bench pending (EM:36)"),
    (
        "S8",
        "PCA9685 (Pi) CH1 -> MG995 throttle signal",
        "on the Pi's board: a dead Pi holds the last throttle",
        "ruling R6",
    ),
    (
        "R1",
        "Pi pin 37 (GPIO26) -> K-PI input",
        "blade PTO output; trigger level to measure",
        "ruling R23",
    ),
    (
        "R2",
        "Alta GPIO -> K-ALTA input",
        "pin TBD; never tie the two computers' GPIOs together",
        "conditional (EM:124)",
    ),
    (
        "R3",
        "K-PI NO contact in SERIES with K-ALTA NO contact",
        "permit only: cannot engage the blade; no design yet",
        "conflict C1",
    ),
    (
        "D1",
        "Pi RJ45 <-> Alta RJ45, patch cable",
        "heartbeat and IMU; Pi 10.73.56.1/30, Alta .2",
        "ruling R20",
    ),
    (
        "D2",
        "Pi 40-pin header <-> Heltec HT-HC01P HaLow",
        "SPI0 GPIO8-11; also GPIO3 WAKE, 4, 5 RESET, 25",
        "spec/hardware.yaml",
    ),
    (
        "D3",
        "Alta 40-pin header <-> Seeed WM6108 HaLow HAT",
        "SPI; Alta pins not stated",
        "if board matches (MR:219)",
    ),
    ("D4", "Pi 40-pin header <-> LC29H GPS HAT", "UART /dev/ttyAMA0, 115200", "in config (CH:8)"),
    ("D5", "Pi PCIe ribbon <-> AI HAT+ (Hailo)", "PCIe", "stacked"),
    ("D6", "Cameras -> Pi", "Pi camera on CSI, stereo camera on USB", "external (MR:528)"),
    (
        "A1",
        "Pi HaLow U.FL -> SMA JA (PI) -> +X lid antenna",
        "U.FL lead 95 mm; lid pigtail 250 mm",
        "designed",
    ),
    (
        "A2",
        "LC29H U.FL -> SMA JB (GNSS) -> lid -> GNSS antenna",
        "kit lead about 170 mm; lid jumper 150 mm",
        "designed",
    ),
    (
        "A3",
        "Alta HaLow U.FL -> SMA JC (ALTA) -> -X lid antenna",
        "U.FL lead 250 mm; lid pigtail 300 mm",
        "designed",
    ),
]
PARTS = [
    ("Raspberry Pi 5", "Raspberry Pi 5 (RAM size not on record)", "drawing RP-008347"),
    ("Pi cooler", "Raspberry Pi Active Cooler", "Raspberry Pi product brief"),
    ("AI accelerator", "Raspberry Pi AI HAT+ (Hailo-8L)", "Raspberry Pi product brief"),
    ("GPS / RTK", "Waveshare LC29H(DA) GPS/RTK HAT", "config/hardware.yaml"),
    (
        "Pi HaLow radio",
        "Heltec HT-HC01P mini-PCIe card; carrier board model not on record",
        "owner 2026-11-02",
    ),
    ("Backup computer", "Libre Computer Alta, AML-A311D-CC", "libre.computer"),
    ("Alta HaLow radio", "Seeed Wio-WM6108 card on a Seeed WM1302 Pi HAT", "owner 2026-11-02"),
    (
        "PCA9685 x2",
        "PCA9685 16-channel PWM board; clone, layout as Adafruit #815",
        "owner 2026-10-30",
    ),
    (
        "Servo multiplexer",
        "Pololu #2806, 4-channel RC servo multiplexer (assembled)",
        "owner 2026-10-30",
    ),
    ("Power monitor", "INA3221; assumed Adafruit #6062, board not confirmed", "assumption"),
    (
        "Relay K-PI, K-ALTA",
        "HiLetgo 5 V 30 A 1-channel opto relay module (Amazon B0CHFJSNP6)",
        "owner 2026-10-30",
    ),
    (
        "USB-C converter x2",
        "battery-to-USB-C converter: make and model not on record",
        "owned, unidentified",
    ),
    (
        "Steering converter x2",
        "steering-servo power converter: make and model not on record",
        "owned, unidentified",
    ),
    ("Steering servo x2", "150 kg class servo: SKU not confirmed", "owner 2026-10-30"),
    ("Throttle servo", "MG995", "owner 2026-10-30"),
    ("HaLow antenna x2", "Rokland 10 dBi 915 MHz omni, N-male", "hardware/mounts/README"),
    ("GNSS antenna", "not on record (SMA-male lead)", ""),
    ("Pi RF lead", "Taoglas CAB.011, U.FL to SMA-F bulkhead, 95 mm", "RF cable list"),
    (
        "Other RF leads",
        "U.FL to SMA-F D-flat bulkhead, 1.13 mm coax: generic, lengths in A1-A3",
        "RF cable list",
    ),
    (
        "SMA jacks x3",
        "SMA-F D-flat bulkhead (the leads' own jacks), 1/4-36 thread",
        "RF cable list",
    ),
    ("Ethernet patch", "flat or slim Cat6, 0.15 m, 90-degree side-angle plugs", "carrier README"),
    (
        "Cameras",
        "Raspberry Pi Camera Module 2; USB stereo camera (ELP or SVPRO: docs disagree)",
        "config, README",
    ),
    ("Mower battery", "12 V starting battery: part not on record", "ID:31"),
    (
        "Battery shunt",
        "50 A / 75 mV shunt (0.0015 ohm): make not on record",
        "config/hardware.yaml",
    ),
    (
        "Standoffs, screws",
        "M2.5 kit standoffs; M2.5 x 6, M2 x 6, M3 x 10, M4 x 35",
        "carrier README",
    ),
]
NOTES = [
    "NOT BUILT: the engine-kill relays (ruling R14: one per controller; the Pi's on GPIO20, header pin 38, ruling R23) and a steering-power enable relay have no hardware yet. There is no starter relay (ruling R4).",
    "The 2026-10-30 documents reserve one relay for steering power; this carrier mounts both as K-PI and K-ALTA. That conflict is the owner's to settle.",
    "The IMU is the Sense HAT on the Alta; ToF and BME280 sensors are not in the box inventory. No physical E-stop is fitted: the failsafe is software only.",
    "Common ground between battery negative, every converter, both computers, both PCA9685 boards and the mux.",
]


def draw(kinds: str, out: Path, title: str) -> None:
    render = Image.open(SRC).convert("RGB")
    arr = np.asarray(render).astype(int)
    solid = np.abs(arr - arr[2, 2]).sum(axis=2) > 110  # the model, not the pale view backdrop
    cols, rws = np.nonzero(solid.any(axis=0))[0], np.nonzero(solid.any(axis=1))[0]
    pad = 12
    scale = MODEL_PX / (cols[-1] - cols[0])
    render = render.crop((cols[0] - pad, rws[0] - pad, cols[-1] + pad + 1, rws[-1] + pad + 1))
    render = render.resize(
        (round(render.width * scale), round(render.height * scale)), Image.LANCZOS
    )
    left, top, right, bottom = MARGIN
    f_big, f_mid, f_small, f_row = (
        ImageFont.truetype(FONT, 46),
        ImageFont.truetype(FONT, 27),
        ImageFont.truetype(FONT, 22),
        ImageFont.truetype(FONT_R, 22),
    )
    row_h, how_h = 38, 36 * len(HOWTO) + 50
    pw, ph = render.width + left + right, render.height + top + bottom
    table_h = 160 + row_h * (len(ROWS) + len(GROUP) + len(PARTS) + 3) + 75 * len(NOTES) + 120
    canvas = Image.new("RGB", (pw + TABLE_W, max(ph + how_h + 40, table_h)), (250, 250, 250))
    canvas.paste(render, (left, top))
    d = ImageDraw.Draw(canvas)
    px0, py1 = pad * scale, render.height - pad * scale
    sx, sy = (
        (render.width - 2 * pad * scale) / (X1 - X0),
        (render.height - 2 * pad * scale) / (Y1 - Y0),
    )

    def px(p):
        return px0 + (p[0] - X0) * sx + left, py1 - (p[1] - Y0) * sy + top

    def box(xy, text, fill=(255, 255, 255), edge=(40, 40, 40)):
        l, t, r, b = d.multiline_textbbox(xy, text, font=f_small, anchor="mm", align="center")
        d.rounded_rectangle((l - 10, t - 8, r + 10, b + 8), 9, fill=fill, outline=edge, width=3)
        d.multiline_text(xy, text, font=f_small, fill=(15, 15, 15), anchor="mm", align="center")

    def tag(xy, ids):
        lines = [f"{i}  {SHORT[i][0]}" for i in ids]
        wmax = max(d.textlength(t, font=f_small) for t in lines)
        hh = 31 * len(lines)
        l, t = xy[0] - (wmax + 34) / 2, xy[1] - hh / 2
        d.rounded_rectangle(
            (l - 12, t - 7, l + wmax + 44, t + hh + 5),
            10,
            fill=(255, 255, 255),
            outline=COL[ids[0][0]],
            width=4,
        )
        for k, (i, text) in enumerate(zip(ids, lines, strict=True)):
            yy = t + 31 * k
            d.ellipse((l - 2, yy + 4, l + 17, yy + 23), fill=STATE[SHORT[i][1]][1])
            d.text((l + 28, yy), text, font=f_small, fill=(15, 15, 15))

    tags = []

    def wire(ids, pts, at=0.5):
        kind = ids[0][0]
        if kind not in kinds:
            return
        d.line(pts, fill=COL[kind], width=7, joint="curve")
        for p in (pts[0], pts[-1]):
            d.ellipse((p[0] - 10, p[1] - 10, p[0] + 10, p[1] + 10), fill=COL[kind])
        k = min(int(at * (len(pts) - 1)), len(pts) - 2)
        tags.append((((pts[k][0] + pts[k + 1][0]) / 2, (pts[k][1] + pts[k + 1][1]) / 2), ids))

    c = {k: px(v) for k, v in ON.items()}
    q = MODEL_PX / 1900
    ext = {
        "BATT": (300, ph - 250),
        "SHUNT": (190, ph - 80),
        "SERVO_L": (300, 470 * q),
        "SERVO_R": (300, 660 * q),
        "THROTTLE": (pw - 300, 880 * q),
        "PTO": (pw // 2 + 60, ph - 80),
        "ANT": (pw - 300, 380 * q),
        "CAM": (pw // 2 - 560, 250),
        "TBD5": (pw // 2 - 700, ph - 80),
        "TBDT": (pw - 300, 1060 * q),
        "TBDM": (pw - 300, ph - 310),  # low enough that the P9 label clears the Alta board's
    }
    names = {
        "BATT": "MOWER BATTERY 12 V\n(a fuse on every branch)",
        "SHUNT": "BATTERY SHUNT\n50 A / 75 mV",
        "SERVO_L": "LEFT STEERING SERVO\n150 kg class, part unconfirmed",
        "SERVO_R": "RIGHT STEERING SERVO\n150 kg class, part unconfirmed",
        "THROTTLE": "THROTTLE SERVO\nMG995",
        "PTO": "MOWER WIRING HARNESS\nblade (PTO) clutch permission",
        "ANT": "ON THE LID: 2 HaLow antennas\n(Rokland 10 dBi) + GPS antenna",
        "CAM": "CAMERAS\n(on the camera tower)",
        "TBD5": "5 V FOR THE RELAYS: from a\ncontroller, which one not chosen",
        "TBDT": "5 V FOR THE THROTTLE SERVO:\nfrom a controller, which one not chosen",
        "TBDM": "5 V FOR THE MULTIPLEXER:\nfrom a controller, which one not chosen",
    }
    B, sl, sr = ext["BATT"], c["STEER_L"], c["STEER_R"]
    low = sr[1] + 215
    # ---- power
    wire(["P3"], [B, (c["USBC_ALTA"][0], B[1]), c["USBC_ALTA"]], 0.6)
    wire(["P1"], [B, (B[0] + 330, ph - 330), (c["USBC_PI"][0], ph - 330), c["USBC_PI"]], 0.45)
    wire(
        ["P2"],
        [c["USBC_PI"], (c["USBC_PI"][0], c["PI"][1] - 30), (c["PI"][0] + 70, c["PI"][1] - 30)],
        0.25,
    )
    wire(["P4"], [c["USBC_ALTA"], (c["USBC_ALTA"][0] + 40, c["ALTA"][1]), c["ALTA"]], 0.3)
    wire(
        ["P6"], [B, (70, B[1]), (70, low), (sr[0], low), sr, (sr[0], 660 * q), ext["SERVO_R"]], 0.7
    )
    wire(["P5"], [(sr[0], low), (sl[0], low), sl, (sl[0], 470 * q), ext["SERVO_L"]], 0.6)
    wire(["P12"], [ext["SHUNT"], (c["INA"][0], ext["SHUNT"][1]), c["INA"]], 0.2)
    wire(
        ["P10"],
        [
            ext["TBD5"],
            (c["K_ALTA"][0] - 60, ext["TBD5"][1] - 110),
            (c["K_ALTA"][0] - 60, c["K_ALTA"][1] - 80),
            (c["K_PI"][0] - 60, c["K_PI"][1] - 80),
        ],
        0.2,
    )
    wire(["P11"], [ext["TBDT"], ext["THROTTLE"]])
    wire(["P9"], [ext["TBDM"], (c["MUX"][0], ext["TBDM"][1]), (c["MUX"][0], c["MUX"][1] + 40)], 0.2)
    # ---- I2C with each board's logic supply in the same lead
    wire(
        ["I1", "P7"],
        [
            c["PI"],
            (c["PI"][0], c["PI"][1] - 150),
            (c["PI"][0] + 300, c["PI"][1] - 150),  # on the run: keeps the label clear of the Pi's
            (c["PCA_PI"][0] + 80, c["PI"][1] - 150),
            (c["PCA_PI"][0] + 80, c["PCA_PI"][1]),
        ],
        0.5,
    )
    wire(
        ["I2"],
        [
            (c["PI"][0] - 40, c["PI"][1]),
            (c["PI"][0] - 40, c["PI"][1] - 150),
            (c["INA"][0], c["PI"][1] - 150),
            c["INA"],
        ],
        0.45,
    )
    wire(
        ["I3", "P8"],
        [
            c["ALTA"],
            (c["ALTA"][0] + 200, c["ALTA"][1] + 250),
            (c["PCA_ALTA"][0] + 30, c["ALTA"][1] + 250),
            (c["PCA_ALTA"][0] + 30, c["PCA_ALTA"][1]),
        ],
        0.7,
    )
    # ---- servo signals
    wire(["S1", "S2"], [c["PCA_PI"], (c["MUX"][0], c["PCA_PI"][1]), c["MUX"]], 0.3)
    wire(
        ["S3", "S4", "S5"],
        [c["PCA_ALTA"], (c["MUX"][0] + 55, c["PCA_ALTA"][1]), (c["MUX"][0] + 55, c["MUX"][1])],
        0.25,
    )
    wire(
        ["S6", "S7"],
        [
            c["MUX"],
            (c["MUX"][0] - 120, c["MUX"][1] + 400),
            (760, c["MUX"][1] + 400),
            (760, 565 * q),
            ext["SERVO_L"],
            ext["SERVO_R"],
        ],
        0.3,
    )
    x_thr = ext["THROTTLE"][0] + 270  # right of the P11 label and the supply box below the servo
    wire(
        ["S8"],
        [
            (c["PCA_PI"][0] + 150, c["PCA_PI"][1]),
            (x_thr, c["PCA_PI"][1]),
            (x_thr, ext["THROTTLE"][1]),
            ext["THROTTLE"],
        ],
        0.2,
    )
    # ---- relays
    wire(
        ["R1"],
        [
            (c["PI"][0] + 55, c["PI"][1]),
            (c["K_PI"][0] + 35, c["PI"][1]),
            (c["K_PI"][0] + 35, c["K_PI"][1]),
        ],
        0.72,
    )
    wire(
        ["R2"],
        [(c["ALTA"][0] + 25, c["ALTA"][1]), (c["K_ALTA"][0], c["ALTA"][1] + 55), c["K_ALTA"]],
        0.62,
    )
    wire(
        ["R3"], [c["K_ALTA"], (c["K_ALTA"][0], ph - 200), (c["K_PI"][0], ph - 200), c["K_PI"]], 0.45
    )
    if "R" in kinds:
        d.line(
            [((c["K_ALTA"][0] + c["K_PI"][0]) / 2, ph - 200), ext["PTO"]], fill=COL["R"], width=7
        )
    # ---- data and antennas
    e0, e1 = (c["PI"][0] + 280, c["PI"][1] + 12), (c["ALTA"][0] + 280, c["ALTA"][1] + 12)
    wire(["D1"], [e0, (e0[0] + 60, e0[1]), (e1[0] + 60, e1[1]), e1], 0.4)
    wire(
        ["D6"],
        [ext["CAM"], (c["PI"][0] + 175, ext["CAM"][1]), (c["PI"][0] + 175, c["PI"][1] - 65)],
        0.6,
    )
    wire(
        ["A1", "A2", "A3"],
        [
            (c["STACK"][0] + 205, c["STACK"][1] - 12),
            (c["SMA"][0] - 165, c["STACK"][1] - 12),
            (c["SMA"][0] - 165, c["SMA"][1]),
            c["SMA"],
            (ext["ANT"][0], c["SMA"][1]),
            ext["ANT"],
        ],
        0.12,
    )
    if "D" in kinds:
        tags.append(((c["STACK"][0] - 330, c["STACK"][1] + 10), ["D2", "D3", "D4", "D5"]))
    for k, (text, dx, dy) in LABELS.items():
        box((c[k][0] + dx, c[k][1] + dy), text, fill=(255, 255, 215))
    for k, text in names.items():
        box(ext[k], text, fill=(255, 220, 220) if "not chosen" in text else (220, 232, 250))
    for xy, ids in tags:
        tag(xy, ids)
    # ---- heading, key, how-to
    d.text(
        (40, 26),
        f"LawnBerry computer box: {title} (carrier shown flat, before folding)",
        font=f_big,
        fill=(15, 15, 15),
    )
    d.text(
        (40, 92),
        "From the architecture documents. It is a design, not a tested installation: settle every orange and red item before applying power.",
        font=f_small,
        fill=(120, 20, 20),
    )
    d.text(
        (40, 124),
        'The four converters are plain black bricks: make and model unknown. "Ruling R.." and "C1": plan/2026-11-22-alignment/00-decisions.md.',
        font=f_small,
        fill=(60, 60, 60),
    )
    x = 40
    for kind in "PISRDA":
        d.line([(x, 190), (x + 70, 190)], fill=COL[kind], width=11)
        d.text((x + 82, 173), GROUP[kind].lower(), font=f_mid, fill=(15, 15, 15))
        x += 125 + int(d.textlength(GROUP[kind].lower(), font=f_mid))
    for key in ("ok", "check", "tbd"):
        d.ellipse((x, 176, x + 28, 204), fill=STATE[key][1])
        d.text((x + 38, 173), STATE[key][0].lower(), font=f_mid, fill=(15, 15, 15))
        x += 85 + int(d.textlength(STATE[key][0].lower(), font=f_mid))
    hy = ph + 20
    d.rounded_rectangle(
        (40, hy - 18, pw - 40, hy + 36 * len(HOWTO) + 10),
        14,
        fill=(255, 255, 255),
        outline=(60, 60, 60),
        width=3,
    )
    for line in HOWTO:
        d.text((68, hy), line, font=f_mid if line.isupper() else f_row, fill=(15, 15, 15))
        hy += 36
    # ---- table
    x0, y = pw + 20, 26
    d.text((x0, y), "EVERY CONNECTION", font=f_big, fill=(15, 15, 15))
    y += 72
    colx = (x0, x0 + 75, x0 + 690, x0 + 1380)
    for cx, head in zip(
        colx, ("#", "CONNECT", "WHAT IT CARRIES / SETTINGS", "STATUS, SOURCE"), strict=True
    ):
        d.text((cx, y), head, font=f_small, fill=(100, 100, 100))
    y += 34
    last = ""
    for rid, link, detail, status in ROWS:
        if rid[0] not in kinds:
            continue
        if rid[0] != last:
            last = rid[0]
            d.rectangle((x0, y, x0 + TABLE_W - 40, y + row_h - 3), fill=COL[last])
            d.text((x0 + 10, y + 3), GROUP[last], font=f_mid, fill=(255, 255, 255))
            y += row_h
        word, colour = STATE[SHORT[rid][1]]
        d.text((colx[0], y + 5), rid, font=f_small, fill=COL[rid[0]])
        d.text((colx[3], y + 5), word, font=f_small, fill=colour)
        for cx, text, wmax in (
            (colx[1], link, 600),
            (colx[2], detail, 680),
            (colx[3] + 185, status, 320),
        ):
            while d.textlength(text, font=f_row) > wmax:
                text = text[:-2]
            d.text((cx, y + 5), text, font=f_row, fill=(15, 15, 15))
        d.line(
            [(x0, y + row_h - 2), (x0 + TABLE_W - 40, y + row_h - 2)], fill=(215, 215, 215), width=1
        )
        y += row_h
    y += 20
    for note in NOTES:
        line = ""
        for word in note.split():
            if d.textlength(line + " " + word, font=f_row) > TABLE_W - 60:
                d.text((x0, y), line, font=f_row, fill=(120, 20, 20))
                y, line = y + 29, word
            else:
                line = (line + " " + word).strip()
        d.text((x0, y), line, font=f_row, fill=(120, 20, 20))
        y += 42
    y += 15
    d.rectangle((x0, y, x0 + TABLE_W - 40, y + row_h - 3), fill=(40, 40, 40))
    d.text((x0 + 10, y + 3), "COMPONENTS AND PART NUMBERS", font=f_mid, fill=(255, 255, 255))
    y += row_h
    for name, part, source in PARTS:
        d.text((x0, y + 5), name, font=f_small, fill=(15, 15, 15))
        for cx, text, wmax in ((x0 + 330, part, 1040), (x0 + 1400, source, 440)):
            while d.textlength(text, font=f_row) > wmax:
                text = text[:-2]
            unknown = "not on record" in text or "not confirmed" in text
            d.text((cx, y + 5), text, font=f_row, fill=(150, 20, 20) if unknown else (15, 15, 15))
        d.line(
            [(x0, y + row_h - 2), (x0 + TABLE_W - 40, y + row_h - 2)], fill=(215, 215, 215), width=1
        )
        y += row_h
    canvas.save(out)
    print(f"wrote {out.name} {canvas.size}")


SHEETS = {
    "P": ("power", "power wiring"),
    "I": ("i2c", "I2C data bus wiring"),
    "S": ("servo", "servo signal wiring"),
    "R": ("relays", "relay wiring"),
    "D": ("data", "data links"),
    "A": ("antenna", "antenna leads"),
}


def main() -> int:
    draw("PISRDA", OUT, "what plugs into what")
    for kind, (name, title) in SHEETS.items():
        # the logic supply rides in the I2C lead, so the I2C sheet keeps the power rows P7 / P8
        draw(kind + ("P" if kind == "I" else ""), HERE / f"prev_carrier_wiring_{name}.png", title)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
