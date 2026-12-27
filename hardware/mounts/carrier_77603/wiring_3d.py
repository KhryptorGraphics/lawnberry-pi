#!/usr/bin/env python3
# ruff: noqa: E501
"""Build the 3D wiring model of the folded carrier: pictures, a legend and a viewable GLB.

Usage: python3 wiring_3d.py [--no-glb]

One list of conductors (WIRES below) drives everything:
- wires_generated.scad, included by wiring_model.scad (every conductor as a tube with a flag);
- prev_carrier_wiring_3d_*.png: the wired model from six sides, and one picture per group;
- prev_carrier_wiring_3d_legend.png: every conductor, from which pin to which pin, and why;
- carrier_wired.glb: the same model as a coloured 3D file for any GLB viewer.

It is a schematic from the architecture documents, not a tested harness. "TBD" marks a pin or a
supply that no document decides. Board pin positions other than the 40-pin header are approximate.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCAD = HERE / "wiring_model.scad"
UP, PX, MX, BK, GL = "[0, 0, 7]", "[-9, 0, 0]", "[9, 0, 0]", "[0, 9, 0]", "[0, 0, 16]"
GROUPS = {
    "P": "POWER",
    "I": "I2C DATA BUS",
    "S": "SERVO SIGNAL",
    "R": "RELAYS",
    "D": "DATA LINKS",
    "A": "ANTENNA (RF)",
}
COL = {
    "P": (200, 30, 30),
    "I": (20, 90, 200),
    "S": (225, 120, 0),
    "R": (20, 140, 60),
    "D": (130, 50, 170),
    "A": (90, 90, 90),
}
# id, from, to, scad path, what it is for, status (ok | check | tbd)
WIRES = [
    (
        "P1+",
        "battery + (fused), floor gland 1",
        "USB-C converter (Pi) IN +",
        f"route(gland(0), conv_p(usbc_pi, 0, 8), 27, {GL}, {PX})",
        "12 V feed for the Pi's converter",
        "check",
    ),
    (
        "P1-",
        "battery -, floor gland 1",
        "USB-C converter (Pi) IN -",
        f"route(gland(0), conv_p(usbc_pi, 0, 14), 29, {GL}, {PX})",
        "return for the Pi's converter",
        "check",
    ),
    (
        "P2",
        "USB-C converter (Pi) output cable",
        "Pi 5 USB-C socket",
        f"route(conv_p(usbc_pi, 46, 11), usbc_port_pi, 62, {PX}, '[0, -8, 0]')",
        "5 V, about 5 A, powers the Pi 5",
        "check",
    ),
    (
        "P3+",
        "battery + (fused), floor gland 1",
        "USB-C converter (Alta) IN +",
        f"route(gland(0), conv_m(usbc_alta, 0, 8), 31, {GL}, {MX})",
        "12 V feed for the Alta's converter",
        "check",
    ),
    (
        "P3-",
        "battery -, floor gland 1",
        "USB-C converter (Alta) IN -",
        f"route(gland(0), conv_m(usbc_alta, 0, 14), 33, {GL}, {MX})",
        "return for the Alta's converter",
        "check",
    ),
    (
        "P4",
        "USB-C converter (Alta) output cable",
        "Alta USB-C socket",
        f"route(conv_m(usbc_alta, 46, 11), usbc_port_alta, 40, {MX}, '[0, -8, 0]')",
        "5 V, powers the Alta",
        "check",
    ),
    (
        "P5+",
        "battery + (fused), floor gland 1",
        "steering converter L IN +",
        f"route(gland(0), conv_m(steer_l, 0, 8), 96, {GL}, {MX})",
        "12 V feed for the left servo's converter",
        "check",
    ),
    (
        "P5-",
        "battery -, floor gland 1",
        "steering converter L IN -",
        f"route(gland(0), conv_m(steer_l, 0, 14), 98, {GL}, {MX})",
        "return",
        "check",
    ),
    (
        "P5o",
        "steering converter L OUT + / -",
        "LEFT steering servo, via floor gland 1",
        f"route(conv_m(steer_l, 38, 11), gland(0), 35, {MX}, {GL})",
        "servo power only: never through a PCA9685 or the mux",
        "check",
    ),
    (
        "P6+",
        "battery + (fused), floor gland 1",
        "steering converter R IN +",
        f"route(gland(0), conv_m(steer_r, 0, 8), 100, {GL}, {MX})",
        "12 V feed for the right servo's converter",
        "check",
    ),
    (
        "P6-",
        "battery -, floor gland 1",
        "steering converter R IN -",
        f"route(gland(0), conv_m(steer_r, 0, 14), 102, {GL}, {MX})",
        "return",
        "check",
    ),
    (
        "P6o",
        "steering converter R OUT + / -",
        "RIGHT steering servo, via floor gland 1",
        f"route(conv_m(steer_r, 40, 11), gland(0), 37, {MX}, {GL})",
        "servo power only",
        "check",
    ),
    (
        "P7",
        "Pi header pin 1 (3.3 V)",
        "PCA9685 (Pi) VCC",
        f"route(hdr(1, z_pi), pca_ctl(pcaP, 4), 126, {UP}, {PX})",
        "logic supply for the Pi's servo driver; its V+ terminal stays empty",
        "check",
    ),
    (
        "P7g",
        "Pi header pin 6 (GND)",
        "PCA9685 (Pi) GND",
        f"route(hdr(6, z_pi), pca_ctl(pcaP, 0), 127.5, {UP}, {PX})",
        "ground reference",
        "check",
    ),
    (
        "P8",
        "Alta header pin 1 (3.3 V)",
        "PCA9685 (Alta) VCC",
        f"route(hdr(1, z_alta), pca_ctl(pcaA, 4), 136, {UP}, {PX})",
        "logic supply for the Alta's servo driver",
        "check",
    ),
    (
        "P8g",
        "Alta header pin 6 (GND)",
        "PCA9685 (Alta) GND",
        f"route(hdr(6, z_alta), pca_ctl(pcaA, 0), 137.5, {UP}, {PX})",
        "ground reference",
        "check",
    ),
    (
        "P9",
        "a controller's 5 V header: which one NOT DECIDED",
        "Pololu mux VM (and VS)",
        'link(muxp("VM") + [-30, 0, -14], muxp("VM"), [0, 0, 0], [-9, 0, 0])',
        "mux power (2.5-16 V): 5 V from a controller's header (ruling R21)",
        "tbd",
    ),
    (
        "P10a",
        "a controller's 5 V header: which one NOT DECIDED",
        "relay K-PI DC+ / DC-",
        'link(rly(kpi, "DC+") + [0, 26, 8], rly(kpi, "DC+"), [0, 0, 0], [0, 9, 0])',
        "relay coil supply: 5 V from a controller's header (ruling R21)",
        "tbd",
    ),
    (
        "P10b",
        "a controller's 5 V header: which one NOT DECIDED",
        "relay K-ALTA DC+ / DC-",
        'link(rly(kal, "DC+") + [0, 26, 8], rly(kal, "DC+"), [0, 0, 0], [0, 9, 0])',
        "relay coil supply: 5 V from a controller's header (ruling R21)",
        "tbd",
    ),
    (
        "P12+",
        "battery shunt, battery side, floor gland 1",
        "INA3221 IN3+",
        f'route(gland(0), inap("IN3+"), 39, {GL}, {MX})',
        "current sense wire",
        "check",
    ),
    (
        "P12-",
        "battery shunt, load side, floor gland 1",
        "INA3221 IN3-",
        f'route(gland(0), inap("IN3-"), 41, {GL}, {MX})',
        "current sense wire; channel 3 is what the code reads",
        "check",
    ),
    (
        "I1d",
        "Pi header pin 15 (GPIO22, SDA)",
        "PCA9685 (Pi) SDA",
        f"route(hdr(15, z_pi), pca_ctl(pcaP, 3), 129, {UP}, {PX})",
        "I2C data, bus 3, address 0x41; pull-ups not measured yet",
        "check",
    ),
    (
        "I1c",
        "Pi header pin 16 (GPIO23, SCL)",
        "PCA9685 (Pi) SCL",
        f"route(hdr(16, z_pi), pca_ctl(pcaP, 2), 130.5, {UP}, {PX})",
        "I2C clock, bus 3; pull-ups not measured yet",
        "check",
    ),
    (
        "I2d",
        "PCA9685 (Pi) chain header SDA",
        "INA3221 SDA",
        f'route(pca_ctl(pcaP, 3, true), inap("SDA"), 144, {PX}, {MX})',
        "same bus carried on to the power monitor, address 0x40",
        "check",
    ),
    (
        "I2c",
        "PCA9685 (Pi) chain header SCL",
        "INA3221 SCL",
        f'route(pca_ctl(pcaP, 2, true), inap("SCL"), 145.5, {PX}, {MX})',
        "I2C clock",
        "check",
    ),
    (
        "I2v",
        "PCA9685 (Pi) chain header VCC",
        "INA3221 VCC",
        f'route(pca_ctl(pcaP, 4, true), inap("VCC"), 147, {PX}, {MX})',
        "3.3 V for the power monitor",
        "check",
    ),
    (
        "I2g",
        "PCA9685 (Pi) chain header GND",
        "INA3221 GND",
        f'route(pca_ctl(pcaP, 0, true), inap("GND"), 148.5, {PX}, {MX})',
        "ground",
        "check",
    ),
    (
        "I3d",
        "Alta header pin 3 (SDA)",
        "PCA9685 (Alta) SDA",
        f"route(hdr(3, z_alta), pca_ctl(pcaA, 3), 139, {UP}, {PX})",
        "I2C data: the Alta's bus number and this board's address are not decided",
        "tbd",
    ),
    (
        "I3c",
        "Alta header pin 5 (SCL)",
        "PCA9685 (Alta) SCL",
        f"route(hdr(5, z_alta), pca_ctl(pcaA, 2), 140.5, {UP}, {PX})",
        "I2C clock",
        "tbd",
    ),
    (
        "S1",
        "PCA9685 (Pi) channel 0, PWM pin",
        "mux M1",
        f'link(pca_ch(pcaP, 0), muxp("M1"), {PX}, {PX})',
        "left steering command from the Pi",
        "ok",
    ),
    (
        "S2",
        "PCA9685 (Pi) channel 2, PWM pin",
        "mux M2",
        "link(pca_ch(pcaP, 2), muxp(\"M2\"), '[-11, 0, 0]', '[-11, 0, 0]')",
        "right steering command from the Pi",
        "ok",
    ),
    (
        "S3",
        "PCA9685 (Alta) channel 0, PWM pin",
        "mux S1",
        "link(pca_ch(pcaA, 0), muxp(\"S1\"), '[-13, 0, 0]', '[-13, 0, 0]')",
        "left steering from the Alta: neutral only",
        "ok",
    ),
    (
        "S4",
        "PCA9685 (Alta) channel 2, PWM pin",
        "mux S2",
        "link(pca_ch(pcaA, 2), muxp(\"S2\"), '[-15, 0, 0]', '[-15, 0, 0]')",
        "right steering from the Alta: neutral only",
        "ok",
    ),
    (
        "S5",
        "PCA9685 (Alta) channel 3, PWM pin",
        "mux SEL",
        "link(pca_ch(pcaA, 3), muxp(\"SEL\"), '[-17, 0, 0]', '[-17, 0, 0]')",
        "1000 us = Pi steers, 2000 us = Alta steers; only the Alta drives it",
        "check",
    ),
    (
        "Sg",
        "PCA9685 (Pi) channel 0, GND pin",
        "mux GND",
        "link(pca_ch(pcaP, 0, 2), muxp(\"GND\"), '[-19, 0, 0]', '[-19, 0, 0]')",
        "signal ground between the servo drivers and the mux",
        "check",
    ),
    (
        "S6",
        "mux OUT1",
        "LEFT steering servo signal wire, via floor gland 2",
        f'route(muxp("OUT1"), gland(1), 43, {PX}, {GL})',
        "signal only; FAILMODE jumper OFF, EN not connected",
        "check",
    ),
    (
        "S7",
        "mux OUT2",
        "RIGHT steering servo signal wire, via floor gland 2",
        f"route(muxp(\"OUT2\"), gland(1), 45, '[-11, 0, 0]', {GL})",
        "signal only",
        "check",
    ),
    (
        "S8",
        "PCA9685 (Pi) channel 1, PWM pin",
        "throttle servo signal wire, via floor gland 2",
        f"route(pca_ch(pcaP, 1), gland(1), 47, '[-21, 0, 0]', {GL})",
        "throttle command (ruling R6); servo power: a controller's 5 V (R21)",
        "check",
    ),
    (
        "R1",
        "Pi header pin 37 (GPIO26)",
        "relay K-PI IN",
        f'route(hdr(37, z_pi), rly(kpi, "IN"), 132, {UP}, {BK})',
        "PTO permission, energise to allow; trigger level to measure (C1)",
        "check",
    ),
    (
        "R2",
        "Alta header pin 37: pin NOT DECIDED",
        "relay K-ALTA IN",
        f'route(hdr(37, z_alta), rly(kal, "IN"), 142, {UP}, {BK})',
        "Alta's PTO permission; never tie it to the Pi's GPIO",
        "tbd",
    ),
    (
        "R3a",
        "mower harness (PTO clutch feed), floor gland 3",
        "relay K-PI COM",
        f'route(gland(2), rly(kpi, "COM"), 50, {GL}, {BK})',
        "clutch feed in: Toro-side pins unknown; permit only (C1)",
        "tbd",
    ),
    (
        "R3b",
        "relay K-PI NO",
        "relay K-ALTA COM",
        'link(rly(kpi, "NO"), rly(kal, "COM"), [0, 12, 0], [0, 12, 0])',
        "contacts in series: cannot engage the blade (conflict C1)",
        "tbd",
    ),
    (
        "R3c",
        "relay K-ALTA NO",
        "mower harness (to the PTO clutch), floor gland 3",
        f'route(rly(kal, "NO"), gland(2), 52, {BK}, {GL})',
        "clutch feed out; the engaging contact is not designed (ruling R5)",
        "tbd",
    ),
    (
        "D1",
        "Pi 5 RJ45",
        "Alta RJ45",
        "link(rj45_pi, rj45_alta, [16, -6, 0], [16, -6, 0])",
        "Ethernet patch: 200 ms heartbeat and the Alta's IMU stream",
        "ok",
    ),
    (
        "D6",
        "cameras, through the camera port",
        "Pi 5 USB / CSI",
        "link(cam_port, usb_pi, [0, -4, 0], [14, 0, 0])",
        "Pi camera on CSI, stereo camera on USB",
        "ok",
    ),
    (
        "A1",
        "Pi HaLow card U.FL",
        "antenna jack PI",
        "link(ufl_pi, jack(0), [0, 0, 6], [0, 0, -8])",
        "95 mm lead; never unplugged in service",
        "ok",
    ),
    (
        "A2",
        "LC29H GPS U.FL",
        "antenna jack GNSS",
        "link(ufl_gps, jack(1), [22, 0, 6], [0, 0, -8])",
        "about 170 mm kit lead, spare coiled beside the stack",
        "ok",
    ),
    (
        "A3",
        "Alta HaLow card U.FL",
        "antenna jack ALTA",
        "link(ufl_alta, jack(2), [0, 60, 30], [0, 0, -8])",
        "250 mm lead, up past the stack's +Y side",
        "ok",
    ),
]
# Where along its run a flag sits, for those the even spread below would hide behind a post.
FLAG_AT = {"I1d": 0.37}
NOT_DRAWN = [
    "Inside the stack (no loose wires): Heltec HaLow on the Pi header (SPI0 GPIO8-11; also GPIO3 WAKE, 4, 5 RESET, 25), LC29H GPS on the Pi header (UART), AI HAT+ by PCIe ribbon, Seeed HaLow HAT and the Sense HAT (IMU) on the Alta header.",
    "Outside the box: fuses, battery, shunt, servos, antennas, cameras. Not drawn: the MG995 throttle servo's 5 V power, from a controller's 5 V header (ruling R21); which one is not decided.",
    "Not built: the engine-kill relays (ruling R14: one per controller; the Pi's on GPIO20, header pin 38, R23) and a steering-power enable relay: no hardware allocated. There is no starter relay (R4).",
]
VIEWS = {  # name: camera rotation (rx, rz). The carrier's open side faces +Y.
    "open_side_right": (62, 205),
    "open_side_left": (62, 155),
    "back_right": (62, 25),
    "back_left": (62, 335),
    "top": (0, 0),
    "open_side": (82, 180),
}


def scad(out: Path, defs: dict[str, object], extra: tuple[str, ...] = ()) -> tuple[int, str]:
    cmd = ["openscad", "-o", str(out)]
    if out.suffix == ".png" and not os.environ.get("DISPLAY") and shutil.which("xvfb-run"):
        cmd = ["xvfb-run", "-a", *cmd]
    if out.suffix == ".stl":
        extra = ("--export-format", "binstl", *extra)
    for key, value in defs.items():
        text = (
            f'"{value}"'
            if isinstance(value, str) and not value.startswith("[")
            else ("true" if value is True else "false" if value is False else str(value))
        )
        cmd += ["-D", f"{key}={text}"]
    done = subprocess.run([*cmd, *extra, str(SCAD)], capture_output=True, text=True)
    return done.returncode, done.stderr


def scad_text() -> str:
    """What wires_generated.scad must hold for the list above (the tests compare the file)."""
    lines = ["// GENERATED by wiring_3d.py from its WIRES list: edit that, not this file."]
    for i, (wid, _, _, path, _, status) in enumerate(WIRES):
        path = path.replace("'", "")
        frac = FLAG_AT.get(wid, 0.12 + 0.76 * ((i * 5) % 11) / 10)  # spread along each bundle
        lines.append(
            f'W("{wid}", "{wid[0]}", {path}, {"true" if status == "tbd" else "false"}, {frac:.2f});'
        )
    return "\n".join(lines) + "\n"


def write_scad() -> None:
    (HERE / "wires_generated.scad").write_text(scad_text())


def legend() -> None:
    from PIL import Image, ImageDraw, ImageFont

    bold, reg = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    f_big, f_mid, f_b, f_r = (
        ImageFont.truetype(bold, 44),
        ImageFont.truetype(bold, 26),
        ImageFont.truetype(bold, 22),
        ImageFont.truetype(reg, 22),
    )
    state = {
        "ok": ("READY", (20, 130, 60)),
        "check": ("CHECK FIRST", (205, 120, 0)),
        "tbd": ("NOT DECIDED", (190, 30, 30)),
    }
    row, w = 38, 3300
    h = 250 + row * (len(WIRES) + len(GROUPS) + 1) + 46 * len(NOT_DRAWN) + 60
    img = Image.new("RGB", (w, h), (250, 250, 250))
    d = ImageDraw.Draw(img)
    d.text(
        (40, 26),
        "LawnBerry computer box: every wire in the 3D model",
        font=f_big,
        fill=(15, 15, 15),
    )
    d.text(
        (40, 90),
        "The flag on each wire in the 3D pictures carries the code in the first column. A red ball on a wire's end means that end is not decided.",
        font=f_r,
        fill=(60, 60, 60),
    )
    d.text(
        (40, 122),
        "Schematic from the documents and the owner's rulings (ruling R.., conflict C1: plan/2026-11-22-alignment/00-decisions.md), not a tested harness. Pins off the 40-pin header are approximate.",
        font=f_r,
        fill=(150, 20, 20),
    )
    cols = (40, 150, 1010, 1790, 3040)
    y = 175
    for cx, head in zip(cols, ("WIRE", "FROM", "TO", "WHAT IT IS FOR", "STATUS"), strict=True):
        d.text((cx, y), head, font=f_b, fill=(100, 100, 100))
    y += 36
    last = ""
    for wid, src, dst, _, why, status in WIRES:
        if wid[0] != last:
            last = wid[0]
            d.rectangle((40, y, w - 40, y + row - 3), fill=COL[last])
            d.text((50, y + 3), GROUPS[last], font=f_mid, fill=(255, 255, 255))
            y += row
        d.text((cols[0], y + 5), wid, font=f_b, fill=COL[wid[0]])
        for cx, text, wmax in ((cols[1], src, 840), (cols[2], dst, 760), (cols[3], why, 1230)):
            while d.textlength(text, font=f_r) > wmax:
                text = text[:-2]
            d.text((cx, y + 5), text, font=f_r, fill=(15, 15, 15))
        d.text((cols[4], y + 5), state[status][0], font=f_b, fill=state[status][1])
        d.line([(40, y + row - 2), (w - 40, y + row - 2)], fill=(215, 215, 215))
        y += row
    y += 24
    for note in NOT_DRAWN:
        d.text((40, y), note, font=f_r, fill=(150, 20, 20))
        y += 46
    out = HERE / "prev_carrier_wiring_3d_legend.png"
    img.save(out)
    print(f"wrote {out.name} {img.size}, {len(WIRES)} wires")


def renders() -> bool:
    jobs = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for name, (rx, rz) in VIEWS.items():
            jobs[f"prev_carrier_wiring_3d_{name}.png"] = pool.submit(
                scad,
                HERE / f"prev_carrier_wiring_3d_{name}.png",
                {"view_rot": f"[{rx}, 0, {rz}]"},
                (
                    f"--camera=0,0,0,{rx},0,{rz},0",
                    "--viewall",
                    "--autocenter",
                    "--imgsize=2400,1800",
                    "--colorscheme=Tomorrow",
                    *(("--projection=o",) if rx == 0 else ()),
                ),
            )
        for kind, title in GROUPS.items():
            name = f"prev_carrier_wiring_3d_{title.split()[0].lower()}.png"
            jobs[name] = pool.submit(
                scad,
                HERE / name,
                {"show": kind, "view_rot": "[62, 0, 205]"},
                (
                    "--camera=0,0,0,62,0,205,0",
                    "--viewall",
                    "--autocenter",
                    "--imgsize=2400,1800",
                    "--colorscheme=Tomorrow",
                ),
            )
    ok = True
    for name, job in jobs.items():
        rc, log = job.result()
        if rc or "WARNING" in log or "ERROR" in log:
            ok = False
            print(f"FAIL {name}:\n{log[-600:]}")
    print(f"rendered {len(jobs)} pictures")
    return ok


def glb() -> bool:
    import trimesh

    layers = {"carrier": (210, 214, 220), "hardware": (30, 110, 60), "pins": (215, 165, 50)}
    for kind in GROUPS:
        layers[f"wires_{kind}"] = COL[kind]
    scene, ok = trimesh.Scene(), True
    with tempfile.TemporaryDirectory() as tmp_name, ThreadPoolExecutor(max_workers=9) as pool:
        tmp = Path(tmp_name)
        jobs = {}
        for name in layers:
            defs = (
                {"layer": "wires", "show": name[-1]}
                if name.startswith("wires_")
                else {"layer": name}
            )
            jobs[name] = pool.submit(
                scad, tmp / f"{name}.stl", {**defs, "labels": False, "carrier_alpha": 1}
            )
        for name, job in jobs.items():
            rc, log = job.result()
            if rc:
                ok = False
                print(f"FAIL glb layer {name}:\n{log[-400:]}")
                continue
            mesh = trimesh.load(tmp / f"{name}.stl")
            mesh.visual.face_colors = [*layers[name], 255]
            scene.add_geometry(mesh, node_name=name, geom_name=name)
    out = HERE / "carrier_wired.glb"
    scene.export(out)
    print(f"wrote {out.name}: {len(scene.geometry)} layers")
    return ok


def main(argv: list[str]) -> int:
    write_scad()
    legend()
    ok = renders()
    if "--no-glb" not in argv:
        ok &= glb()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
