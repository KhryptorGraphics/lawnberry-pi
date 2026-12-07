// Devices: what is attached to this Pi. Listed from /sys and /dev only; nothing is probed.

import { empty, h, panel, setIfChanged, status, table } from "./dom.js";
import { viewShell } from "./view.js";

export function devicesView() {
  const shell = viewShell({ title: "Devices", lede: "What this Pi can see: PCIe, USB, serial ports, cameras and I2C buses. Listed, never probed.", every: 10000 });
  const accelerators = h("div");
  const pci = h("div");
  const usb = h("div");
  const serial = h("div");
  const video = h("div");
  const i2c = h("div");
  shell.el.append(
    panel("AI accelerator", "The Hailo-8 on PCIe", null, accelerators),
    panel("PCIe", null, null, pci),
    panel("USB", null, null, usb),
    panel("Serial ports", "By ID, so a port keeps its name when USB devices move", null, serial),
    panel("Video", "Cameras and the Pi's media pipeline nodes", null, video),
    panel("I2C buses", "Only the bus nodes are listed: the panel never scans a bus", null, i2c),
  );

  function update(d) {
    setIfChanged(accelerators, d.accelerators, () =>
      d.accelerators.length
        ? [h("ul", { class: "list" }, d.accelerators.map((a) => h("li", null, h("div", { class: "grow" }, h("div", { class: "title data", text: a.node })), status("ok", "Present"))))]
        : [empty("Not fitted", "No /dev/hailo* node: the Hailo driver is not loaded or the module is not fitted.")],
    );
    setIfChanged(pci, d.pci, () =>
      d.pci.length
        ? [
            table(
              [
                { label: "Address", data: true, cell: (x) => x.address },
                { label: "Device", cell: (x) => x.name || `${x.vendor}:${x.device}` },
                { label: "Class", cell: (x) => x.class },
                { label: "Driver", data: true, cell: (x) => x.driver || "none" },
              ],
              d.pci,
            ),
          ]
        : [empty("No PCIe devices", "The bus lists nothing.")],
    );
    setIfChanged(usb, d.usb, () =>
      d.usb.length
        ? [
            table(
              [
                { label: "Port", data: true, cell: (x) => x.bus_path },
                { label: "Device", cell: (x) => [x.manufacturer, x.product].filter(Boolean).join(" ") || `${x.vendor}:${x.product_id}` },
                { label: "ID", data: true, cell: (x) => `${x.vendor}:${x.product_id}` },
                { label: "Speed", cell: (x) => (x.speed_mbps ? `${x.speed_mbps} Mbit/s` : "–") },
                { label: "", cell: (x) => (x.hub ? h("span", { class: "tag", text: "hub" }) : null) },
              ],
              d.usb,
              { dim: (x) => x.hub },
            ),
          ]
        : [empty("No USB devices", "Nothing is attached.")],
    );
    setIfChanged(serial, d.serial, () =>
      d.serial.length
        ? [
            table(
              [
                { label: "ID", data: true, cell: (x) => x.id },
                { label: "Device", data: true, cell: (x) => x.device },
              ],
              d.serial,
            ),
          ]
        : [empty("No serial ports by ID", "No USB serial adapter is attached.")],
    );
    setIfChanged(video, d.video, () => {
      const real = d.video.filter((v) => !/^(pispbe|rpi-hevc|rp1-cfe)/.test(v.name));
      const pipeline = d.video.length - real.length;
      if (!d.video.length) return [empty("No video nodes", "No camera is attached.")];
      return [
        table(
          [
            { label: "Node", data: true, cell: (x) => x.node },
            { label: "Name", cell: (x) => x.name },
            { label: "", cell: (x) => (x.present ? null : status("warn", "No device node")) },
          ],
          real,
        ),
        pipeline ? h("p", { class: "muted small", text: `${pipeline} further nodes belong to the Pi's camera and codec pipeline (rp1-cfe, pispbe, rpi-hevc).` }) : null,
      ];
    });
    setIfChanged(i2c, d.i2c, () =>
      d.i2c.length
        ? [
            table(
              [
                { label: "Bus", data: true, cell: (x) => x.bus },
                { label: "Adapter", cell: (x) => x.name },
              ],
              d.i2c,
            ),
          ]
        : [empty("No I2C buses", "No /dev/i2c-* node exists on this Pi.")],
    );
  }

  return { ...shell, update };
}
