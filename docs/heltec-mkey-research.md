# Heltec HT-HC01P V2 in the Orange Pi 4 Pro M-key slot

Research from before 2026-12-07. Since then the Orange Pi carries a Seeed WM1302 HAT on SPI3
instead and is the Pi 5's HaLow access point ([`halow-topology.md`](halow-topology.md),
`hardware/halow/orange-pi/ap/`); the M-key route was not taken.

## Verdict

A Heltec HT-HC01P V2 cannot be enabled in the Orange Pi 4 Pro's M-key
PCIe/NVMe slot through software configuration alone. With maximum effort it is
a custom hardware and driver project, not a supported adapter configuration.

## Primary evidence

- Heltec's HC01P V2 product page describes the module as using a mini-PCIe
  interface and an MM6108IQ chip. Its SPI-host FAQ requires full-duplex SPI,
  level-triggered interrupts, and DMA-backed SPI transactions:
  <https://heltec.org/project/hc01p-v2/>.
- Heltec's HAT page provides the supported Raspberry Pi adapter route:
  <https://heltec.org/project/ht-hc01p-hat/>.
- Morse Micro's official `morse_driver` Makefile lists `sdio.o`, `spi.o`, and
  `usb.o` as its transport implementations; no PCIe transport is present:
  <https://github.com/MorseMicro/morse_driver/blob/main/Makefile>.
- The Orange Pi 4 Pro official manual v1.4 identifies the M.2 M-key socket as
  `PCIe3.0 NVMe SSD`, not as an SPI/SDIO header.
- The running Orange Pi exposes only a PCI bridge in `lspci`; no Heltec
  endpoint is currently enumerated.

## What maximum effort would require

1. An active bridge with a documented PCIe-to-SPI/SDIO datapath, correct voltage
   levels, power delivery, reset, IRQ, wake, and busy routing. A passive
   mini-PCIe-to-M-key mechanical adapter is not sufficient.
2. A Linux host driver for that bridge and integration with the Morse driver's
   expected SPI interface, or a new native transport implementation.
3. Card-specific BCF selection and validation of SPI timing, interrupt behavior,
   firmware upload, and hostapd operation.

No supported off-the-shelf M.2-to-mini-PCIe SPI bridge or native Morse PCIe
transport was identified in the checked primary sources. The adapter's exact
part number/schematic could change this conclusion only if it documents such an
active bridge and a supported driver.

## Alternatives that were named

A Heltec HT-H7608 V2 HaLow router/gateway with Ethernet, or an HT-HD01 USB-C network
dongle on the Orange Pi, avoid both the M-key and custom bridge work. Those products would need
separate compatibility and regulatory verification before purchase.
