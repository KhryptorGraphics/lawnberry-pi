# Orange Pi 4 Pro Heltec HT-HC01P V2 staging

> **Superseded 2026-12-07.** The Orange Pi now carries a Seeed WM1302 HAT and is the HaLow access
> point of the network; the live configuration is in [`ap/`](ap/README.md). This file records the
> first staging, with the Heltec HC01P V2 card.

`install-morse.sh` builds and installs only the kernel driver/firmware slice. It
must run as root on the Orange Pi 4 Pro with kernel `6.6.98-vendor-sun60iw2`.
It does **not** enable an SPI overlay, load Morse, start hostapd, or change
NetworkManager, Wi-Fi, routes, or `armbianEnv.txt`.

The vendor kernel has `CONFIG_CRC7=n`. The script builds the unmodified Linux
6.6 `lib/crc7.c` as `crc7.ko` and supplies its `Module.symvers` to Morse's
modpost. The three modules install under
`/lib/modules/<kernel>/updates/lawnberry-halow/`.

`bcf_HC01P-V2.bin` is the 1,113-byte Heltec HT-HC01P V2 board-configuration
file, SHA-256
`cfff9880cae774b60c18cea88ed9d763b6c9d1e06f4a81fa8d1c2936d0a1c161`.
Source: copied from the community reference bundle at
<https://github.com/Diode663/OpenMANET_Heltec_HC01P_HAT/tree/main/bcf/v2>, whose
README states that it is Heltec's unmodified file from
<https://resource.heltec.cn/download/HT-HC01P_V2/BCF/driver_1_15_3/>. The local
copy has not been compared with Heltec's own copy or with the Pi Zero AP1's
copy of the same V2 card; that comparison remains outstanding. It is module
calibration, not the MM6108 firmware and not a Seeed BCF.

The installed `/etc/modprobe.d/halow-morse.conf` selects US operation, the
Heltec V2 BCF, full-MAC `mm6108.bin`, and a 20 dBm cap
(`tx_max_power_mbm=2000`). Its mode is `0644` because it has no credentials
and unprivileged `modprobe` must be able to read it.

`heltec-hc01p-spi3.dts` describes one Heltec HT-HC01P V2 on the Orange 40-pin
header. The mapping comes from the official Orange Pi 4 Pro manual v1.4,
printed pages 109-110 (PDF pages 116-117): SPI3 MOSI=PE2, MISO=PE3, CLK=PE1,
CS0=PE12, IRQ=PD23, RESET=PD0, WAKE=PL4, BUSY=PE4. Its merge was checked
against the running board's decompiled DTB; SPI3 is enabled, both legacy
spidev nodes are disabled, and reset/IRQ use the Allwinner bank/pin/flags form.
The optional power-gpios property is omitted for AP-only operation.

The compiled overlay and source are installed in `/boot/overlay-user/` and
`user_overlays=heltec-hc01p-spi3` selects them on the next boot. `/boot/boot.cmd`
loads that token directly and restores the original DTB on apply failure. No
live module load, hostapd start, or NetworkManager change was made. The house Wi-Fi
on `wlan0` and its default route are intentionally untouched.

**Radio activation and a second AP remain unverified.** Native SPI3 CS training
and PD23 interrupt behavior must be qualified on hardware. PE4 is both the
HAT's BUSY and SPI3 CS1, so a second card cannot use CS1 while this HAT is
fitted. A second radio requires a carrier with relocated independent
CS/RESET/IRQ/WAKE/BUSY or a separate supported bus, plus its own antennas.
The M-key slot is documented as PCIe/NVMe; a passive adapter is not proof of
SPI/SDIO support. `end0` has no LAN carrier, and final-mount base coordinates
and RF leads/antennas still require verification before corrections or AP
service are enabled.
