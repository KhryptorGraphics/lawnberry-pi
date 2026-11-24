# Orange Pi 4 Pro Heltec HT-HC01P V2 staging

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

**Radio activation remains blocked.** The Orange Pi 4 Pro 40-pin SPI3 and
IRQ/RESET/WAKE/BUSY mapping, carrier wiring, RF leads, and antennas must be
verified before an overlay or AP service is installed. The existing `Dev-2.4`
profile on `wlan0` and its default route are intentionally untouched.
