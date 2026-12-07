#!/bin/bash
# Boot-time bring-up for the Heltec HC01P-V2 Wi-Fi HaLow card
# (Morse Micro MM6108 A2) in the Heltec HT-HC01P Pi HAT.
#
# On the Morse 6.12 vendor kernel (kernel_2712-morse.img) with the STOCK
# 2.0.1 driver over the RP1 hardware SPI (halow-dw overlay), the driver
# loads and boots firmware with no special handling. This script only
# loads the module and brings the interface up; wpa_supplicant@halow0
# and systemd-networkd handle association + DHCP.
#
# HISTORY: the elaborate bit-bang XTAL-init / spi-gpio-paced machinery in
# git history was for (a) the defective Seeed A1 card and (b) the stock
# 6.8 kernel's SPI pacing. Neither applies here - do not reintroduce.
#
# Log: /home/kp/halow/halow-bringup.log
set -u
LOG=/home/kp/halow/halow-bringup.log
log() { echo "$(date -Is) $*" >> "$LOG"; }

log "=== halow-bringup start (6.12 vendor kernel, stock driver) ==="
modprobe morse >> "$LOG" 2>&1
for i in $(seq 1 15); do
    [ -e /sys/class/net/halow0 ] && break
    sleep 1
done
if [ -e /sys/class/net/halow0 ]; then
    ip link set halow0 up 2>> "$LOG"
    log "halow0 up"
else
    log "halow0 did NOT appear - check dmesg | grep morse"
    dmesg | grep -E 'morse|spi0.0' | tail -15 >> "$LOG"
fi
ip -br link >> "$LOG" 2>&1
log "=== halow-bringup done ==="
