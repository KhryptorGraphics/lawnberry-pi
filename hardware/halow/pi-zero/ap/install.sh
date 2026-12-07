#!/usr/bin/env bash
# Install the HaLow access point on the Raspberry Pi Zero 2 W (Raspberry Pi OS bookworm, 64-bit).
#
# What it does, in order: DKMS driver build (one job, lowest priority: the Zero has 416 MB of
# RAM and 4 cores, and a 4-job build starved it until SSH timed out), firmware, S1G hostapd /
# morse_cli, the SPI overlay, config.txt, modprobe options, udev rule, NetworkManager drop-ins
# and the netpanel units. It never restarts NetworkManager (wlan0 is the only way into the board:
# the drop-ins are read with `nmcli general reload conf`), never writes the access-point
# passphrase and does not reboot.
#
# Run as root from this directory after copying the netpanel package to /opt/netpanel:
#   sudo bash install.sh
# Then create /etc/netpanel/ap/halow0.json (see README.md; the passphrase comes from the stations'
# own config, never from git) and reboot once.
set -Eeuo pipefail

DEB_URL=https://github.com/wdonega/morse-halow-rpi/releases/download/v0.2.4/morse-halow-rpi_0.2.4.deb12_arm64.deb
DEB_SHA256=3a065b740d72d083f46f588a1525848d57654657f6c5da8499285a7817568f5d
DKMS_NAME=morse
DKMS_VER=2.2.3
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

(( EUID == 0 )) || { echo "run as root" >&2; exit 1; }
[[ $(uname -m) == aarch64 ]] || { echo "64-bit Raspberry Pi OS only" >&2; exit 1; }
kernel=$(uname -r)
[[ -f /lib/modules/$kernel/build/Makefile ]] || { echo "install linux-headers-rpi-v8 first" >&2; exit 1; }
[[ -d /opt/netpanel/netpanel ]] || { echo "copy panels/netpanel/netpanel to /opt/netpanel first" >&2; exit 1; }
command -v dkms >/dev/null || { echo "apt-get install dkms" >&2; exit 1; }
command -v dtc >/dev/null || { echo "apt-get install device-tree-compiler" >&2; exit 1; }
for tool in iw; do command -v "$tool" >/dev/null || { echo "apt-get install $tool" >&2; exit 1; }; done
[[ -x /usr/sbin/dhcp-helper ]] || { echo "apt-get install dhcp-helper (and disable its own unit)" >&2; exit 1; }

stamp=20261207
backup() { [[ -e $1 && ! -e $1.bak-$stamp ]] && cp -a "$1" "$1.bak-$stamp" || true; }

work=$(mktemp -d /var/tmp/halow-zero.XXXXXX)
trap 'rm -rf "$work"' EXIT

# --- the Morse Micro driver, firmware and S1G tools (the pinned bookworm .deb of wdonega/morse-halow-rpi,
#     Morse Micro tag mm8108-2.2.3); only its files are used, its maintainer scripts are not run
#     because they rewrite config.txt with the Heltec pin map. ---------------------------------
curl -fsSL "$DEB_URL" -o "$work/morse.deb"
echo "$DEB_SHA256  $work/morse.deb" | sha256sum -c -
dpkg-deb -x "$work/morse.deb" "$work/x"

install -d /usr/src /usr/lib/firmware/morse
rm -rf "/usr/src/$DKMS_NAME-$DKMS_VER"
cp -a "$work/x/usr/src/$DKMS_NAME-$DKMS_VER" /usr/src/
chown -R root:root "/usr/src/$DKMS_NAME-$DKMS_VER"
cp -a "$work/x/usr/lib/firmware/morse/." /usr/lib/firmware/morse/
chown -R root:root /usr/lib/firmware/morse
# bcf_fgh100mhaamd.bin is the Quectel FGH100M-H board file the Orange Pi access point and the Alta use.
echo "4e128ad574304d1aec778c5ba5611f8f  /usr/lib/firmware/morse/bcf_fgh100mhaamd.bin" | md5sum -c -
for tool in hostapd_s1g hostapd_cli_s1g wpa_supplicant_s1g wpa_cli_s1g morse_cli; do
    install -m 0755 "$work/x/usr/sbin/$tool" "/usr/local/sbin/$tool"
done
# The panel (panels/netpanel/netpanel/halow.py) runs morse_cli from /usr/local/bin.
ln -sf /usr/local/sbin/morse_cli /usr/local/bin/morse_cli

dkms status -m "$DKMS_NAME" -v "$DKMS_VER" | grep -q . || dkms add -m "$DKMS_NAME" -v "$DKMS_VER"
# One job (dkms defaults to one per core, and -j4 on 416 MB made the board unreachable), lowest CPU
# and I/O priority, in a transient unit with a memory ceiling, so a dropped SSH session cannot kill
# the build. 512 MB of swap is not enough for mac.c: have a second swap file before running this.
if ! dkms status -m "$DKMS_NAME" -v "$DKMS_VER" -k "$kernel" | grep -q installed; then
    systemd-run --unit=halow-build --collect --wait -p Nice=19 -p IOSchedulingClass=idle \
        -p MemoryHigh=250M "$(command -v dkms)" install -m "$DKMS_NAME" -v "$DKMS_VER" -k "$kernel" -j 1 --force
fi

# --- overlay -----------------------------------------------------------------------------------
dtc -@ -I dts -O dtb -o /boot/firmware/overlays/netpanel-halow.dtbo "$here/netpanel-halow.dts"

cfg=/boot/firmware/config.txt
backup "$cfg"
if ! grep -qxF '# >>> lawnberry halow ap' "$cfg"; then
    cat >> "$cfg" <<'EOF'

# >>> lawnberry halow ap
[all]
# The WM1302 carrier has its own L76K GPS wired to the UART (header pins 8/10) and releases it
# only when GPIO25 (header pin 22) is low. Drive it high from boot so the L76K stays in reset
# and the LC29H(BS) RTK receiver owns the UART.
gpio=25=op,dh
# Seeed WM1302 Pi HAT with a Wio-WM6108 (MM6108) card on SPI0 CE0: reset GPIO17, interrupt GPIO5.
dtoverlay=netpanel-halow
# <<< lawnberry halow ap
EOF
fi

# --- modprobe, udev, NetworkManager, units -----------------------------------------------------
install -m 0644 "$here/morse.conf" /etc/modprobe.d/morse.conf
install -m 0644 "$here/70-netpanel-halow.rules" /etc/udev/rules.d/70-netpanel-halow.rules
install -m 0644 "$here/90-netpanel-ap.conf" /etc/NetworkManager/conf.d/90-netpanel-ap.conf
install -m 0644 "$here/91-prefer-wifi-uplink.conf" /etc/NetworkManager/conf.d/91-prefer-wifi-uplink.conf
install -m 0644 "$here/morse-halow.service" /etc/systemd/system/morse-halow.service
install -m 0644 "$here/netpanel-ap@.service" /etc/systemd/system/netpanel-ap@.service
install -d /etc/systemd/system/netpanel-ap@halow0.service.d
install -m 0644 "$here/netpanel-ap@halow0.service.d/10-halow-device.conf" \
    /etc/systemd/system/netpanel-ap@halow0.service.d/10-halow-device.conf
install -m 0644 "$here/netpanel-relay.service" /etc/systemd/system/netpanel-relay.service
install -d -m 0700 /etc/netpanel/ap

depmod -a "$kernel"
systemctl daemon-reload
udevadm control --reload
nmcli general reload conf          # never `systemctl restart NetworkManager`
systemctl disable --now dhcp-helper 2>/dev/null || true   # netpanel runs its own copy
systemctl enable morse-halow.service

echo "installed. Write /etc/netpanel/ap/halow0.json (0600), then reboot."
