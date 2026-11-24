#!/usr/bin/env bash
# Build and install Heltec HT-HC01P V2 drivers on the Orange Pi 4 Pro.
# This does NOT enable an SPI overlay, load Morse, start hostapd, or alter Wi-Fi.
set -Eeuo pipefail

MORSE_REV=98e1936c04ef9a62212c1c64b970218ecf08d15d
FIRMWARE_REV=29fc28b2902ae71648757573caf148152fb31b50
MM6108_SHA256=db3a23cb9a756243e1081df32bc66195f0e46918140f644f356de8fc90675a75
BCF_SHA256=cfff9880cae774b60c18cea88ed9d763b6c9d1e06f4a81fa8d1c2936d0a1c161
CRC7_SHA256=6a368b9693559fd853ec72100ff368b4a5856cf928c5baf70b98ccc65f77d7af

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
bcf_path=$script_dir/bcf_HC01P-V2.bin
[[ -f $bcf_path ]] || {
    printf 'Place the verified Heltec V2 BCF beside this script; it is not a Morse firmware artifact.\n' >&2
    exit 1
}

if (( EUID != 0 )); then
    printf 'Run as root on the Orange Pi; no modules are loaded by this script.\n' >&2
    exit 1
fi

kernel=$(uname -r)
[[ $kernel == 6.6.98-vendor-sun60iw2 ]] || {
    printf 'Rebuild and verify artifacts for kernel %s before installation.\n' "$kernel" >&2
    exit 1
}
[[ -f /lib/modules/$kernel/build/Makefile ]] || {
    printf 'Missing kernel headers: /lib/modules/%s/build\n' "$kernel" >&2
    exit 1
}

work=$(mktemp -d /tmp/lawnberry-morse-install.XXXXXX)
cleanup() { rm -rf "$work"; }
trap cleanup EXIT

git clone --filter=blob:none https://github.com/MorseMicro/morse_driver.git "$work/morse_driver"
git -C "$work/morse_driver" checkout "$MORSE_REV"
git -C "$work/morse_driver" submodule update --init --recursive
mkdir "$work/crc7"
curl -fsSL "https://raw.githubusercontent.com/torvalds/linux/v6.6/lib/crc7.c" -o "$work/crc7/crc7.c"
printf '%s  %s\n' "$CRC7_SHA256" "$work/crc7/crc7.c" | sha256sum -c -
printf 'obj-m += crc7.o\n' > "$work/crc7/Makefile"

# The vendor kernel has CONFIG_CRC7=n. Use the unmodified upstream GPL module
# and expose its Module.symvers to Morse's modpost; do not change the boot kernel.
make -C "/lib/modules/$kernel/build" M="$work/crc7" CC=aarch64-linux-gnu-gcc-14 modules
make -C "$work/morse_driver" -j2 KERNEL_SRC="/lib/modules/$kernel/build" \
    CC=aarch64-linux-gnu-gcc-14 \
    KBUILD_EXTRA_SYMBOLS="$work/crc7/Module.symvers" \
    KCFLAGS='-Wno-error=cpp -Wno-error=missing-prototypes' \
    CONFIG_WLAN_VENDOR_MORSE=m CONFIG_MORSE_SPI=y \
    CONFIG_MORSE_VENDOR_COMMAND=y CONFIG_MORSE_USER_ACCESS=y

curl -fsSL "https://raw.githubusercontent.com/MorseMicro/morse-firmware/$FIRMWARE_REV/firmware/mm6108.bin" \
    -o "$work/mm6108.bin"
printf '%s  %s\n' "$MM6108_SHA256" "$work/mm6108.bin" | sha256sum -c -

printf '%s  %s\n' "$BCF_SHA256" "$bcf_path" | sha256sum -c -

for module in "$work/morse_driver/morse.ko" \
    "$work/morse_driver/dot11ah/dot11ah.ko" "$work/crc7/crc7.ko"; do
    file "$module" | grep -F 'ELF 64-bit LSB relocatable, ARM aarch64'
    modinfo -k "$kernel" "$module" | grep -Fx "vermagic:       $kernel SMP preempt mod_unload aarch64"
done
modinfo "$work/morse_driver/morse.ko" | grep -Fx 'depends:        dot11ah,crc7'
nm -g "$work/crc7/crc7.ko" | grep -E ' T crc7_be$| R crc7_be_syndrome_table$'

module_dir="/lib/modules/$kernel/updates/lawnberry-halow"
install -d "$module_dir" /lib/firmware/morse
install -m 0644 "$work/crc7/crc7.ko" "$module_dir/crc7.ko"
install -m 0644 "$work/morse_driver/morse.ko" "$module_dir/morse.ko"
install -m 0644 "$work/morse_driver/dot11ah/dot11ah.ko" "$module_dir/dot11ah.ko"
install -m 0644 "$work/mm6108.bin" /lib/firmware/morse/mm6108.bin
install -m 0644 "$bcf_path" /lib/firmware/morse/bcf_HC01P-V2.bin

# Non-secret module options must be readable by the unprivileged modprobe caller.
# tx_max_power_mbm uses 100 mBm per dBm: 2000 = 20 dBm.
cat > /etc/modprobe.d/halow-morse.conf <<'EOF'
# Heltec HT-HC01P V2; no SPI overlay is enabled until its Orange pin map is verified.
options morse country=US bcf=bcf_HC01P-V2.bin fw_bin_file=mm6108.bin tx_max_power_mbm=2000
EOF
chmod 0644 /etc/modprobe.d/halow-morse.conf

depmod -a "$kernel"
modprobe -c | grep -F 'options morse country=US bcf=bcf_HC01P-V2.bin fw_bin_file=mm6108.bin tx_max_power_mbm=2000'
modprobe --show-depends morse
printf 'Installed only. No overlay, module load, hostapd, or Wi-Fi change was made.\n'
