#!/bin/sh
# Build and install the Alta HaLow SPI patch.
#
# Run on the Libre Alta as root. Takes effect only after a cold power cycle
# (the radio must not be reloaded live - it wedges the card).
#
#   sh install.sh
#   # then power-cycle the board
set -e

SRC=$(cd "$(dirname "$0")" && pwd)
KVER=$(uname -r)
KBUILD=/lib/modules/$KVER/build

# Use the compiler that built this kernel, so the module ABI matches.
CC=${CC:-}
if [ -z "$CC" ]; then
  # The kernel build tree records the compiler it was made with.
  KVER_CC=$(sed -n 's/^CONFIG_GCC_VERSION "\([0-9]*\)".*/\1/p' \
    "$KBUILD/.config" 2>/dev/null || true)
  if [ -z "$KVER_CC" ]; then
    # e.g. #define LINUX_COMPILER "gcc (Debian 14.2.0-19) 14.2.0, GNU ld ..."
    KVER_CC=$(sed -n 's/.*) \([0-9][0-9.]*\),.*/\1/p' \
      "$KBUILD/include/generated/compile.h" 2>/dev/null | head -1 || true)
    KVER_CC=${KVER_CC%%.*}
  fi
  if [ -z "$KVER_CC" ]; then
    KVER_CC=$(cat /proc/sys/kernel/compiler 2>/dev/null | \
      sed -n 's/.*version \([0-9]*\).*/\1/p' || true)
  fi
  if [ -n "$KVER_CC" ] && [ -x "/usr/bin/gcc-$KVER_CC" ]; then
    # Same major version as the kernel build, not necessarily the same patch
    # release; the build prints a "compiler differs" warning in that case.
    # The module still loads (vermagic matches), but pin CC= to the exact
    # compiler if a warning-free build matters.
    CC="/usr/bin/gcc-$KVER_CC"
  else
    echo "ERROR: no /usr/bin/gcc-${KVER_CC:-?} for this kernel's gcc."
    echo "       Install it, or pass CC=/usr/bin/gcc-<version> explicitly."
    exit 1
  fi
fi
command -v "$CC" >/dev/null 2>&1 || { echo "ERROR: compiler $CC not found"; exit 1; }

[ -d "$KBUILD" ] || { echo "no kernel build tree for $KVER"; exit 1; }

for f in spi-meson-spicc-fast.c Makefile halow-hc01p.dts \
         halow-overlay.service morse-debug.conf morse-spi.c morse-hw.c; do
  [ -f "$SRC/$f" ] || { echo "ERROR: missing $SRC/$f"; exit 1; }
done

echo "== kernel: $KVER  cc: $CC"

echo "== spicc-fast driver"
make -C "$KBUILD" M="$SRC" CC="$CC" modules
install -m644 "$SRC/spi-meson-spicc-fast.ko" "/lib/modules/$KVER/updates/spi/spi-meson-spicc-fast.ko"

echo "== overlay"
dtc -@ -q -I dts -O dtb -o "$SRC/halow-hc01p.dtbo" "$SRC/halow-hc01p.dts"
install -m644 "$SRC/halow-hc01p.dtbo" /usr/local/lib/halow/halow-hc01p.dtbo

echo "== morse module"
MORSEDIR=${MORSE_SRC:-}
if [ -z "$MORSEDIR" ]; then
  echo "ERROR: set MORSE_SRC to the Morse Micro source tree, e.g."
  echo "  MORSE_SRC=/home/ubuntu/halow/morse-0.20260728-mm6108 sh install.sh"
  exit 1
fi
if [ ! -d "$MORSEDIR" ]; then
  echo "ERROR: MORSE_SRC=$MORSEDIR does not exist"
  exit 1
fi
if [ -n "$MORSEDIR" ]; then
  # Never destroy the tree's current state without a backup.
  if [ -f "$MORSEDIR/spi.c" ]; then
    cp -n "$MORSEDIR/spi.c" "$MORSEDIR/spi.c.bak-$(date +%Y%m%d-%H%M%S)"
  fi
  cp "$SRC/morse-spi.c" "$MORSEDIR/spi.c"
  # hw.c carries upstream mm6108-2.2.2's spurious-interrupt guard - the
  # INT1_STS read's return value is checked, so a failed read no longer
  # leaves a level-triggered SPI_INT re-firing forever. The wedge's leading
  # cause is that loop (see README.md, "THE RADIO WEDGE").
  #
  # This REPLACES the tree's hw.c with a minimally patched copy - it does
  # NOT upgrade the tree. The tree's spi.c is a deliberate fork (the
  # chip-BUSY backport, plus a deliberate deviation that does not fail an
  # acknowledged write on a busy timeout); replacing the tree with upstream
  # 2.2.2 would delete that fork.
  #
  # The same overwrite hazard applies to hw.c: if the tree is ever
  # upgraded to 2.2.2, this step would replace its hw.c with this
  # repo's 2.0.1-based copy - an untested mix. A tree upgrade therefore
  # means re-porting BOTH forks (spi.c and hw.c) onto 2.2.2 and
  # re-pinning EXPECT_SHA and EXPECT_HW.
  if [ -f "$MORSEDIR/hw.c" ]; then
    cp -n "$MORSEDIR/hw.c" "$MORSEDIR/hw.c.bak-$(date +%Y%m%d-%H%M%S)"
  fi
  cp "$SRC/morse-hw.c" "$MORSEDIR/hw.c"
  make -C "$MORSEDIR" -j"$(nproc)" \
    CC="$CC" KERNEL_SRC="$KBUILD" \
    CONFIG_WLAN_VENDOR_MORSE=m CONFIG_MORSE_SPI=y CONFIG_MORSE_USER_ACCESS=y \
    CONFIG_MORSE_VENDOR_COMMAND=y CONFIG_MORSE_COUNTRY=US \
    CONFIG_MORSE_POWERSAVE_MODE=0
  install -m644 "$MORSEDIR/morse.ko" \
    "/lib/modules/$KVER/updates/morse/morse.ko"
  # dot11ah is a separate module in the same tree; keep the pair in step.
  if [ -f "$MORSEDIR/dot11ah/dot11ah.ko" ]; then
    install -m644 "$MORSEDIR/dot11ah/dot11ah.ko" \
      "/lib/modules/$KVER/updates/morse/dot11ah.ko"
  fi
fi

echo "== boot artifacts"
install -m644 "$SRC/halow-overlay.service" /etc/systemd/system/halow-overlay.service
systemctl enable halow-overlay.service
install -m644 "$SRC/morse-debug.conf" /etc/modprobe.d/morse-debug.conf

depmod -a
echo "== installed. Cold power cycle required."
