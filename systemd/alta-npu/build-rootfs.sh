#!/bin/sh
# Build the Debian bookworm root that lawnberry-npu.service runs in. Libre Alta only, as root:
#   sudo sh systemd/alta-npu/build-rootfs.sh
#
# Why a second root: Mesa's Teflon delegate (TensorFlow Lite on the etnaviv NPU driver) is packaged
# for Debian bookworm in backports (mesa-teflon-delegate 25.0.7); the Alta's Ubuntu 22.04 ships
# Mesa 23.2.1, which has no Teflon. The root holds Python 3.11, numpy, Pillow, the delegate and
# tflite-runtime 2.14.0; the host keeps its own userland untouched.
#
# Idempotent: an existing root is updated, models already present with the right SHA-256 are
# kept. Needs the internet (deb.debian.org, pypi.org, raw.githubusercontent.com).
set -eu

ROOT=${ROOT:-/opt/lawnberry-npu/rootfs}
MODELS=${MODELS:-/opt/lawnberry-npu/models}
MIRROR=http://deb.debian.org/debian
KEYRING_POOL=https://deb.debian.org/debian/pool/main/d/debian-archive-keyring/
TFLITE_RUNTIME=tflite-runtime==2.14.0
# SSDLite MobileDet, COCO, quantisation-aware trained, with the postprocess op (Coral test data).
CORAL=https://raw.githubusercontent.com/google-coral/test_data/master
MODEL=ssdlite_mobiledet_coco_qat_postprocess.tflite
MODEL_SHA256=32c486140391eb4dc43fca7113ad392be632dc5366687f2731f73d740678693f
LABELS=coco_labels.txt
LABELS_SHA256=dc183f003fc753c4c43fae6fdf7f387559449573f13fa32e517fb7453fd380f1

[ "$(id -u)" = 0 ] || { echo "build-rootfs.sh: run as root" >&2; exit 2; }
[ "$(uname -m)" = aarch64 ] || { echo "build-rootfs.sh: this is for the Alta (aarch64)" >&2; exit 2; }

work=$(mktemp -d)
mounted=""
cleanup() {
  for d in $mounted; do umount "$ROOT/$d" || true; done
  rm -rf "$work"
}
trap cleanup EXIT INT TERM

command -v debootstrap >/dev/null || apt-get install -y debootstrap

if [ ! -x "$ROOT/usr/bin/apt-get" ]; then
  # Ubuntu 22.04's debian-archive-keyring predates bookworm's signing keys: verify with Debian's
  # current keyring package, fetched over HTTPS from the Debian archive itself.
  deb=$(curl -fsS "$KEYRING_POOL" | grep -oE 'debian-archive-keyring_[0-9][^"]*_all\.deb' \
    | sort -uV | tail -1)
  [ -n "$deb" ] || { echo "build-rootfs.sh: no keyring package in $KEYRING_POOL" >&2; exit 1; }
  curl -fsS -o "$work/keyring.deb" "$KEYRING_POOL$deb"
  dpkg-deb -x "$work/keyring.deb" "$work/keyring"
  mkdir -p "$ROOT"
  debootstrap --arch=arm64 --variant=minbase \
    --keyring="$work/keyring/usr/share/keyrings/debian-archive-keyring.gpg" \
    --include=ca-certificates bookworm "$ROOT" "$MIRROR"
fi

for d in proc sys dev dev/pts; do
  if ! mountpoint -q "$ROOT/$d"; then
    mount --bind "/$d" "$ROOT/$d"
    mounted="$d $mounted"
  fi
done
if [ -f /run/systemd/resolve/resolv.conf ]; then
  cp /run/systemd/resolve/resolv.conf "$ROOT/etc/resolv.conf"
else
  cp -L /etc/resolv.conf "$ROOT/etc/resolv.conf"
fi
cat > "$ROOT/etc/apt/sources.list" <<EOF
deb $MIRROR bookworm main
deb $MIRROR bookworm-updates main
deb http://deb.debian.org/debian-security bookworm-security main
deb $MIRROR bookworm-backports main
EOF
chroot "$ROOT" apt-get update
chroot "$ROOT" env DEBIAN_FRONTEND=noninteractive \
  apt-get install -y -t bookworm-backports mesa-teflon-delegate
chroot "$ROOT" env DEBIAN_FRONTEND=noninteractive \
  apt-get install -y python3 python3-pip python3-numpy python3-pil
chroot "$ROOT" pip3 install --break-system-packages "$TFLITE_RUNTIME"

fetch() { # fetch NAME SHA256: into $MODELS, verified
  if [ -f "$MODELS/$1" ] && echo "$2  $MODELS/$1" | sha256sum -c --status; then
    return 0
  fi
  curl -fsSL -o "$work/$1" "$CORAL/$1"
  echo "$2  $work/$1" | sha256sum -c --status \
    || { echo "build-rootfs.sh: $1 does not have SHA-256 $2" >&2; exit 1; }
  install -m 0644 "$work/$1" "$MODELS/$1"
}
install -d -m 0755 "$MODELS"
fetch "$MODEL" "$MODEL_SHA256"
fetch "$LABELS" "$LABELS_SHA256"

chroot "$ROOT" dpkg-query -W -f '${Package} ${Version}\n' \
  mesa-teflon-delegate python3 python3-numpy python3-pil
chroot "$ROOT" python3 -c 'import tflite_runtime; print("tflite-runtime", tflite_runtime.__version__)'
ls -l "$ROOT/usr/lib/teflon/libteflon.so"
echo "build-rootfs.sh: done; next: install.sh"
