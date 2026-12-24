#!/bin/sh
# Install the Alta's NPU detector. Libre Alta only, as root, after build-rootfs.sh:
#   sudo sh systemd/alta-npu/install.sh
# The Alta has no checkout: copy alta_npu/ and systemd/alta-npu/ over, keeping their relative
# paths, and run this from the copy. It installs and enables nothing at boot (README.md, "Gate").
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
SRC=$(cd "$HERE/../.." && pwd)
ROOT=/opt/lawnberry-npu/rootfs

[ "$(id -u)" = 0 ] || { echo "install.sh: run as root" >&2; exit 2; }
[ -f "$SRC/alta_npu/__main__.py" ] || { echo "install.sh: no alta_npu/ in $SRC" >&2; exit 2; }
[ -x "$ROOT/usr/bin/python3" ] || { echo "install.sh: build the root first (build-rootfs.sh)" >&2; exit 2; }
getent group render >/dev/null || { echo "install.sh: there is no render group" >&2; exit 2; }
command -v dtc >/dev/null || apt-get install -y device-tree-compiler

getent group lawnberry >/dev/null || groupadd --system lawnberry
if ! id lawnberry-npu >/dev/null 2>&1; then
  useradd --system --gid lawnberry --groups render --no-create-home \
    --home-dir /nonexistent --shell /usr/sbin/nologin lawnberry-npu
fi

install -d -m 0755 /usr/local/lib/lawnberry
dtc -@ -q -I dts -O dtb -o /usr/local/lib/lawnberry/lawnberry-npu.dtbo "$HERE/lawnberry-npu.dts"

# The package, replaced in one rename.
install -d -m 0755 /opt/lawnberry
rm -rf /opt/lawnberry/alta_npu.new /opt/lawnberry/alta_npu.old
install -d -m 0755 /opt/lawnberry/alta_npu.new
install -m 0644 "$SRC"/alta_npu/*.py /opt/lawnberry/alta_npu.new/
# The YOLO26 head decoder the detector uses for the yard model (PYTHONPATH=/opt/lawnberry).
install -d -m 0755 /opt/lawnberry/yard_perception
install -m 0644 "$SRC"/yard_perception/*.py /opt/lawnberry/yard_perception/
if [ -d /opt/lawnberry/alta_npu ]; then mv /opt/lawnberry/alta_npu /opt/lawnberry/alta_npu.old; fi
mv /opt/lawnberry/alta_npu.new /opt/lawnberry/alta_npu
rm -rf /opt/lawnberry/alta_npu.old

install -d -m 0755 /etc/lawnberry
[ -f /etc/lawnberry/npu.json ] || install -m 0644 "$HERE/npu.json" /etc/lawnberry/npu.json
[ -f /etc/lawnberry/link.env ] \
  || echo "install.sh: /etc/lawnberry/link.env is missing: the detector will run without sending" >&2

install -m 0644 "$HERE/lawnberry-npu-overlay.service" "$HERE/lawnberry-npu.service" \
  /etc/systemd/system/
systemctl daemon-reload
echo "install.sh: installed; next: systemctl start lawnberry-npu-overlay lawnberry-npu"
