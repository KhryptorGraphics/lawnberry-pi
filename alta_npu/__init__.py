"""The Libre Alta's advisory detector: an SSD model on the Alta's NPU, streamed to the Pi 5.

The Alta (Amlogic A311D) carries a VeriSilicon VIPNano-QI NPU, which the kernel's etnaviv
driver reports as a Vivante GC8000, revision 7120, once its device-tree node is enabled
(``systemd/alta-npu/lawnberry-npu.dts``, applied by ``lawnberry-npu-overlay.service``). Mesa's
Teflon delegate runs TensorFlow Lite graphs on it. Teflon is packaged for Debian bookworm
(backports), newer than the Alta's Ubuntu 22.04 Mesa, so the service runs in a bookworm root at
``/opt/lawnberry-npu/rootfs`` (``systemd/alta-npu/build-rootfs.sh``).

Every 200 ms the service fetches a 320 x 320 JPEG of the Pi 5's camera over the direct Ethernet
link (``GET /api/v2/camera/npu-frame``), runs the model and sends the Pi one authenticated LBDT
datagram (``stream``) with every detection of 40 % or more. The Pi shows them; nothing in its
safety chain reads them (R18: AI is advisory).

Modules: ``config`` (the JSON file), ``detector`` (the interpreter and the selection rules),
``feed`` (the frame request), ``stream`` (the wire format and the sender), ``notify``
(systemd), ``service`` (the loop and its status file).
"""
