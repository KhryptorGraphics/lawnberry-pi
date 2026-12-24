# The direct link between the Pi 5 and the Alta

**What it is.** A cable between the two boards' `eth0`, no switch: one `10.73.56.0/30`, the Pi
at `10.73.56.1` and the Alta at `10.73.56.2`. It carries the controller heartbeat (UDP 47800),
the IMU stream (47801), the detector stream (47802) and the cut-line grid (47803). The Alta also
fetches the camera's pictures over it (HTTP, `10.73.56.1:8081`), its panel asks the Pi for its HaLow
address over it, and `ssh` between the boards works on it ([`recovery.md`](recovery.md)).

**Check it in four commands.**

```bash
# on each board: the cable is seen
cat /sys/class/net/eth0/carrier        # 1
# on each board: the address is right
ip -br addr show eth0                  # 10.73.56.1/30 (Pi) or 10.73.56.2/30 (Alta)
# from the Pi
ping -c 20 -i 0.2 -I eth0 10.73.56.2   # 0% loss, sub-millisecond after the first packet
# from the Alta
ping -c 20 -i 0.2 -I eth0 10.73.56.1
```

`carrier` is `0` with the cable out or the other board off; that is the only signal that
distinguishes a dead cable from a wrong address.

**Install or repair the addresses.** The files are in `systemd/controller-link/`
(`60-lawnberry-controller-link.pi5.yaml`, `….alta.yaml`). On the Pi, from `/apps/lawnberry-pi`:

```bash
sudo install -m 0600 systemd/controller-link/60-lawnberry-controller-link.pi5.yaml \
  /etc/netplan/60-lawnberry-controller-link.yaml
sudo netplan generate
sudo networkctl reload
sudo networkctl reconfigure eth0
```

The Alta has no checkout: send it its file from a computer with the repository
(`scp systemd/controller-link/60-lawnberry-controller-link.alta.yaml ubuntu@192.168.1.63:/tmp/`),
then install `/tmp/60-lawnberry-controller-link.alta.yaml` there with the same four commands.

**Undo.** Delete `/etc/netplan/60-lawnberry-controller-link.yaml` and run the same three
commands. The boards keep their Wi-Fi addresses throughout.

**What it does not do.** It is not a route to the house LAN and there is no NAT. A board that
loses Wi-Fi is still on the house LAN over HaLow when its radio works
([`halow-topology.md`](../halow-topology.md)); otherwise it is reachable only over this link from
the other board.
