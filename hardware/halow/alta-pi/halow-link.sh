#!/bin/sh
# Keep the Alta's HaLow link usable.
#
# This loop owns TWO things:
#   1. the peer address on the AP's HaLow subnet (lost on every radio restart),
#   2. a recovery probe for a supplicant that is alive but stuck.
#
# Why the peer address: the AP's HaLow bridge is 10.41.254.1/16, but this
# client's address is a *relayed* 192.168.1.184 on the same /24 as the AP's
# 2.4 GHz backhaul (192.168.1.235). With the client only on 192.168.1.x,
# AP->client traffic must cross the relay/proxy-ARP path, and whenever that
# host route is lost it silently leaves via the house WiFi instead of the
# radio. The link then looks dead (100% ICMP loss) while the client is
# associated and happy. Giving the client 10.41.254.2/16 puts both ends on
# the AP's own HaLow subnet, so both directions are plain L2 over the radio.
#
# The address is lost whenever the radio restarts or re-associates (wlan0 is
# recreated by the driver), and wlan0 can be absent at boot entirely, so a
# one-shot would silently never run.
#
# Why the probe: wpa_supplicant retries on its own, but a persistently
# failing auth puts it into SSID-TEMP-DISABLED with a growing BSSID
# ignore-list, so it stays "alive" while never associating. Restarting it
# clears that state. This is the same escalation the repo's
# scripts/halow_link_watch.sh uses.
#
# TX power is NOT touched here: halow-txcap.service and the
# /etc/hotplug.d/ieee80211 rule own the FCC EIRP clamp. Two writers on the
# same clamp fight each other.

PEER_ADDR=10.41.254.2/16
IFACE_PATH=${HALOW_IFACE_PATH:-/sys/class/net/wlan0}
CYCLE=10
UNASSOC_CYCLES=6
MAX_CYCLES=${HALOW_MAX_CYCLES:-0}

i=0
cycles=0

while [ "$MAX_CYCLES" -eq 0 ] || [ "$cycles" -lt "$MAX_CYCLES" ]; do
	# 1. peer address
	if [ -d "$IFACE_PATH" ]; then
		ip -4 addr show dev wlan0 | grep -q "${PEER_ADDR}" || \
			ip addr add "${PEER_ADDR}" dev wlan0 2>/dev/null
	fi

	# 2. association probe -- restart a supplicant that is alive but stuck.
	# A missing interface means the Morse device was removed after a bus fault;
	# only a cold power cycle restores it, so restarting userspace cannot help.
	if [ ! -d "$IFACE_PATH" ]; then
		i=0
	elif iw dev wlan0 link 2>/dev/null | grep -q "Connected to"; then
		i=0
	else
		i=$((i + 1))
		if [ "$i" -ge "$UNASSOC_CYCLES" ]; then
			logger -t halow-link "no association for ${UNASSOC_CYCLES} cycles; restarting wpa_supplicant@wlan0"
			systemctl restart wpa_supplicant@wlan0 >/dev/null 2>&1
			i=0
		fi
	fi

	sleep "$CYCLE"
	cycles=$((cycles + 1))
done
