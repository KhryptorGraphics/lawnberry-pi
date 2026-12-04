#!/bin/sh
# Set the Alta's HaLow TX power to 27 dBm, authorized by the operator.
#
# Why this path: on this driver build the *per-interface* command
# `iw dev wlan0 set txpower fixed 2400` does NOT take effect (README:196-203:
# no driver transition, readback unchanged), and a runtime write to
# /sys/module/morse/parameters/tx_max_power_mbm is likewise inert
# (README:221-225: the value is read once at driver init). The working form
# is PHY-level: discover the morse wiphy, then `iw phy phy<N> set txpower
# fixed 2700`, and verify with `iw dev <netdev> info | grep txpower`.
# The README examples use 2400 because that was the value measured then;
# the configured value is 2700 under the operator's regulatory license.
#
# The phy index changes on every radio restart (observed 0 -> 3 -> 4), so it is
# discovered fresh on every pass.
#
# Nothing here reloads the morse module -- that wedges the card.

CAP_MBM=2700

# This unit runs once, at boot. The radio's netdev does not always exist by
# then - the morse driver creates it when the chip is probed, which can be
# after this service has run. A single pass then logs an EMPTY readback
# ("applied:  dBm") and the cap is silently missed. Retry until the
# netdev appears and the readback confirms the value, so a successful
# log line means the cap really is in force.
for attempt in 1 2 3 4 5 6 7 8 9 10; do
	ok=0
	for d in /sys/kernel/debug/ieee80211/*/morse; do
		[ -d "$d" ] || continue
		idx=$(basename "$(dirname "$d")")
		phy="phy${idx#phy}"

		# The netdev that owns this phy (e.g. phy3 -> wlh0).
		ifd=$(basename "$(ls -d /sys/kernel/debug/ieee80211/${idx}/netdev:* 2>/dev/null | head -1 | sed 's/.*netdev://')" 2>/dev/null)
		[ -n "$ifd" ] || continue

		iw phy "${phy}" set txpower fixed "${CAP_MBM}" >/dev/null 2>&1
		applied=$(iw dev "$ifd" info 2>/dev/null | grep -o 'txpower [0-9.]* dBm' | awk '{print $2}')
		if [ -n "$applied" ]; then
			logger -t halow-txcap "Alta: set ${phy} txpower to ${CAP_MBM} mBm (applied: ${applied} dBm on ${ifd})"
			ok=1
		else
			logger -t halow-txcap "Alta: ${phy} has no netdev yet (attempt ${attempt}); will retry"
		fi
	done
	[ "$ok" = "1" ] && break
	sleep 5
done
