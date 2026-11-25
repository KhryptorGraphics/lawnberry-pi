#!/bin/sh
# Set the HaLow radio's TX power to 27 dBm, authorized by the operator.
# hardware/halow/alta-pi/halow-txcap.sh: `iw dev ... set txpower` and the tx_max_power_mbm
# module parameter are inert on this driver, while the PHY-level setting works and survives
# re-association. The morse phy index can change when the radio restarts, so it is found on
# every run; halow-txcap.service re-runs this whenever halow0 reappears. The applied value is
# only readable while halow0 is associated. Nothing here reloads the morse module.
CAP_MBM=2700
for attempt in $(seq 1 24); do
	for d in /sys/kernel/debug/ieee80211/*/morse; do
		[ -d "$d" ] || continue
		phy=$(basename "$(dirname "$d")")
		iw phy "$phy" set txpower fixed "$CAP_MBM" || continue
		applied=$(iw dev halow0 info 2>/dev/null | grep -o 'txpower [0-9.]* dBm')
		if [ -n "$applied" ]; then
			logger -t halow-txcap "set $phy to $CAP_MBM mBm; halow0 reads $applied"
			exit 0
		fi
	done
	sleep 5
done
logger -t halow-txcap "set to $CAP_MBM mBm; no readback yet (halow0 not associated)"
exit 0
