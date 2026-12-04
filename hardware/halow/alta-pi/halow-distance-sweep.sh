#!/bin/sh
# A4 distance sweep - capture one full measurement row per distance point.
#
# The measurement must be taken from BOTH ends, because neither end can see
# the whole picture:
#
#   * the AP (192.168.1.235) knows the station's RSSI, the association
#     state, and the radio's carrier counters;
#   * the client knows whether the traffic it sends actually crossed the
#     radio, and how long the round trip took.
#
# A single end is not enough: the failure mode this whole investigation
# exists to catch is AP->client traffic silently leaving via the house
# Wi-Fi, which looks fine from the AP and dead from the client.
#
# Usage (from the machine that can reach both boards):
#
#   sh halow-distance-sweep.sh <ap_ssh> <client_ssh> [distance_m]
#
#   <ap_ssh>     e.g. root@192.168.1.235
#   <client_ssh> e.g. ubuntu@192.168.1.132
#   [distance_m] the distance to label this row with (default: 0)
#
# The client defaults to the Alta (wlan0, 10.41.254.2). Another client is
# named in the environment, e.g. the Pi 5 station:
#
#   CLIENT_IFACE=halow0 CLIENT_HA=10.41.254.3 sh halow-distance-sweep.sh ...
#
# The row is appended to ./distance-sweep.csv and the raw evidence to
# ./sweep-evidence/<distance_m>-<timestamp>/.
#
# NOTHING here fabricates a measurement. A reading that cannot be taken is
# recorded as "unavailable" together with the paths that were searched, and
# the row keeps a column for it. In particular the carrier MCS row depends on
# mmrc_table_csv, whose path moves with the phy enumeration, so it is
# discovered at run time and its absence is reported rather than guessed.
set -u

AP=${1:?usage: halow-distance-sweep.sh <ap_ssh> <client_ssh> [distance_m]}
CLIENT=${2:?usage: halow-distance-sweep.sh <ap_ssh> <client_ssh> [distance_m]}
DIST=${3:-0}

AP_HA=10.41.254.1 # AP's address on the HaLow subnet
CLIENT_HA=${CLIENT_HA:-10.41.254.2}       # client's address on the HaLow subnet
CLIENT_IFACE=${CLIENT_IFACE:-wlan0}       # client's HaLow interface
IPERF_PORT=5201
IPERF_TIME=30
SETTLE_SECONDS=60

OUT_CSV=./distance-sweep.csv
EVIDENCE_ROOT=./sweep-evidence
TS=$(date -u +%Y%m%dT%H%M%SZ)
EVIDENCE=$EVIDENCE_ROOT/${DIST}m-$TS
mkdir -p "$EVIDENCE"

# Run a command on a board, capturing stdout+stderr into the evidence dir.
remote() {
	# remote <label> <ssh-target> <command...>
	label=$1
	target=$2
	shift 2
	timeout 120 ssh -o BatchMode=yes -o StrictHostKeyChecking=no "$target" "$@" \
		>"$EVIDENCE/$label.txt" 2>&1
	echo $?
}

# Extract a single value from a captured file. Prints "unavailable" when the
# file has no such line, so an unreadable counter is never turned into a 0.
extract() {
	# extract <file> <sed-expression>
	file=$1
	expr=$2
	if [ ! -f "$file" ]; then
		echo "unavailable"
		return
	fi
	value=$(sed -n "$expr" "$file" 2>/dev/null | head -1 | tr -d '[:space:]')
	if [ -z "$value" ]; then
		echo "unavailable"
	else
		echo "$value"
	fi
}

echo "== A4 sweep point: ${DIST} m ==" >&2
echo "   evidence: $EVIDENCE" >&2

# ---------------------------------------------------------------- settle ---
echo "-- settling ${SETTLE_SECONDS}s" >&2
sleep "$SETTLE_SECONDS"

# ------------------------------------------------- channel/BW readback -----
# The A1 override is runtime-only, so it must be re-checked at every point.
echo "-- reading channel/bandwidth on the AP" >&2
remote ap-channel "$AP" "morse_cli -i wlh0 channel" >/dev/null
# The real output is:
#   Operating Frequency: 914000 kHz
#   Operating BW: 4 MHz
#   Primary BW: 2 MHz
#   Primary Channel Index: 1
# The frequency is reported in kHz, so it is converted to MHz.
BW=$(extract "$EVIDENCE/ap-channel.txt" 's/.*Operating BW: *\([0-9]*\) *MHz.*/\1/p')
PRIMARY_BW=$(extract "$EVIDENCE/ap-channel.txt" 's/.*Primary BW: *\([0-9]*\) *MHz.*/\1/p')
PRIMARY=$(extract "$EVIDENCE/ap-channel.txt" 's/.*Primary Channel Index: *\([0-9]*\).*/\1/p')
FREQ_KHZ=$(extract "$EVIDENCE/ap-channel.txt" 's/.*Operating Frequency: *\([0-9]*\) *kHz.*/\1/p')
if [ "$FREQ_KHZ" != "unavailable" ]; then
	FREQ=$(awk "BEGIN{printf \"%.3f\", $FREQ_KHZ/1000}")
else
	FREQ=unavailable
fi

# ------------------------------------------------------ AP-side evidence ---
# The AP can serve several stations at once (the Alta and the Pi 5 share it),
# so every per-station reading is taken from the CLIENT's own entry, found by
# the MAC address of its HaLow interface - never from whichever station the AP
# lists first. An unknown MAC selects nothing, so those readings become
# "unavailable" instead of another station's values.
echo "-- AP: station dump, association, carrier counters" >&2
remote cl-mac "$CLIENT" "cat /sys/class/net/$CLIENT_IFACE/address" >/dev/null
CLIENT_MAC=$(grep -oiE '^([0-9a-f]{2}:){5}[0-9a-f]{2}$' "$EVIDENCE/cl-mac.txt" 2>/dev/null |
	tail -1 | tr 'A-F' 'a-f')
STATION_RC=$(remote ap-station "$AP" "iw dev wlh0 station dump")
ALLSTA_RC=$(remote ap-allsta "$AP" \
	"hostapd_cli_s1g -p /var/run/hostapd_s1g -i wlh0 all_sta")
awk -v mac="$CLIENT_MAC" '/^Station / {keep = (mac != "" && $2 == mac)} keep' \
	"$EVIDENCE/ap-station.txt" >"$EVIDENCE/ap-station-client.txt" 2>/dev/null
# hostapd opens each station's block with a line holding only its MAC.
awk -v mac="$CLIENT_MAC" '
	length($0) == 17 && $0 ~ /^[0-9a-f:]+$/ {keep = (mac != "" && $0 == mac)}
	keep' "$EVIDENCE/ap-allsta.txt" >"$EVIDENCE/ap-allsta-client.txt" 2>/dev/null

RSSI=$(extract "$EVIDENCE/ap-station-client.txt" 's/^[[:space:]]*signal:[[:space:]]*\(-*[0-9]*\).*/\1/p')
# NOTE: this driver's `iw station dump` has no `associated:`/`authenticated:`
# lines, so the association state comes from hostapd's station flags, which
# do report [AUTH][ASSOC][AUTHORIZED]. `iw`'s signal/rate fields are the
# 2.4 GHz compatibility layer on this driver, not the HaLow radio - the
# HaLow path counters are the mmrc_table_csv rows.
#
# grep -c prints 0 AND exits 1 when nothing matches, so a `|| echo 0` fallback
# would produce "0<newline>0"; counts are used as printed, and an empty count
# means grep could not read the file.
if [ -n "$CLIENT_MAC" ] && [ "$ALLSTA_RC" = 0 ]; then
	n=$(grep -c "\[ASSOC\]" "$EVIDENCE/ap-allsta-client.txt" 2>/dev/null)
	[ "${n:-0}" -gt 0 ] && ASSOCIATED=yes || ASSOCIATED=no
	n=$(grep -c "\[AUTH\]" "$EVIDENCE/ap-allsta-client.txt" 2>/dev/null)
	[ "${n:-0}" -gt 0 ] && AUTH=yes || AUTH=no
else
	ASSOCIATED=unavailable
	AUTH=unavailable
fi
INACTIVE=$(extract "$EVIDENCE/ap-station-client.txt" \
	's/^[[:space:]]*inactive time:[[:space:]]*\([0-9]*\).*/\1/p')
TX_RETRIES=$(extract "$EVIDENCE/ap-station-client.txt" \
	's/^[[:space:]]*tx retries:[[:space:]]*\([0-9]*\).*/\1/p')
TX_FAILED=$(extract "$EVIDENCE/ap-station-client.txt" \
	's/^[[:space:]]*tx failed:[[:space:]]*\([0-9]*\).*/\1/p')
# Every station the AP serves shares the channel with the client.
if [ "$STATION_RC" = 0 ]; then
	STA_COUNT=$(grep -c "^Station " "$EVIDENCE/ap-station.txt" 2>/dev/null)
	STA_COUNT=${STA_COUNT:-0}
else
	STA_COUNT=unavailable
fi

# The carrier counters live in a debugfs file whose path moves with the phy
# enumeration, so it is discovered at run time. A missing file is recorded
# as unavailable together with the paths that were searched.
#
# remote() writes the command's output to the evidence file and prints only
# its exit status, so the path is read back out of that file.
remote ap-mmrc-search "$AP" \
	"ls /sys/kernel/debug/ieee80211/*/morse/mmrc_table_csv 2>/dev/null" >/dev/null
MMRC_PATH=$(head -1 "$EVIDENCE/ap-mmrc-search.txt" 2>/dev/null | tr -d '[:space:]')
# The file lives on the AP, so the existence check has to run there too - a
# local -f test would always fail.
if [ -z "$MMRC_PATH" ]; then
	MMRC_PATH=""
elif [ "$(remote ap-mmrc-check "$AP" "test -f '$MMRC_PATH' && echo yes || echo no")" != "0" ]; then
	: # remote() printed the exit status of the test, which is what matters
fi
MMRC_EXISTS=$(cat "$EVIDENCE/ap-mmrc-check.txt" 2>/dev/null | tr -d '[:space:]')
if [ "$MMRC_EXISTS" != "yes" ]; then
	MMRC_PATH=""
	echo "mmrc_table_csv unavailable; searched /sys/kernel/debug/ieee80211/*/morse/mmrc_table_csv" \
		>"$EVIDENCE/ap-mmrc-search.txt"
fi
if [ -n "$MMRC_PATH" ]; then
	remote ap-mmrc-before "$AP" "cat '$MMRC_PATH'" >/dev/null
else
	: >"$EVIDENCE/ap-mmrc-before.txt"
fi

# ------------------------------------------------------ client-side setup ---
echo "-- client: interface, address, route" >&2
remote cl-iface "$CLIENT" "iw dev $CLIENT_IFACE link" >/dev/null
remote cl-addr "$CLIENT" "ip -4 -o addr show dev $CLIENT_IFACE" >/dev/null
remote cl-route "$CLIENT" "ip route get $AP_HA" >/dev/null

CLIENT_ASSOC=$(extract "$EVIDENCE/cl-iface.txt" 's/^Connected to .*/yes/p')
[ "$CLIENT_ASSOC" = "yes" ] || CLIENT_ASSOC=no
ROUTE_DEV=$(extract "$EVIDENCE/cl-route.txt" 's/.* dev \([a-z0-9]*\).*/\1/p')

# The client must hold the HaLow-subnet address, otherwise its traffic is
# relayed over the 2.4 GHz backhaul and the measurement is not of the radio.
HAS_HA_ADDR=$(grep -c "inet $CLIENT_HA/" "$EVIDENCE/cl-addr.txt" 2>/dev/null)
[ -z "$HAS_HA_ADDR" ] && HAS_HA_ADDR=0

# ----------------------------------------------------------- throughput ----
# The iperf3 SERVER runs on the AP, bound to the AP's HaLow address - the
# goal's A3 puts the server on the receiver side, and the AP is the
# receiver for the client->AP direction.
#
# The client is then the sender for client->AP (plain iperf3) and the
# receiver for AP->client (-R, reverse). Both runs are executed on the
# client, so both summary rows are read from the client's own output.
echo "-- AP: iperf3 server on the HaLow address" >&2
remote ap-iperf-server "$AP" \
	"pkill -f 'iperf3 -s.*$IPERF_PORT' 2>/dev/null; iperf3 -s -D -p $IPERF_PORT -B $AP_HA; sleep 2; ss -ltn 2>/dev/null | grep $IPERF_PORT" \
	>/dev/null

echo "-- client -> AP (client is the sender), ${IPERF_TIME}s" >&2
remote cl-iperf-up "$CLIENT" \
	"iperf3 -c $AP_HA -p $IPERF_PORT -t $IPERF_TIME" >/dev/null
# The summary row is the one carrying "sender"/"receiver". Its rate appears
# BEFORE that word: "4.87 MBytes  6.80 Mbits/sec    2   sender".
UP_BITRATE=$(awk '/sender/ {for (i=1;i<=NF;i++) if ($i=="Mbits/sec") print $(i-1)}' \
	"$EVIDENCE/cl-iperf-up.txt" | tail -1)
UP_RETR=$(awk '/sender/ {for (i=1;i<=NF;i++) if ($i ~ /^[0-9]+$/ && $(i+1)=="sender") print $i}' \
	"$EVIDENCE/cl-iperf-up.txt" | tail -1)
[ -z "$UP_BITRATE" ] && UP_BITRATE=unavailable
[ -z "$UP_RETR" ] && UP_RETR=unavailable

echo "-- AP -> client (client is the receiver), ${IPERF_TIME}s" >&2
remote cl-iperf-down "$CLIENT" \
	"iperf3 -c $AP_HA -p $IPERF_PORT -t $IPERF_TIME -R" >/dev/null
DOWN_BITRATE=$(awk '/receiver/ {for (i=1;i<=NF;i++) if ($i=="Mbits/sec") print $(i-1)}' \
	"$EVIDENCE/cl-iperf-down.txt" | tail -1)
DOWN_RETR=$(awk '/receiver/ {for (i=1;i<=NF;i++) if ($i ~ /^[0-9]+$/ && $(i+1)=="receiver") print $i}' \
	"$EVIDENCE/cl-iperf-down.txt" | tail -1)
[ -z "$DOWN_BITRATE" ] && DOWN_BITRATE=unavailable
[ -z "$DOWN_RETR" ] && DOWN_RETR=unavailable

# ------------------------------------------------------------- ping -------
echo "-- ping, 10 s at 0.1 s" >&2
remote cl-ping "$CLIENT" "ping -i 0.1 -c 100 -W 2 $AP_HA" >/dev/null
# iputils prints "100 packets transmitted, 98 received, 2% packet loss" - the
# percentage carries its own "%", so it is read by position rather than by a
# pattern that assumes a space before it.
PING_LOSS=$(awk '/packet loss/ {for (i=1;i<=NF;i++) if ($i ~ /%$/) {v=$i; sub(/%$/,"",v); print v; exit}}' \
	"$EVIDENCE/cl-ping.txt" | tail -1)
PING_RECEIVED=$(awk '/packets transmitted/ {for (i=1;i<=NF;i++) if ($i=="received,") print $(i-1)}' \
	"$EVIDENCE/cl-ping.txt" | tail -1)
PING_AVG=$(awk '/rtt min\/avg\/max\/mdev/ {split($4,a,"/"); print a[2]}' \
	"$EVIDENCE/cl-ping.txt" | tail -1)
PING_MAX=$(awk '/rtt min\/avg\/max\/mdev/ {split($4,a,"/"); print a[3]}' \
	"$EVIDENCE/cl-ping.txt" | tail -1)
[ -z "$PING_LOSS" ] && PING_LOSS=unavailable
[ -z "$PING_RECEIVED" ] && PING_RECEIVED=unavailable
[ -z "$PING_AVG" ] && PING_AVG=unavailable
[ -z "$PING_MAX" ] && PING_MAX=unavailable

# -------------------------------------------------- carrier counter diff ---
# The carrier row is identified by the row whose total_attempts moved during
# the transfer - NOT by the idle "A" rate-selection marker, which walks the
# rate table even when nothing is being sent.
#
# mmrc_table_csv columns (19):
#   1 bandwidth  2 guard  3 evidence  4 rate_selection  5 mcs  6 ss
#   7 index      8 airtime  9 max_throughput  10 average_throughput
#   11 probability 12 last_retry 13 last_success 14 last_attempts
#   15 total_success 16 total_attempts 17 mpdu_success 18 mpdu_failures
#   19 mac_address
CARRIER_INDEX=unavailable
CARRIER_MAX=unavailable
CARRIER_ATTEMPTS=unavailable
CARRIER_SUCCESSES=unavailable
CARRIER_RATIO=unavailable

if [ -n "$MMRC_PATH" ]; then
	remote ap-mmrc-after "$AP" "cat '$MMRC_PATH'" >/dev/null
	# The file holds one rate table per associated station, all with the same
	# indices, so only the CLIENT's rows (column 19, its MAC) are compared. For
	# each index, the delta of total_attempts between the two captures; the
	# carrier is the row with the largest attempt delta. An index missing from
	# the first capture (the client associated between the two) is skipped:
	# its count started at that association, not at this window.
	CARRIER=$(awk -F, -v mac="$CLIENT_MAC" '
		NR==FNR { if (FNR>1 && mac != "" && $19 == mac) { a[$7]=$16; s[$7]=$15 } next }
		FNR>1 && mac != "" && $19 == mac && ($7 in a) {
			d = $16 - a[$7]
			if (d > best) {
				best = d; idx = $7; mx = $9
				at = d
				su = $15 - s[$7]
			}
		}
		END {
			if (idx != "") {
				printf "%s %s %s %s", idx, mx, at, su
			}
		}' "$EVIDENCE/ap-mmrc-before.txt" "$EVIDENCE/ap-mmrc-after.txt")
	if [ -n "$CARRIER" ]; then
		# shellcheck disable=SC2086
		set -- $CARRIER
		CARRIER_INDEX=$1
		CARRIER_MAX=$2
		CARRIER_ATTEMPTS=$3
		CARRIER_SUCCESSES=$4
		# The ratio is over THIS window's deltas, not the cumulative totals.
		if [ -n "$CARRIER_ATTEMPTS" ] && [ "$CARRIER_ATTEMPTS" != "0" ]; then
			CARRIER_RATIO=$(awk "BEGIN{printf \"%.4f\", $CARRIER_SUCCESSES/$CARRIER_ATTEMPTS}")
		fi
	fi
else
	: >"$EVIDENCE/ap-mmrc-after.txt"
fi

# ------------------------------------------------------- write the row -----
HEADER=distance_m,timestamp,operating_bw_mhz,primary_bw_mhz,primary_index,freq_mhz,rssi_dbm,associated,authenticated,inactive_ms,sta_count,tx_retries,tx_failed,route_dev,client_has_ha_addr,up_client_to_ap_mbit,up_retr,down_ap_to_client_mbit,down_retr,ping_received,ping_loss_pct,ping_avg_ms,ping_max_ms,carrier_index,carrier_max_mbit,carrier_attempts,carrier_successes,carrier_success_ratio,client_mac
if [ ! -f "$OUT_CSV" ]; then
	echo "$HEADER" >"$OUT_CSV"
fi
ROW="$DIST,$TS,${BW:-unavailable},${PRIMARY_BW:-unavailable},${PRIMARY:-unavailable},${FREQ:-unavailable},${RSSI:-unavailable},${ASSOCIATED:-unavailable},${AUTH:-unavailable},${INACTIVE:-unavailable},${STA_COUNT:-unavailable},${TX_RETRIES:-unavailable},${TX_FAILED:-unavailable},${ROUTE_DEV:-unavailable},${HAS_HA_ADDR},${UP_BITRATE:-unavailable},${UP_RETR:-unavailable},${DOWN_BITRATE:-unavailable},${DOWN_RETR:-unavailable},${PING_RECEIVED:-unavailable},${PING_LOSS:-unavailable},${PING_AVG:-unavailable},${PING_MAX:-unavailable},${CARRIER_INDEX:-unavailable},${CARRIER_MAX:-unavailable},${CARRIER_ATTEMPTS:-unavailable},${CARRIER_SUCCESSES:-unavailable},${CARRIER_RATIO:-unavailable},${CLIENT_MAC:-unavailable}"
echo "$ROW" >>"$OUT_CSV"

echo >&2
echo "== row appended to $OUT_CSV ==" >&2
echo "$ROW" >&2
echo >&2
echo "Evidence in $EVIDENCE" >&2
echo "Note: 'unavailable' means the reading could not be taken - it is not a zero." >&2
