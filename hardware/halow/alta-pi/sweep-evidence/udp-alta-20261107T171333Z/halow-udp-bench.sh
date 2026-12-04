#!/bin/sh
# UDP over the HaLow radio path between one client and AP1 (10.41.254.1), each run
# with a concurrent 10 Hz ping. Before and after every run it reads:
#   - interface byte counters on both ends: radio = client HaLow iface <-> AP wlh0;
#     not used = client WiFi iface / AP phy1-sta0 (house WiFi, which carries only
#     the SSH control);
#   - the AP's per-station byte counters (mac80211's own), so the client's bytes
#     are attributed to its station entry and any OTHER station's traffic during
#     the run is visible.
#
# usage: CL=<client_ssh> CL_HIF=<HaLow iface> CL_WIF=<WiFi iface> halow-udp-bench.sh <outdir>
set -u
AP=${AP:-root@192.168.1.235}
CL=${CL:?client ssh target}
CL_HIF=${CL_HIF:?client HaLow interface}
CL_WIF=${CL_WIF:?client WiFi interface}
OUT=${1:?usage: halow-udp-bench.sh <outdir>}
mkdir -p "$OUT"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=6"

ctr() { # ctr <target> <ifaces...> -> "iface tx_bytes rx_bytes" lines
	target=$1; shift
	timeout 30 $SSH "$target" "for i in $*; do echo \$i \$(cat /sys/class/net/\$i/statistics/tx_bytes) \$(cat /sys/class/net/\$i/statistics/rx_bytes); done"
}
sta() { # the AP's view per station: "mac tx_bytes(to it) rx_bytes(from it)"
	timeout 30 $SSH "$AP" "iw dev wlh0 station dump" |
		awk '/^Station/ {m = $2} /rx bytes:/ {rx[m] = $3} /tx bytes:/ {tx[m] = $3} END {for (m in tx) print m, tx[m], rx[m]}'
}

# pidof, not pgrep -f: the remote shell's own command line would match the pattern.
timeout 30 $SSH "$AP" 'pidof iperf3 >/dev/null || iperf3 -s -D -p 5201 -B 10.41.254.1; sleep 1; netstat -ltn 2>/dev/null | grep ":5201"' >"$OUT/server.txt" 2>&1

run() { # run <label> <seconds> <iperf3 args...>
	label=$1; secs=$2; shift 2
	ctr "$AP" wlh0 phy1-sta0 >"$OUT/$label.ap-before"
	ctr "$CL" "$CL_HIF" "$CL_WIF" >"$OUT/$label.cl-before"
	sta >"$OUT/$label.sta-before"
	timeout $((secs + 90)) $SSH "$CL" "ping -i 0.1 -c $((secs * 10)) -W 2 10.41.254.1 >/tmp/ping.$label 2>&1 &
		iperf3 -c 10.41.254.1 -p 5201 -t $secs $*; wait; echo '## ping'; cat /tmp/ping.$label; rm -f /tmp/ping.$label" \
		>"$OUT/$label.txt" 2>&1
	sta >"$OUT/$label.sta-after"
	ctr "$CL" "$CL_HIF" "$CL_WIF" >"$OUT/$label.cl-after"
	ctr "$AP" wlh0 phy1-sta0 >"$OUT/$label.ap-after"
}

run udp500k-up 30 -u -b 500K
run udp500k-down 30 -u -b 500K -R
run udpmax-up 20 -u -b 10M
run udpmax-down 20 -u -b 10M -R

for label in udp500k-up udp500k-down udpmax-up udpmax-down; do
	echo "== $label"
	grep -E '(sender|receiver)$' "$OUT/$label.txt" | sed 's/^/   /'
	grep -E 'packet loss|rtt min' "$OUT/$label.txt" | sed 's/^/   /'
	for side in ap cl; do
		awk -v side="$side" 'NR==FNR {tx[$1]=$2; rx[$1]=$3; next}
			{printf "   %s %-16s tx +%.2f MB  rx +%.2f MB\n", side, $1, ($2-tx[$1])/1e6, ($3-rx[$1])/1e6}' \
			"$OUT/$label.$side-before" "$OUT/$label.$side-after"
	done
	awk 'NR==FNR {tx[$1]=$2; rx[$1]=$3; next}
		{printf "   station %s  AP->sta +%.2f MB  sta->AP +%.2f MB\n", $1, ($2-tx[$1])/1e6, ($3-rx[$1])/1e6}' \
		"$OUT/$label.sta-before" "$OUT/$label.sta-after"
done
