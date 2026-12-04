#!/bin/sh
# UDP over the HaLow radio path, Pi 5 (10.41.254.3) <-> AP1 (10.41.254.1), with a
# concurrent 10 Hz ping, and interface byte counters read on both ends before and
# after every run so the path is proven rather than assumed:
#   radio:    Pi 5 halow0 <-> AP wlh0
#   not used: Pi 5 wlan0 / AP phy1-sta0 (house WiFi; carries only the SSH control)
set -u
AP=root@192.168.1.235
CL=kp@192.168.1.99
OUT=${1:?usage: halow-udp-bench.sh <outdir>}
mkdir -p "$OUT"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=6"

ctr() { # ctr <target> <ifaces...> -> "iface tx rx" lines
	target=$1; shift
	timeout 30 $SSH "$target" "for i in $*; do echo \$i \$(cat /sys/class/net/\$i/statistics/tx_bytes) \$(cat /sys/class/net/\$i/statistics/rx_bytes); done"
}

timeout 30 $SSH "$AP" 'pgrep -f "iperf3 -s.*5201" >/dev/null || iperf3 -s -D -p 5201 -B 10.41.254.1; sleep 1; netstat -ltn 2>/dev/null | grep ":5201"' >"$OUT/server.txt" 2>&1

run() { # run <label> <seconds> <iperf3 args...>
	label=$1; secs=$2; shift 2
	ctr "$AP" wlh0 phy1-sta0 >"$OUT/$label.ap-before"
	ctr "$CL" halow0 wlan0 >"$OUT/$label.cl-before"
	timeout $((secs + 90)) $SSH "$CL" "ping -i 0.1 -c $((secs * 10)) -W 2 10.41.254.1 >/tmp/ping.$label 2>&1 &
		iperf3 -c 10.41.254.1 -p 5201 -t $secs $*; wait; echo '## ping'; cat /tmp/ping.$label; rm -f /tmp/ping.$label" \
		>"$OUT/$label.txt" 2>&1
	ctr "$AP" wlh0 phy1-sta0 >"$OUT/$label.ap-after"
	ctr "$CL" halow0 wlan0 >"$OUT/$label.cl-after"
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
			{printf "   %s %-10s tx +%.2f MB  rx +%.2f MB\n", side, $1, ($2-tx[$1])/1e6, ($3-rx[$1])/1e6}' \
			"$OUT/$label.$side-before" "$OUT/$label.$side-after"
	done
done
