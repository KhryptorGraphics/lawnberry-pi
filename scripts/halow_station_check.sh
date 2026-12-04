#!/bin/bash
# shellcheck disable=SC2317,SC2329  # the helper functions run through check(), which ShellCheck cannot see
# halow-station-check.sh - does this HaLow station still have its reconnect settings?
#
# Run as root on the Pi 5 or the Alta after a cold power cycle, a reflash, or wificommand's Apply
# (which rewrites the wpa_supplicant config and drops the scan pin). Prints one PASS/FAIL line
# per setting and exits 1 if any fails. The expected values are the 2026-11-08 settings in
# hardware/halow/alta-pi/README.md ("Station settings", "Lease restart", "Scan pinned").
# AP1's part is checked there with: ps w | grep 'relayd.*-p 20'
set -u
# shellcheck source=/dev/null  # the station's own settings, read at run time
[ -r /etc/default/halow-routing ] && . /etc/default/halow-routing
IFACE=${HALOW_IF:-halow0}
FREQ=${HALOW_SCAN_FREQ:-5520}        # AP1's channel as the stations see it
TABLE=${HALOW_TABLE:-915}
P=/sys/module/mac80211/parameters
rc=0

check() {   # check <description> <command...>
    local what=$1
    shift
    if "$@" >/dev/null 2>&1; then echo "PASS $what"; else echo "FAIL $what"; rc=1; fi
}
WPA_CONF=/etc/wpa_supplicant/wpa_supplicant-$IFACE.conf
associated() { iw dev "$IFACE" link | grep -q '^Connected'; }
kick_wired() {
    systemctl show -p ExecStart --value halow-lan-routes.service | grep -q halow-dhcp-kick
}
live_freq() { wpa_cli -i "$IFACE" get_network 0 scan_freq 2>/dev/null; }
lease=$(ip -4 -o address show dev "$IFACE" dynamic 2>/dev/null |
    awk '{ split($4, a, "/"); print a[1]; exit }')
has_rule() { [ -n "$lease" ] && ip -4 rule show | grep -q "from $lease lookup $TABLE"; }

check "mac80211 max_nullfunc_tries=10 (live)" test "$(cat $P/max_nullfunc_tries)" = 10
check "mac80211 probe_wait_ms=5000 (live)" test "$(cat $P/probe_wait_ms)" = 5000
check "mac80211 options kept for boot (/etc/modprobe.d/mac80211-halow.conf)" \
    grep -qs 'max_nullfunc_tries=10 probe_wait_ms=5000' /etc/modprobe.d/mac80211-halow.conf
check "scan_freq=$FREQ in $WPA_CONF" \
    grep -qE "^[[:space:]]*scan_freq=${FREQ}[[:space:]]*$" "$WPA_CONF"
check "scan_freq=$FREQ live" test "$(live_freq)" = "$FREQ"
check "halow-lan-routes.timer active" systemctl -q is-active halow-lan-routes.timer
check "halow-dhcp-kick.sh installed and run by halow-lan-routes.service" kick_wired
if systemctl cat halow-failover.service >/dev/null 2>&1; then
    check "halow-failover.service active" systemctl -q is-active halow-failover.service
fi
check "$IFACE associated" associated
check "$IFACE has a DHCP lease (${lease:-none})" test -n "$lease"
check "source rule: from ${lease:-<lease>} lookup $TABLE" has_rule
exit "$rc"
