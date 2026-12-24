#!/bin/bash
# shellcheck disable=SC2317,SC2329  # the helper functions run through check(), which ShellCheck cannot see
# halow-station-check.sh - does this HaLow station still have its reconnect settings?
#
# Run as root on the Pi 5 or the Alta after a cold power cycle, a reflash, or a panel's Apply
# (which rewrites the wpa_supplicant config and can drop the scan pin). Prints one PASS/FAIL line
# per setting (SKIP for a pin nobody configured) and exits 1 if any fails. The expected values are
# the 2026-11-08 settings in hardware/halow/alta-pi/README.md ("Station settings", "Lease
# restart", "Scan pinned"). The lease restart is the Pi 5's halow-lan-routes timer and the Alta's
# halow-watchdog, which renews a missing lease itself: the station with the watchdog is checked for it.
#
# The access point's channel comes from the station's own settings, /etc/default/halow-routing
# (HALOW_SCAN_FREQ, in MHz as `iw dev <if> link` prints it), never from a constant here: the
# access point has changed twice. Without HALOW_SCAN_FREQ the station is not expected to pin its
# scan and the two scan_freq checks print SKIP. HALOW_ROUTING_FILE names another settings file.
set -u
ROUTING_FILE=${HALOW_ROUTING_FILE:-/etc/default/halow-routing}
# shellcheck source=/dev/null  # the station's own settings, read at run time
[ -r "$ROUTING_FILE" ] && . "$ROUTING_FILE"
IFACE=${HALOW_IF:-halow0}
FREQ=${HALOW_SCAN_FREQ:-}            # the access point's channel as this station sees it; unset = no pin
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
if [ -n "$FREQ" ]; then
    check "scan_freq=$FREQ in $WPA_CONF" \
        grep -qE "^[[:space:]]*scan_freq=${FREQ}[[:space:]]*$" "$WPA_CONF"
    check "scan_freq=$FREQ live" test "$(live_freq)" = "$FREQ"
else
    echo "SKIP scan_freq in $WPA_CONF (HALOW_SCAN_FREQ is not set in $ROUTING_FILE)"
    echo "SKIP scan_freq live (HALOW_SCAN_FREQ is not set in $ROUTING_FILE)"
fi
if systemctl cat halow-watchdog.service >/dev/null 2>&1; then
    check "halow-watchdog.service active" systemctl -q is-active halow-watchdog.service
else
    check "halow-lan-routes.timer active" systemctl -q is-active halow-lan-routes.timer
    check "halow-dhcp-kick.sh installed and run by halow-lan-routes.service" kick_wired
fi
if systemctl cat halow-failover.service >/dev/null 2>&1; then
    check "halow-failover.service active" systemctl -q is-active halow-failover.service
fi
check "$IFACE associated" associated
check "$IFACE has a DHCP lease (${lease:-none})" test -n "$lease"
check "source rule: from ${lease:-<lease>} lookup $TABLE" has_rule
exit "$rc"
