#!/bin/bash
# halow-dhcp-kick.sh - start a fresh DHCP exchange when a HaLow station is associated but has no
# lease, so the mower is reachable again within seconds of reconnecting, not minutes.
#
# After a re-association the DHCP client restarts with its own backoff (2, 4, 8 ... 64 s). Through
# AP1's relay the first tries sometimes all go unanswered: on the Alta the lease took 13 min on
# 2026-11-07 and 3 min 14 s on 2026-11-08 (RESULTS-track-a.md). A fresh exchange on a settled
# association takes about 2 s. So when the interface is a station with carrier but no dynamic
# IPv4 address for two checks in a row (5-10 s), this restarts its configuration
# (networkctl reconfigure).
# Run by halow-lan-routes.service every 5 s, before the route helper. It acts only in station
# mode (an AP-mode halow0 has no lease by design). Prints one line per restart, for the journal.
# The reconfigure re-applies every .network file for the interface, so on the Pi 5 the static
# 10.41.254.3/16 and 192.168.77.1/24 also drop and return.
set -u

IFACE=${HALOW_IF:-halow0}
STATE=/run/halow-dhcp-kick.$IFACE   # consecutive checks without a lease

# Not associated for 2 min: say so once. Both stations limit their scans to AP1's channel
# (scan_freq in wpa_supplicant: 0.4 s per scan instead of 9.3 s for all 48 channels), so a changed
# AP1 channel or width shows up here first.
LOST=/run/halow-unassociated.$IFACE
if [ "$(cat "/sys/class/net/$IFACE/carrier" 2>/dev/null)" != 1 ] &&
    iw dev "$IFACE" info 2>/dev/null | grep -q 'type managed'; then
    [ -f "$LOST" ] || date +%s > "$LOST"
    since=$(( $(date +%s) - $(head -1 "$LOST") ))
    if (( since >= 120 )) && ! grep -qx logged "$LOST"; then
        echo "$IFACE not associated for $since s: does scan_freq still match AP1's channel?"
        echo logged >> "$LOST"
    fi
else
    rm -f "$LOST"
fi

# A station with carrier but no dynamic IPv4 address is still waiting for its lease.
waiting() {
    [ "$(cat "/sys/class/net/$IFACE/carrier" 2>/dev/null)" = 1 ] &&
        iw dev "$IFACE" info 2>/dev/null | grep -q 'type managed' &&
        [ -z "$(ip -4 -o address show dev "$IFACE" dynamic 2>/dev/null)" ]
}
if ! waiting; then
    rm -f "$STATE"
    exit 0
fi
n=$(( $(cat "$STATE" 2>/dev/null || echo 0) + 1 ))
if (( n < 2 )); then
    echo "$n" > "$STATE"
    exit 0
fi
rm -f "$STATE"
if networkctl reconfigure "$IFACE"; then
    echo "$IFACE associated without a DHCP lease for $n checks: restarted its configuration"
else
    echo "$IFACE associated without a DHCP lease: networkctl reconfigure failed" >&2
    exit 1
fi
