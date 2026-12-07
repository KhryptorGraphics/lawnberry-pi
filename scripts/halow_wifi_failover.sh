#!/bin/bash
# halow-wifi-failover.sh - move the WiFi's routes behind HaLow while the WiFi passes nothing.
#
# The WiFi can stay associated while passing almost nothing (the shed: -83 dBm, ~43 % loss on
# 2026-10-12). Its routes then stay up and keep winning (metric 600; the HaLow lease's are 700),
# so the host is cut off although HaLow works. Each round (~6 s) this pings the WiFi's gateway
# through the WiFi. After two rounds with at most 1 of 4 replies, and only if the HaLow gateway
# answers at least 2 of 4 through HaLow, it re-adds every IPv4 route of the WiFi at metric 1500,
# so the HaLow lease's routes (LAN, gateway, default) win. It puts them back at their own metric
# after three rounds of 4/4 through the WiFi, or as soon as HaLow has gone silent for two rounds
# while the WiFi still answers, so it never keeps the host on the worse of two paths.
#
# The HaLow gateway is the gateway of the HaLow interface's default route: on the Orange Pi access point that is the
# house router, reached through the AP's relay. With no HaLow lease there is nothing to fail over
# to, and nothing is changed. While failed over, reach the host on its HaLow lease:
# halow-lan-routes.sh keeps replies from the lease on HaLow. systemd-networkd re-adds its WiFi
# routes at their own metric on a DHCP renewal; they are demoted again on the next round. A
# restart that finds the WiFi routes still demoted carries on from there.
# Interfaces come from the environment (/etc/default/halow-routing, optional).
set -u

WIFI=${WIFI_IF:-wlan0}
HALOW=${HALOW_IF:-halow0}
DEMOTED_METRIC=1500
WIFI_METRIC=${WIFI_METRIC:-600}   # assumed original metric when resuming after a restart

# Replies out of 4 pings sent through interface $1 to $2.
replies() {
    local n
    n=$(ping -I "$1" -c 4 -i 0.5 -W 1 -q "$2" 2>/dev/null | awk '/packets transmitted/ { print $4; exit }')
    echo "${n:-0}"
}
gateway() {
    ip -4 route show table main default dev "$1" |
        awk '{ for (i = 1; i < NF; i++) if ($i == "via") { print $(i + 1); exit } }'
}
# The metric of each route line on stdin, one per line.
route_metric() { awk '{ for (i = 1; i < NF; i++) if ($i == "metric") { print $(i + 1); break } }'; }

# Re-add every IPv4 route of the WiFi in the main table at metric $1, removing the old copy.
set_wifi_metric() {
    local to=$1 r spec m
    while IFS= read -r r; do
        [ -n "$r" ] || continue
        m=$(route_metric <<<"$r"); m=${m:-0}
        [ "$m" = "$to" ] && continue
        # Some iproute2 versions print the device even when filtering by it; it is appended below.
        spec=$(sed -E 's/ dev [^ ]+//; s/ metric [0-9]+//; s/ linkdown//' <<<"$r")
        # $spec is a route as `ip route show` prints it; it is split into arguments on purpose.
        # shellcheck disable=SC2086
        if ip -4 route replace $spec dev "$WIFI" metric "$to"; then
            # shellcheck disable=SC2086
            ip -4 route del $spec dev "$WIFI" metric "$m" ||
                echo "failed to remove $spec dev $WIFI metric $m" >&2
        else
            echo "failed to re-add $spec dev $WIFI at metric $to" >&2
        fi
    done < <(ip -4 route show table main dev "$WIFI")
}

demoted=0; bad=0; good=0; hdead=0; orig=$WIFI_METRIC
if ip -4 route show table main dev "$WIFI" | route_metric | grep -qx "$DEMOTED_METRIC"; then
    demoted=1
    echo "resuming failed over: $WIFI routes are at metric $DEMOTED_METRIC; they go back to $orig once $WIFI is healthy"
fi

while sleep 2; do
    wgw=$(gateway "$WIFI")
    if [ -z "$wgw" ]; then          # WiFi down or without a lease: its routes are gone already
        (( demoted )) && echo "$WIFI has no default route any more; nothing left to demote"
        demoted=0; bad=0; good=0; hdead=0
        continue
    fi
    r=$(replies "$WIFI" "$wgw")
    hgw=$(gateway "$HALOW")

    if (( ! demoted )); then
        if (( r > 1 )); then
            bad=0
            continue
        fi
        bad=$((bad + 1))
        (( bad >= 2 )) || continue
        [ -n "$hgw" ] || continue
        h=$(replies "$HALOW" "$hgw")
        (( h >= 2 )) || continue
        orig=$(ip -4 route show table main default dev "$WIFI" | route_metric | head -1)
        orig=${orig:-0}
        set_wifi_metric "$DEMOTED_METRIC"
        demoted=1; bad=0; good=0; hdead=0
        echo "$WIFI dead ($r/4 from $wgw), HaLow answers ($h/4 from $hgw): $WIFI routes moved from metric $orig to $DEMOTED_METRIC"
        continue
    fi

    set_wifi_metric "$DEMOTED_METRIC"
    h=0
    [ -n "$hgw" ] && h=$(replies "$HALOW" "$hgw")
    if (( h == 0 )); then hdead=$((hdead + 1)); else hdead=0; fi
    if (( r == 4 )); then good=$((good + 1)); else good=0; fi
    if (( good >= 3 )); then
        why="$WIFI healthy again (3 rounds of 4/4 from $wgw)"
    elif (( hdead >= 2 && r >= 1 )); then
        why="HaLow silent for 2 rounds (${hgw:-no gateway}) while $WIFI still answers ($r/4)"
    else
        continue
    fi
    set_wifi_metric "$orig"
    demoted=0; good=0; hdead=0; bad=0
    echo "$why: $WIFI routes back at metric $orig"
done
