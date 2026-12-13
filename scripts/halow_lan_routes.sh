#!/bin/bash
# halow-lan-routes.sh - keep a HaLow station's LAN traffic on HaLow where it has to be (Pi 5, Alta).
#
# Behind the relaying AP (the Orange Pi 4 Pro's netpanel relay, bridged to the house LAN) a station holds two
# addresses on the house /24: its WiFi address and a lease taken over HaLow through the AP's relay.
# Routes are chosen by destination and the WiFi routes win (metric 600 vs 700), so a LAN host
# that reaches the station on its HaLow lease is answered over the WiFi: the request arrives by
# radio, the reply leaves by WiFi, and with the WiFi dead (the shed: -83 dBm, ~43 % loss on
# 2026-10-12) the reply is lost. This keeps one rule, "from <lease> lookup $TABLE", whose table
# holds the HaLow interface's connected networks and its DHCP default route, so whatever is sent
# from the lease leaves by HaLow. Traffic from the WiFi address is left alone;
# halow-wifi-failover.sh moves that once the WiFi is dead.
#
# Behind a NAT AP (the Orange Pi before its relay, 192.168.50.0/24; retired) the LAN was reached
# through the AP, which NATed onto it: while halow0 holds 192.168.50.20 this keeps 192.168.1.0/24
# and 192.168.1.1 via 192.168.50.1 at metric 500, ahead of the WiFi. Behind the relaying access
# points that address never appears, so that branch does nothing.
#
# halow-lan-routes.timer runs this every 5 s: the lease is dynamic, the kernel flushes routes when
# the HaLow link or its address goes, and systemd-networkd removes foreign rules when it starts.
# Not a networkd [RoutingPolicyRule]: that needs a fixed From= address. Safe at any time: it adds
# only what is missing, removes only its own rule and table entries once they no longer match the
# lease, never deletes main-table routes and never touches a link. With no lease (wificommand's AP
# mode, or HaLow down) it leaves nothing behind. Prints one line per change, for the journal.
# Interface and numbers come from the environment (/etc/default/halow-routing on the Alta).
set -u

IFACE=${HALOW_IF:-halow0}
TABLE=${HALOW_TABLE:-915}       # the 915 MHz band
PREF=${HALOW_RULE_PREF:-915}
NAT_ADDR=192.168.50.20
NAT_GW=192.168.50.1
NAT_METRIC=500

rc=0
fail() { echo "$*" >&2; rc=1; }

# NAT AP: reach the LAN through the AP.
if ip -4 -o address show dev "$IFACE" 2>/dev/null | grep -qF "inet $NAT_ADDR/"; then
    for dst in 192.168.1.0/24 192.168.1.1; do
        [ -n "$(ip -4 route show "$dst" via "$NAT_GW" dev "$IFACE" metric "$NAT_METRIC")" ] && continue
        if ip -4 route replace "$dst" via "$NAT_GW" dev "$IFACE" proto static metric "$NAT_METRIC"; then
            echo "re-added missing route $dst via $NAT_GW dev $IFACE metric $NAT_METRIC"
        else
            fail "failed to add route $dst via $NAT_GW dev $IFACE metric $NAT_METRIC"
        fi
    done
fi

addr=$(ip -4 -o address show dev "$IFACE" dynamic 2>/dev/null | awk '{ split($4, a, "/"); print a[1]; exit }')

# What table $TABLE should hold, in the form `ip route show` prints it.
want=""
if [ -n "$addr" ]; then
    want=$(
        ip -4 route show table main dev "$IFACE" scope link |
            awk -v d="$IFACE" '{ print $1 " dev " d " scope link" }'
        ip -4 route show table main default dev "$IFACE" |
            awk -v d="$IFACE" '{ for (i = 1; i < NF; i++) if ($i == "via") { print "default via " $(i + 1) " dev " d; exit } }'
    )
fi
# `ip route show` ends each line with a space, and a down link marks routes "linkdown"; neither
# is a difference worth re-adding a route for.
have=$(ip -4 route show table "$TABLE" 2>/dev/null | sed -E 's/ linkdown//; s/[[:space:]]+$//')
rules=$(ip -4 rule show 2>/dev/null |
    awk -v p="$PREF:" -v t="$TABLE" '$1 == p && $2 == "from" && $4 == "lookup" && $5 == t { print $3 }')

# Rules go out before their routes and come in after them, so a rule never points at a
# half-built table (an empty table would only fall through to main anyway).
for from in $rules; do
    [ "$from" = "$addr" ] && continue
    if ip -4 rule del pref "$PREF" from "$from" lookup "$TABLE"; then
        echo "removed rule from $from lookup $TABLE: no longer the $IFACE lease"
    else
        fail "failed to remove rule from $from lookup $TABLE"
    fi
done

# $r is a route as `ip route show` prints it; it is split into arguments on purpose.
while IFS= read -r r; do
    [ -n "$r" ] || continue
    grep -qxF -- "$r" <<<"$want" && continue
    # shellcheck disable=SC2086
    if ip -4 route del $r table "$TABLE"; then
        echo "removed route $r (table $TABLE)"
    else
        fail "failed to remove route $r (table $TABLE)"
    fi
done <<<"$have"

while IFS= read -r r; do
    [ -n "$r" ] || continue
    grep -qxF -- "$r" <<<"$have" && continue
    # shellcheck disable=SC2086
    if ip -4 route replace $r table "$TABLE"; then
        echo "added route $r (table $TABLE)"
    else
        fail "failed to add route $r (table $TABLE)"
    fi
done <<<"$want"

if [ -n "$addr" ] && ! grep -qxF -- "$addr" <<<"$rules"; then
    if ip -4 rule add pref "$PREF" from "$addr" lookup "$TABLE"; then
        echo "added rule from $addr lookup $TABLE: traffic from the $IFACE lease leaves by $IFACE"
    else
        fail "failed to add rule from $addr lookup $TABLE"
    fi
fi
exit "$rc"
