#!/bin/bash
# halow-link-watch.sh - recover the shed Pi's only working link.
#
# The Pi's halow0 is a station of the Orange Pi 4 Pro access point (SSID orangepi4pro-halow0),
# which bridges the radio into the house LAN. A drop is silent here: the address and routes stay,
# but nothing reaches the AP, so SSH and telemetry just stop. The escalation ladder is deliberate:
#   3 min down   -> restart wpa_supplicant@halow0 (rebinds the station; keeps DHCP and routes)
#   10 min down  -> reboot, at most once per REBOOT_COOLDOWN seconds
# It never touches the morse module: a live reload wedges the MM6108 and only a cold power
# cycle clears it (README-STATE.md on the AP). A reboot is the last lever this host has;
# if the card is wedged past that, the mower needs hands on it.
# The access point's address is the station's own setting, HALOW_PEER_ADDR in
# /etc/default/halow-routing (the Orange Pi's 192.168.1.36 on the Pi 5); HALOW_WATCH_AP overrides it.
# With neither set the station is judged by its association alone. The answer must cross the
# radio: with Wi-Fi up the routing table sends 192.168.1.36 out of wlan0, so the ping is bound to
# the HaLow interface (docs/halow-topology.md). HALOW_ROUTING_FILE names another settings file.
set -u
ROUTING_FILE=${HALOW_ROUTING_FILE:-/etc/default/halow-routing}
# shellcheck source=/dev/null  # the station's own settings, read at run time
[ -r "$ROUTING_FILE" ] && . "$ROUTING_FILE"
IFACE=${HALOW_WATCH_IFACE:-${HALOW_IF:-halow0}}
AP=${HALOW_WATCH_AP:-${HALOW_PEER_ADDR:-}}
STATE=${HALOW_WATCH_STATE:-/var/lib/halow-link-watch}
LOG=$STATE/link-watch.log
RELOAD_AFTER=${HALOW_WATCH_RELOAD_AFTER:-3}     # consecutive 60 s checks before restarting wpa_supplicant
REBOOT_AFTER=${HALOW_WATCH_REBOOT_AFTER:-10}    # consecutive checks before rebooting
REBOOT_COOLDOWN=${HALOW_WATCH_REBOOT_COOLDOWN:-14400}  # 4 h between reboots
DRY=${HALOW_WATCH_DRY_RUN:-0}
mkdir -p "$STATE"
exec 9>"$STATE/.lock"
flock -w 10 9 || exit 0
now=$(date +%s)
log() { echo "$(date -u -Is) $*" >> "$LOG"; }

down_file=$STATE/down
down=$(cat "$down_file" 2>/dev/null || echo 0)

# Healthy = the station is associated to our BSS and, when an AP address is configured, the AP
# answers a ping that left by the HaLow interface.
assoc=$(timeout 5 iw dev "$IFACE" link 2>/dev/null | grep -c '^Connected to ')
ap_answers() { [ -z "$AP" ] || timeout 5 ping -I "$IFACE" -c1 -W2 -n "$AP" >/dev/null 2>&1; }
if [ "$assoc" -gt 0 ] && ap_answers; then
    if [ "$down" -gt 0 ]; then
        log "link back after $down failed check(s) ($(( down )) min)"
    fi
    echo 0 > "$down_file"
    echo 0 > "$STATE/reloads"
    exit 0
fi

down=$(( down + 1 ))
echo "$down" > "$down_file"
[ "$down" -eq 1 ] && log "link down: $IFACE is not associated, or ${AP:-the access point} did not answer"

if [ "$down" -ge "$RELOAD_AFTER" ]; then
    last_reload=$(cat "$STATE/last-reload" 2>/dev/null || echo 0)
    if [ $(( now - last_reload )) -ge 600 ]; then
        if [ "$DRY" = 1 ]; then
            log "DRY-RUN: would restart wpa_supplicant@$IFACE after $down failed check(s)"
        else
            log "restarting wpa_supplicant@$IFACE after $down failed check(s)"
            sync -f "$LOG" || true
            timeout 60 systemctl restart "wpa_supplicant@$IFACE" >> "$LOG" 2>&1 || \
                log "wpa_supplicant@$IFACE restart failed"
        fi
        echo "$now" > "$STATE/last-reload"
    fi
fi

if [ "$down" -ge "$REBOOT_AFTER" ]; then
    last_reboot=$(cat "$STATE/last-reboot" 2>/dev/null || echo 0)
    if [ $(( now - last_reboot )) -lt "$REBOOT_COOLDOWN" ]; then
        log "still down after $down checks; reboot suppressed (last reboot $(( (now - last_reboot) / 60 )) min ago)"
        exit 0
    fi
    if [ "$DRY" = 1 ]; then
        log "DRY-RUN: would reboot after $down failed check(s)"
        exit 0
    fi
    log "rebooting: link down for $down checks, last resort (no morse reload)"
    sync -f "$LOG" || true
    echo "$now" > "$STATE/last-reboot"
    systemctl reboot
fi
