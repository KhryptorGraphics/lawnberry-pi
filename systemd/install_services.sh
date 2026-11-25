#!/bin/bash
# LawnBerry Pi v2 Systemd Services Installation Script
# This script installs and enables the LawnBerry Pi systemd services
# Run as root: sudo bash install_services.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SYSTEMD_DIR="/etc/systemd/system"

echo "Installing LawnBerry Pi v2 systemd services..."

# Check if running as root
if [[ $EUID -ne 0 ]]; then
   echo "This script must be run as root (use sudo)" 
   exit 1
fi

# Copy service files
echo "Copying service files to $SYSTEMD_DIR..."
cp "$SCRIPT_DIR/lawnberry-database.service" "$SYSTEMD_DIR/"
cp "$SCRIPT_DIR/lawnberry-backend.service" "$SYSTEMD_DIR/"
cp "$SCRIPT_DIR/lawnberry-sensors.service" "$SYSTEMD_DIR/"
cp "$SCRIPT_DIR/lawnberry-health.service" "$SYSTEMD_DIR/"
cp "$SCRIPT_DIR/lawnberry-frontend.service" "$SYSTEMD_DIR/"
cp "$SCRIPT_DIR/lawnberry-camera.service" "$SYSTEMD_DIR/"
cp "$SCRIPT_DIR/lawnberry-remote-access.service" "$SYSTEMD_DIR/"
# Install new certificate renewal units
cp "$SCRIPT_DIR/lawnberry-cert-renewal.service" "$SYSTEMD_DIR/"
cp "$SCRIPT_DIR/lawnberry-cert-renewal.timer" "$SYSTEMD_DIR/"
cp "$SCRIPT_DIR/lawnberry-backup.service" "$SYSTEMD_DIR/"
cp "$SCRIPT_DIR/lawnberry-backup.timer" "$SYSTEMD_DIR/"
# NOT installed (owner rule, 2026-11-08): halow-link-watch.{service,timer} and
# scripts/halow_link_watch.sh, whose last step warm-reboots the Pi 5, and 10-watchdog.conf, which
# arms the hardware watchdog (/dev/watchdog). A HaLow board is recovered by a cold power cycle only.
# The files stay in the repo; install them by hand only if that rule changes.
# HaLow routing: replies from the HaLow lease stay on HaLow; a dead WiFi moves behind HaLow; a
# station associated without a lease restarts DHCP (halow_dhcp_kick.sh, run by halow-lan-routes).
cp "$SCRIPT_DIR/halow-lan-routes.service" "$SYSTEMD_DIR/"
cp "$SCRIPT_DIR/halow-lan-routes.timer" "$SYSTEMD_DIR/"
cp "$SCRIPT_DIR/halow-failover.service" "$SYSTEMD_DIR/"
cp "$SCRIPT_DIR/halow-txcap.service" "$SYSTEMD_DIR/"
install -m 755 "$SCRIPT_DIR/../scripts/halow_lan_routes.sh" /usr/local/sbin/halow-lan-routes.sh
install -m 755 "$SCRIPT_DIR/../scripts/halow_txcap.sh" /usr/local/sbin/halow-txcap.sh
install -m 755 "$SCRIPT_DIR/../scripts/halow_dhcp_kick.sh" /usr/local/sbin/halow-dhcp-kick.sh
install -m 755 "$SCRIPT_DIR/../scripts/halow_station_check.sh" /usr/local/sbin/halow-station-check.sh
install -m 755 "$SCRIPT_DIR/../scripts/halow_wifi_failover.sh" /usr/local/sbin/halow-wifi-failover.sh

# Set correct permissions
chmod 644 "$SYSTEMD_DIR/lawnberry-"*.service
chmod 644 "$SYSTEMD_DIR/lawnberry-"*.timer
chown root:root "$SYSTEMD_DIR/lawnberry-"*.service
chown root:root "$SYSTEMD_DIR/lawnberry-"*.timer
chmod 644 "$SYSTEMD_DIR/halow-lan-routes."{service,timer} "$SYSTEMD_DIR/halow-failover.service"
chown root:root "$SYSTEMD_DIR/halow-lan-routes."{service,timer} "$SYSTEMD_DIR/halow-failover.service"

# Reload systemd daemon
echo "Reloading systemd daemon..."
systemctl daemon-reload

# Enable services (but don't start yet)
echo "Enabling LawnBerry Pi services..."
systemctl enable lawnberry-database.service
systemctl enable lawnberry-backend.service
systemctl enable lawnberry-sensors.service
systemctl enable lawnberry-health.service
systemctl enable lawnberry-frontend.service
systemctl enable lawnberry-camera.service
systemctl enable lawnberry-remote-access.service
systemctl enable lawnberry-cert-renewal.service
systemctl enable lawnberry-cert-renewal.timer
systemctl enable lawnberry-backup.service
systemctl enable lawnberry-backup.timer
systemctl enable halow-lan-routes.timer
systemctl enable halow-failover.service
systemctl enable halow-txcap.service

# If legacy ACME units exist, explicitly disable them to avoid conflicts
if systemctl list-unit-files | grep -q '^lawnberry-acme-renew.timer'; then
   systemctl disable --now lawnberry-acme-renew.timer || true
fi
if systemctl list-unit-files | grep -q '^lawnberry-acme-renew.service'; then
   systemctl disable --now lawnberry-acme-renew.service || true
fi

echo ""
echo "LawnBerry Pi v2 services installed and enabled!"
echo ""
echo "To start all services:"
echo "  sudo systemctl start lawnberry-database"
echo "  sudo systemctl start lawnberry-backend"
echo "  sudo systemctl start lawnberry-sensors"
echo "  sudo systemctl start lawnberry-health"
echo "  sudo systemctl start lawnberry-frontend"
echo "  sudo systemctl start lawnberry-camera"
echo "  sudo systemctl start lawnberry-remote-access"
echo "  sudo systemctl start lawnberry-cert-renewal.timer"
echo "  sudo systemctl start lawnberry-backup.timer"
echo ""
echo "To check service status:"
echo "  sudo systemctl status lawnberry-backend"
echo "  sudo systemctl status lawnberry-camera"
echo "  sudo systemctl status lawnberry-remote-access"
echo ""
echo "To view logs:"
echo "  sudo journalctl -u lawnberry-backend -f"
echo "  sudo journalctl -u lawnberry-frontend -f"
echo "  sudo journalctl -u lawnberry-camera -f"
echo "  sudo journalctl -u lawnberry-remote-access -f"
echo "  sudo journalctl -u lawnberry-backup -f"
echo ""
echo "Services will automatically start on boot."