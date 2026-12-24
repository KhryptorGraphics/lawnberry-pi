# Remote Access Setup Guide

> **With authentication off, which is the deployed state, whoever reaches the tunnel's address
> controls the mower.** Turn it on first; reading stays open even then
> ([`authentication-config.md`](authentication-config.md#what-the-switch-does-not-protect)). Never
> expose unprotected endpoints: put an access policy in front of a tunnel (for example Cloudflare
> Access) before you enable it.

## Table of Contents

1. [Overview](#overview)
2. [Cloudflare Tunnel Setup](#cloudflare-tunnel-setup)
3. [ngrok Setup](#ngrok-setup)
4. [Custom tunnel command](#custom-tunnel-command)
5. [Custom domain and certificates](#custom-domain-and-certificates)
6. [Troubleshooting](#troubleshooting)

## Overview

`lawnberry-remote-access` (installed by `systemd/install_services.sh`) reads
`config/remote_access.json` every 10 s and starts or stops the tunnel. `provider` is `disabled`
(as shipped, and on the deployed Pi), `cloudflare`, `ngrok` or `custom`; a tunnel starts when
`enabled` is true and the provider is not `disabled`.

The Settings page's Remote Access tab only stores a choice: it starts and stops nothing. The state is
in `data/remote_access_status.json`, the log in `sudo journalctl -u lawnberry-remote-access`.
`config/remote_access.json` is tracked in git: a deploy overwrites your changes, and a token in it
must never be committed.

Tell the backend and UI server which address the tunnel agent connects from
([forwarders](authentication-config.md#forwarders-tunnels-and-client-addresses)).

## Cloudflare Tunnel Setup

```bash
curl -L --output cloudflared.deb https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-arm64.deb
sudo dpkg -i cloudflared.deb
cloudflared tunnel login
cloudflared tunnel create lawnberry
cloudflared tunnel route dns lawnberry mower.example.com
```

`~/.cloudflared/config.yml` of the user the service runs as:

```yaml
tunnel: lawnberry
credentials-file: /home/<user>/.cloudflared/<tunnel-id>.json
ingress:
  - hostname: mower.example.com
    service: http://localhost:3000
  - service: http_status:404
```

One hostname is enough: the UI server on port 3000 passes `/api` and the WebSockets to the backend.
Check the file with `cloudflared tunnel ingress validate`.

To let the LawnBerry service run it, set in `config/remote_access.json`:

```json
{"provider": "cloudflare", "enabled": true,
 "cloudflare": {"tunnel_name": "lawnberry", "hostname": "mower.example.com"}}
```

The service asks cloudflared's `/ready` on `127.0.0.1:53123` and restarts the tunnel when no
connection to Cloudflare is registered three checks in a row. To let cloudflared run itself
instead, leave the provider `disabled`:

```bash
sudo cloudflared --config /home/<user>/.cloudflared/config.yml service install
```

In the Cloudflare dashboard, add a self-hosted Access application for the hostname with a policy
that allows only you.

## ngrok Setup

The service writes `data/ngrok/lawnberry.yml` and starts one tunnel, to port 3000; the API is
reached through it and is not published by itself. Install ngrok as ngrok describes, then set in
`config/remote_access.json` `"provider": "ngrok"`,
`"enabled": true` and `"ngrok": {"authtoken": "your-ngrok-authtoken"}`.

An authtoken is also a fallback: if another provider fails to start and one is set, the service
starts ngrok instead.

## Custom tunnel command

`"provider": "custom"` with `"custom": {"command": "...", "env": {}}` runs the command with
`bash -lc`. It inherits only basic variables (`PATH`, `HOME`, the locale, proxy settings) and
`TUNNEL_*`/`NGROK_*`, none of the backend's secrets; anything else it needs goes in `env`.

## Custom domain and certificates

`sudo bash scripts/setup_https.sh` puts nginx with a self-signed certificate in front of the mower;
[`lets-encrypt.md`](lets-encrypt.md) swaps in a real one and covers renewal. Reaching it from outside
means forwarding ports 80 and 443 on your router to the Pi, which the warning at the top applies to.

## Troubleshooting

```bash
sudo systemctl status lawnberry-remote-access lawnberry-frontend lawnberry-backend
cat /apps/lawnberry-pi/data/remote_access_status.json
curl -I http://localhost:3000/
curl http://localhost:8081/health
cloudflared tunnel info lawnberry
getent hosts mower.example.com
```

- **502 from the tunnel:** the UI server or the backend is down (the two `curl` checks).
- **The hostname does not resolve:** the DNS record is missing; run `cloudflared tunnel route dns`
  again.
- **ngrok does not start:** the status file says why (no `ngrok` binary, no authtoken, or a config
  directory it cannot write).
