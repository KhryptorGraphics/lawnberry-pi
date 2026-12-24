# Authentication Configuration Guide

> **⚠️ Authentication is currently DISABLED on the deployed unit.**
>
> `systemd/lawnberry-backend.service` ships `OPERATOR_AUTH_REQUIRED=0`. This is
> a deliberate choice for a LAN-only, single-operator deployment with no
> internet exposure. Login, operator-auth-gated writes, and the manual-control
> unlock step are all bypassed. Everything below describes the system as it behaves
> when auth is switched back on.
>
> **To re-enable:** set a credential, then `OPERATOR_AUTH_REQUIRED=1` in
> `/apps/lawnberry-pi/.env` (it overrides the unit) and restart the backend
> ([Turning authentication on](#turning-authentication-on)). Do this before exposing
> the unit beyond a trusted LAN;
> [What the switch does not protect](#what-the-switch-does-not-protect) lists what stays
> open.
>
> Only `0`, `false`, `no` or `off` turn it off; anything else, or no value, turns it on.

## Table of Contents

1. [Login](#login)
2. [What the switch does not protect](#what-the-switch-does-not-protect)
3. [Turning authentication on](#turning-authentication-on)
4. [Locked out](#locked-out)
5. [Secrets tool](#secrets-tool)
6. [Authentication level](#authentication-level)
7. [Forwarders, tunnels and client addresses](#forwarders-tunnels-and-client-addresses)

## Login

There is one operator credential, `LAWN_BERRY_OPERATOR_CREDENTIAL`. `POST /api/v2/auth/login`
(and the legacy `/api/v1/auth/login`) takes `{"credential": "..."}` or
`{"username": "admin", "password": "..."}`; `admin`/`admin` and other usernames are rejected.

```bash
curl -X POST http://localhost:8081/api/v2/auth/login \
    -H 'Content-Type: application/json' \
    -d '{"credential":"your-operator-credential"}'
```

- With authentication on, an unset, weak (under 12 characters) or published default credential
  logs nobody in, and the login says so. The installer refuses the same ones then.
- In the dashboard: **Sign In** in the header. Every page still opens without it; writes answer
  401 and there is no live telemetry.
- A token lasts 8 hours. `POST /api/v2/auth/refresh` renews it, `/logout` ends it, and
  `GET /api/v2/auth/profile` says whose it is. Logout and expiry also close that login's
  WebSockets. Sessions are held in memory: a backend restart signs everyone out.
- Five wrong attempts from one address lock it out for 30 s (429), and ten attempts a minute is
  the limit (`AUTH_LOCKOUT_FAILURES`, `AUTH_LOCKOUT_SECONDS`, `AUTH_RATE_LIMIT_MAX_ATTEMPTS`,
  `AUTH_RATE_LIMIT_WINDOW`). Through the UI server the address is the browser's. Choose a long
  credential.
- The E-stop never needs a login. Releasing its latch does:

```bash
token=$(curl -s -X POST http://localhost:8081/api/v2/auth/login -H 'Content-Type: application/json' \
    -d '{"credential":"your-operator-credential"}' \
    | python3 -c 'import json,sys; print(json.load(sys.stdin)["access_token"])')
curl -X POST http://localhost:8081/api/v2/control/emergency_clear -H "Authorization: Bearer $token" \
    -H 'Content-Type: application/json' -d '{"confirmation": true}'
```

- With `SIM_MODE=1` any non-empty credential logs in on `/api/v2/auth/login`.

## What the switch does not protect

With `OPERATOR_AUTH_REQUIRED=1` a write needs the token (or a manual-unlock session, below), and
so do the telemetry and status WebSockets. These stay open:

- Reading. `GET` requests answer without a login: position, telemetry, camera frames, recordings
  and the backend's log among them.
- Stopping: E-stop (also nav mode `EMERGENCY_STOP`), stop-engine, revoke, mission pause and abort.
- The Thor's stereo results, which are signed with the link key.

The credential and token travel in plain HTTP (a WebSocket carries the token in its address), so
use HTTPS or a LAN you trust.

## Turning authentication on

On the Pi, in `/apps/lawnberry-pi`:

```bash
f=$(mktemp) && nano "$f"    # one line: the new credential, no quotes
python3 scripts/provision_env.py --env-file .env --credential-file "$f"; shred -u "$f"
```

This writes the credential (and, once, the token signing key) into `.env`, and refuses a weak or
default one (exit 3, nothing written). Then add the line `OPERATOR_AUTH_REQUIRED=1` to `.env` and
restart:

```bash
sudo systemctl restart lawnberry-backend
```

Do not restart while the mower is authorised, the blade is engaged or the engine is running, and
re-arm both controllers afterwards ([`runbooks/deploy.md`](runbooks/deploy.md), step 6).

A systemd drop-in can load another env file after `.env`, and what that file sets wins:
`sudo systemctl cat lawnberry-backend` shows it. The deployed Pi has one, for
`/etc/lawnberry/operator-auth.env`.

With authentication on, these send no token and are refused: the Pi panel's re-arm button,
`python -m backend.src.cli.safety_commands clear-estop`, `scripts/stop_time_bench.py` and
`scripts/test_websocket_load.py`. `scripts/teleop.py` takes `--token`.

## Locked out

SSH to the Pi is the way back in. There is no recovery password and no backup code.

- **429 "Too many authentication attempts":** wait 30 s.
- **401 "Login is disabled":** the credential is unset, weak or a published default; set one as
  above.
- **Forgotten credential:** set a new one as above and restart. If a file loaded after `.env` sets
  it, change it there, with `sudo`.
- **Or switch authentication off:** `OPERATOR_AUTH_REQUIRED=0` in `.env`, then restart.
- **401 on a save or a command** while signed in: the session ended (8 hours, or a restart). Sign
  in again.

Failed logins are in the journal: `sudo journalctl -u lawnberry-backend | grep auth`.

## Secrets tool

`backend.src.cli.secrets_cli` keeps keys in `config/secrets.json` (mode 0600, git-ignored). An
environment variable of the same name wins over the file.

```bash
cd /apps/lawnberry-pi
.venv/bin/python -m backend.src.cli.secrets_cli set THOR_LINK_KEY "$(openssl rand -hex 32)"
.venv/bin/python -m backend.src.cli.secrets_cli get THOR_LINK_KEY
.venv/bin/python -m backend.src.cli.secrets_cli rotate THOR_LINK_KEY "$(openssl rand -hex 32)"
.venv/bin/python -m backend.src.cli.secrets_cli validate
```

The backend reads `THOR_LINK_KEY` (the Thor needs the same one) and `API_KEY_SECRET` (only with
`API_KEY_REQUIRED=1`) from it. `validate` checks `JWT_SECRET`, which signs nothing, and creates it
if missing. The login credential and the token key are not read from this file: they live in `.env`.

## Authentication level

Settings > Security stores a level: password only, password + TOTP, Google, or Cloudflare tunnel.
It does not change how you sign in, which always takes the one credential. It only picks the default
method of the manual-unlock route (`POST /api/v2/control/manual-unlock`), which the dashboard does
not call. That route takes `MANUAL_CONTROL_PASSWORD` if set, else the operator credential, under
the same attempt limit and lockout, and gives a write session for 60 minutes that signing out does
not end. Cloudflare and Google unlocks answer 501, and so does TOTP, which nothing sets up.

## Forwarders, tunnels and client addresses

The request rate limits, the WebSocket limits and the login lockout count each client by its
address (`core/peer_address.py`). A forwarder's `X-Forwarded-For` is believed only if the
forwarder is listed, as `ADDRESS[/PREFIX][=SHAPE]`: `single` (the default) means it replaces the
header with one hop, `last` that it appends the address it saw. Nobody is trusted by default, and
one bad entry empties the whole list. List only a forwarder that sets the header itself (never
`ssh -R`, `socat` or `frp`).

| Setup | Connects from | Declaration |
| --- | --- | --- |
| UI server to backend (shipped) | `127.0.0.2` (`BACKEND_SOURCE_ADDRESS`) | backend `LAWN_BERRY_TRUSTED_PROXIES`: `127.0.0.2=single` |
| nginx on the Pi, `scripts/setup_https.sh` (shipped) | `127.0.0.3` (`proxy_bind`) | backend and UI server (`UI_TRUSTED_PROXIES`): `127.0.0.3=last` |
| cloudflared or ngrok on the Pi, to port 3000 | `127.0.0.1` | UI server: `UI_TRUSTED_PROXIES=127.0.0.3=last,127.0.0.1=last` |
| a tunnel straight to port 8081 | `127.0.0.1` | `.env`: `LAWN_BERRY_TRUSTED_PROXIES=127.0.0.2=single,127.0.0.3=last,127.0.0.1=last` |

Declare `127.0.0.1` only when the tunnel agent is the only thing that forwards outside traffic from
that address. The backend reads `.env`; for the UI server use a drop-in:

```bash
sudo systemctl edit lawnberry-frontend     # [Service] Environment=UI_TRUSTED_PROXIES=127.0.0.3=last,127.0.0.1=last
sudo systemctl restart lawnberry-frontend
```
