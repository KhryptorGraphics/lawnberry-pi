# Deploying a build to the Pi 5

**What it touches.** `/apps/lawnberry-pi` (a git checkout, the only copy of the code the
services run), the `lawnberry-backend` and `lawnberry-frontend` units, and the frontend's
built bundle. The config files under `config/` and the secrets in `.env` are **not** part of
the checkout and survive a deploy.

## The rule

Deploy a **tag**, not a branch. The tag names exactly the commit that passed CI; a branch
head moves under you while the service is restarting.

```bash
git -C /apps/lawnberry-pi remote -v          # must be the repository, not a copy
git -C /apps/lawnberry-pi fetch --tags origin
git -C /apps/lawnberry-pi log -1 --format='%h %s' origin/main
```

## Before the deploy: save whatever is local

The Pi has had local edits before (an auth fix carried by hand). Never let a deploy discard
something nobody can reconstruct:

```bash
cd /apps/lawnberry-pi && git diff > /tmp/pi-local-$(date +%Y%m%d).patch && wc -l /tmp/pi-local-*.patch
git status --short                            # untracked directories survive a checkout anyway
```

## Deploy

```bash
cd /apps/lawnberry-pi
git checkout -qf v3.0.0-rc1                    # or the sha, while a tag does not exist yet
sudo systemctl restart lawnberry-backend lawnberry-frontend
sleep 12
systemctl is-active lawnberry-backend lawnberry-frontend
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8081/health    # 200
curl -s http://127.0.0.1:8081/api/v2/sensors/imu/status | head -c 200   # source: real
```

`pip install -e .` is not needed for a pure-Python change: the install is editable. Run it
after a dependency change in `pyproject.toml`, and re-run `scripts/provision_env.py` only when
its own inputs changed.

## Undo

```bash
cd /apps/lawnberry-pi && git checkout -qf <the commit that was deployed before>
sudo systemctl restart lawnberry-backend lawnberry-frontend
```

A deploy that fails its health check is undone the same way; the unit's own logs
(`journalctl -u lawnberry-backend -n 50`) say why it did not come up.
