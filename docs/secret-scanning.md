# The secret scanner and its allow list

`scripts/check_no_secrets.py` reads the lines a change **adds** and fails on a credential-shaped
name (`password`, `passphrase`, `secret`, `token`, `apiKey`, `credential`, `psk`, …) with a
literal that looks chosen or generated. It runs in CI (`secret-scan.yml`) on every pull request,
against the **base branch's** copy of the scanner and of `spec/secret_scan_allow.txt`, so a change
cannot loosen the rule it is judged by. The commit hook of `scripts/install-hooks.sh` runs it on the
staged lines (`--staged`).

## When it is a real finding

Rotate the credential first: a pushed secret is compromised. Then remove it from the change — a
secret belongs in an environment file the unit reads (`EnvironmentFile=`), never in a source file.

## When it is a false positive

A platform value that happens to sit next to a credential-shaped name:

```text
panels/altapanel/altapanel/static/app.js:188: secret-assignment (literal sha256:636646ce0490; …)
```

Add `<path>:<the 12 hex characters>  # why it is excused` to `spec/secret_scan_allow.txt`. The
literal itself is never written there. The entry takes effect for the **next** pull requests, so
the pull request that needs it may have to wait for a small allow-list change to merge first, then
rebase.

## Fixtures

A test value the scanner would read as a credential is written as a placeholder it recognises: a
lower-case snake_case name (`bench_passphrase`), `example…`, `redacted…`, `your…`, or anything
shorter than eight characters. Prefer that to an allow entry: no review is needed for a fixture
that never looks like a secret.

## Rules on the allow list

- A line without a `# reason` fails `tests/unit/test_check_no_secrets.py`.
- A literal must never appear in the file, in a comment included — the scanner reads comments too.
- A malformed line stops the scan (exit 2): the scan fails closed.
