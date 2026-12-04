"""Server-side redaction of log lines before they are shown to a client.

``redact_text`` returns the text with secrets replaced by ``[redacted]`` and the number of
replacements. It reuses ``core.logging.DEFAULT_REDACTION_PATTERNS`` (the PrivacyFilter's own
patterns) and adds the forms the filter does not cover: JSON ``"key": "value"``, a wider key
list, ``Bearer`` tokens, credentials in URLs, ``Authorization: Basic`` on NTRIP request lines
and long blobs that follow a secret key.

This is a best-effort filter on text, not a guarantee: a secret that is not next to one of
these key names is not recognised. A bare ``ntrip`` is not a key (only ntrip_pass, ntrip_user
and the like), so ``ntrip: connected`` is left alone.
"""

from __future__ import annotations

import re

from .logging import DEFAULT_REDACTION_PATTERNS

REDACTED = "[redacted]"
MAX_INPUT_CHARS = 10_000  # longer text is cut first: the regexes stay linear on huge lines

_KEYS = (
    r"(?:password|passwd|secret|token|api[_-]?key|authorization|bearer|cookie"
    r"|ntrip[_-]?(?:pass|password|user|username))"
)
# A key may carry a prefix or suffix (access_token, NTRIP_PASSWORD, x-api-key).
_KEY = rf"[\w.-]{{0,40}}?{_KEYS}[\w.-]{{0,40}}"

# key = value | key: value | "key": "value". The value is a quoted string, a Basic/Bearer/
# Digest scheme plus token, or one run of characters that are not separators.
_KEY_VALUE = re.compile(
    rf"""(?P<key>(?P<kq>["']?){_KEY}(?P=kq)\s*[:=]\s*)
         (?P<val>"(?:[^"\\]|\\.)*"|'[^']*'
           |(?:(?:Basic|Bearer|Digest)\s+)?[^\s,;&}}\]"'\\]+)""",
    re.IGNORECASE | re.VERBOSE,
)
# `token 0123...`: a key, whitespace only, then a blob of 32+ hex/base64 characters.
_KEY_BLOB = re.compile(rf"(?P<key>{_KEY}\s+)(?P<val>[A-Za-z0-9+/=_-]{{32,}})", re.IGNORECASE)
# Bearer <token> anywhere (a header written without its key, as in a request dump).
_BEARER = re.compile(r"(?P<key>\bBearer\s+)(?P<val>[A-Za-z0-9._~+/=-]{8,})", re.IGNORECASE)
# scheme://user:password@host -> scheme://***@host
_URL_CREDS = re.compile(r"(?P<scheme>\b[a-z][a-z0-9+.-]*://)[^\s/@:]+:[^\s/@]*@", re.IGNORECASE)


def _already(value: str) -> bool:
    """True when ``value`` already holds a redaction marker."""
    return "[redacted" in value.lower() or "***" in value


def redact_text(text: str) -> tuple[str, int]:
    """(redacted text, number of replacements)."""
    text = text[:MAX_INPUT_CHARS]
    count = 0

    def url(m: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return f"{m.group('scheme')}***@"

    def keyed(m: re.Match[str]) -> str:
        nonlocal count
        val = m.group("val")
        if _already(val):
            return m.group(0)
        count += 1
        quote = val[0] if val[0] in "\"'" else ""
        return f"{m.group('key')}{quote}{REDACTED}{quote}"

    def privacy_filter(m: re.Match[str]) -> str:
        nonlocal count
        head = m.group(1)
        if _already(m.string[m.end(1) : m.end()]):
            return m.group(0)
        count += 1
        return head + (" " if head[-1].isalnum() else "") + REDACTED

    text = _URL_CREDS.sub(url, text)
    for pattern in DEFAULT_REDACTION_PATTERNS:  # the PrivacyFilter's own patterns
        text = pattern.sub(privacy_filter, text)
    text = _KEY_VALUE.sub(keyed, text)
    text = _KEY_BLOB.sub(keyed, text)
    text = _BEARER.sub(keyed, text)
    return text, count


# --- Structured settings: secrets never leave the backend -----------------------------------

# A dict key with one of these in its name holds a secret. A bare ``key`` is not one
# (``/settings/schema`` rows have a ``key`` field), and neither is a user name.
_SECRET_NAME = re.compile(
    r"password|passwd|passphrase|secret|token|api[_-]?key|private[_-]?key|auth[_-]?key"
    r"|credential|psk",
    re.IGNORECASE,
)
HINT_MIN_LENGTH = 12  # a shorter secret gets no hint: its last 4 characters are too much of it
HINT_PREFIX = "…"


def is_secret_name(name: object) -> bool:
    """True when a settings key with this name holds a secret."""
    return isinstance(name, str) and bool(_SECRET_NAME.search(name))


def _mask(value: object) -> dict[str, object]:
    hint = None
    if isinstance(value, str) and len(value) >= HINT_MIN_LENGTH:
        hint = HINT_PREFIX + value[-4:]
    return {"configured": value not in (None, "", {}, []), "hint": hint}


def mask_secrets(data: object) -> object:
    """A copy of ``data`` in which every secret is ``{"configured": bool, "hint": str | None}``.

    The value itself is never returned; ``hint`` is the last 4 characters of a secret of at
    least ``HINT_MIN_LENGTH`` characters.
    """
    if isinstance(data, dict):
        return {k: _mask(v) if is_secret_name(k) else mask_secrets(v) for k, v in data.items()}
    if isinstance(data, list):
        return [mask_secrets(item) for item in data]
    return data


def _keeps_stored(value: object) -> bool:
    """A written secret that means "keep the stored one": omitted, empty, or the mask itself."""
    if value is None:
        return True
    if isinstance(value, str):
        text = value.strip()
        return not text or text.startswith(HINT_PREFIX) or not text.strip("*•")
    return isinstance(value, dict) and "configured" in value and value.get("clear") is not True


def keep_secrets(stored: object, incoming: dict) -> dict:
    """``incoming`` with every secret that was omitted, empty or masked taken from ``stored``.

    So a client can save the other fields of a group (or send back what GET returned) without
    wiping a secret. A new value replaces the stored one; ``{"clear": true}`` removes it.
    Secrets inside lists are not tracked: none of the settings stores holds one.
    """
    old = stored if isinstance(stored, dict) else {}
    out: dict = {}
    for key, value in incoming.items():
        if not is_secret_name(key):
            out[key] = keep_secrets(old.get(key), value) if isinstance(value, dict) else value
        elif isinstance(value, dict) and value.get("clear") is True:
            out[key] = None
        elif _keeps_stored(value):
            out[key] = old.get(key)
        else:
            out[key] = value
    for key, value in old.items():
        if key not in out and is_secret_name(key):
            out[key] = value  # omitted: a resent parent object must not drop it
    return out


__all__ = [
    "HINT_MIN_LENGTH",
    "MAX_INPUT_CHARS",
    "REDACTED",
    "is_secret_name",
    "keep_secrets",
    "mask_secrets",
    "redact_text",
]
