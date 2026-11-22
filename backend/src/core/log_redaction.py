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


__all__ = ["MAX_INPUT_CHARS", "REDACTED", "redact_text"]
