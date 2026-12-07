"""Wi-Fi HaLow (802.11ah, S1G) US channel plan as the Morse Micro driver exposes it.

The driver has no S1G userspace API: each S1G channel appears as a 5 GHz alias channel
(dot11ah/s1g_channels_rules.c, US map), so wpa_supplicant and iw speak alias MHz
(5000 + 5 x alias). `morse_cli channel` reports the real operating frequency and width.
Ported from gps-admin's s1g.py.
"""

from __future__ import annotations

_PLAN = (
    # (first S1G channel, channel step, first MHz, MHz step, width MHz, aliases)
    (
        1,
        2,
        902.5,
        1,
        1,
        (132, 136, 36, 40, 44, 48, 52, 56, 60, 64, 100, 104, 108, 112, 116, 120, 124, 128, 149)
        + (153, 157, 161, 165, 169, 173, 177),
    ),
    (2, 4, 903, 2, 2, (134, 38, 46, 54, 62, 102, 110, 118, 126, 151, 159, 167, 175)),
    (8, 8, 906, 4, 4, (42, 58, 106, 122, 155, 171)),
    (12, 16, 908, 8, 8, (50, 114, 163)),
)

# S1G channel -> (centre MHz, width MHz, 5 GHz alias channel)
CHANNELS: dict[int, tuple[float, int, int]] = {
    first + step * i: (mhz + mhz_step * i, bw, alias)
    for first, step, mhz, mhz_step, bw, aliases in _PLAN
    for i, alias in enumerate(aliases)
}
_BY_ALIAS = {alias: channel for channel, (_, _, alias) in CHANNELS.items()}
VHT_OPERATION = 192  # element ID


def _entry(channel: int) -> dict:
    centre, bw, alias = CHANNELS[channel]
    return {"channel": channel, "mhz": centre, "bw_mhz": bw, "alias_mhz": 5000 + 5 * alias}


def from_alias_mhz(mhz) -> dict | None:
    """The S1G channel behind a 5 GHz alias frequency the kernel reports, or None."""
    if not mhz:
        return None
    channel = _BY_ALIAS.get(round((float(mhz) - 5000) / 5))
    return None if channel is None else _entry(channel)


def from_operating(mhz, bw_mhz) -> dict | None:
    """The S1G channel with this centre frequency and width (from `morse_cli channel`)."""
    if mhz is None or bw_mhz is None:
        return None
    for channel, (centre, bw, _) in CHANNELS.items():
        if bw == bw_mhz and abs(centre - float(mhz)) < 0.01:
            return _entry(channel)
    return None


def operating_channel(ies: bytes) -> dict | None:
    """The S1G channel an AP operates on, from its scan IEs. Scan results carry only the
    1 MHz primary; the morse driver builds a VHT operation element whose first centre
    index is the alias of the operating channel at every width (dot11ah/rx_s1g_to_11n.c)."""
    offset = 0
    while offset + 2 <= len(ies):
        eid, length = ies[offset], ies[offset + 1]
        body = ies[offset + 2 : offset + 2 + length]
        if eid == VHT_OPERATION and len(body) >= 2:
            return from_alias_mhz(5000 + 5 * body[1])
        offset += 2 + length
    return None
