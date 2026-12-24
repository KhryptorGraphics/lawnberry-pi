"""The SDG run's class filter and distance window.

These decide whether a targeted run renders the classes it was asked for. The failure they
exist to prevent is silent: an unknown name in the filter would otherwise leave a run with
nothing to spawn, finishing with an empty manifest and a zero exit status.
"""

from __future__ import annotations

import pytest

from workshop.sdg_target import distance_limits, select_classes

KNOWN = ["bed", "edging", "hose", "sprinkler_head", "stump", "trash", "water"]


def test_no_filter_offers_every_known_class():
    assert select_classes(KNOWN, None) == sorted(KNOWN)
    assert select_classes(KNOWN, "") == sorted(KNOWN)


def test_a_filter_narrows_to_exactly_the_names_asked_for():
    assert select_classes(KNOWN, "trash,stump") == ["stump", "trash"]
    assert select_classes(KNOWN, " trash , stump ") == ["stump", "trash"]


def test_a_repeated_name_is_not_spawned_twice():
    assert select_classes(KNOWN, "trash,trash") == ["trash"]


def test_an_unknown_name_is_refused_with_the_known_set():
    with pytest.raises(ValueError) as raised:
        select_classes(KNOWN, "trash,stumps")
    message = str(raised.value)
    assert "stumps" in message
    assert "stump" in message, "the message must list the known classes"


def test_the_distance_window_is_refused_when_it_cannot_be_sampled():
    assert distance_limits(0.8, 6.0) == (0.8, 6.0)
    assert distance_limits(2, 2) == (2.0, 2.0)
    with pytest.raises(ValueError, match="below the minimum"):
        distance_limits(6.0, 0.8)
    with pytest.raises(ValueError, match="positive"):
        distance_limits(0.0, 6.0)
