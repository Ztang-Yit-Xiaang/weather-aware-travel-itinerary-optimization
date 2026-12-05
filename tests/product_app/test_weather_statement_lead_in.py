"""A leading weather statement is background, not a second edit.

Found on the live public trial 2026-12-04: "Day 5 has heavy rain, replace Bixby Creek Bridge with
something safer nearby" was refused as a combined request ("contains replace and additional details").
"""

from __future__ import annotations

import pytest
from test_copilot_followups import _conversation, client  # noqa: F401

from itinerary_system.product_app.copilot import request_edit_text

REPLACEMENT_QUESTION = "Which nearby place should replace Bixby Creek Bridge Viewpoint"


@pytest.mark.parametrize(
    "message",
    [
        "Day 5 has heavy rain, replace Bixby Creek Bridge with something safer nearby",
        "Day 5 has heavy rain, replace Bixby Creek Bridge",
        "It will rain on day 5, swap Bixby Creek Bridge for something safer",
        "Day 5 is rainy, replace Bixby Creek Bridge with something safer",
        "Day 5 has heavy rain, can you replace it with something safer?",
    ],
)
def test_weather_lead_in_reaches_the_replacement_question(client, message):  # noqa: F811 (pytest fixture)
    [turn] = _conversation(client, [message])
    assert turn["state"] == "clarification_required"
    assert turn["assistant_message"].startswith(REPLACEMENT_QUESTION), turn["assistant_message"]


def test_weather_lead_in_with_a_delegated_choice_is_proposed(client):  # noqa: F811 (pytest fixture)
    [turn] = _conversation(client, ["Heavy rain on day 5. Replace Bixby Creek Bridge with something nearby"])
    assert turn["state"] == "proposal_ready", turn["assistant_message"]
    assert turn["intents"][0]["target_stop_id"] == "bixby_creek_bridge_viewpoint"


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Day 5 has heavy rain, replace it with something safer", "replace it with something safer on day 5"),
        ("Day 5 has heavy rain, replace it on day 5.", "replace it on day 5."),
        # A weather statement alone, or with no edit after it, is left for the normal interpreter.
        ("Day 5 has heavy rain.", "Day 5 has heavy rain."),
        # A clause that is an edit is never treated as background.
        ("Move Stearns Wharf to day 7, replace Bixby", "Move Stearns Wharf to day 7, replace Bixby"),
    ],
)
def test_only_a_leading_weather_statement_is_dropped(message, expected):
    assert request_edit_text(message) == expected
