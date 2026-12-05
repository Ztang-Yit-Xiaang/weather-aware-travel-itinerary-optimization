"""Regressions for the 2026-12-01 repository audit (BUG-01 to BUG-06).

Each test reproduces a silent logical error the audit found: a part that passed
its own tests but let the whole system accept a wrong result or refuse a valid one.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from test_evaluated_stop_duration import _append, _client, _duration  # noqa: E402
from test_unstick_and_parser_gap import _context  # noqa: E402
from test_unstick_and_parser_gap import _duration as _duration_intent  # noqa: E402

from itinerary_system.product_app.copilot_fidelity import _times, faithful_to_message  # noqa: E402
from itinerary_system.product_app.copilot_place_translation import (  # noqa: E402
    PlaceMentionSchemaV1,
    PlaceTranslationSchemaV1,
    _only_a_name,
    apply_place_mentions,
)
from itinerary_system.product_app.draft_compiler import FrozenDraftCompiler  # noqa: E402
from itinerary_system.repair.progressive import _evaluation_eligible  # noqa: E402

LOCK_S = {"type": "lock_stop", "target_stop_id": "sequoia"}


def _move(stop_id: str, day: int) -> dict:
    return {"type": "move_day", "target_stop_id": stop_id, "destination_day": day}


def _window(stop_id: str, start: str, end: str) -> dict:
    return {
        "type": "set_stop_time_window",
        "target_stop_id": stop_id,
        "parameters": {"earliest_arrival": start, "latest_departure": end},
    }


# BUG-01: one eligibility contract, bound to the evaluated child.


def test_one_eligibility_contract_for_repair_acceptance() -> None:
    child = SimpleNamespace(plan_id="plan_child", content_hash="h" * 64)
    passed = {"comparison_eligibility": "eligible", "evaluation_status": "PASSED", "plan_id": "plan_child"}
    assert _evaluation_eligible(passed, child)
    assert _evaluation_eligible({**passed, "evaluation_status": "PASSED_WITH_WARNINGS"}, child)
    assert _evaluation_eligible({"eligible": True}, child)
    # The synthetic benchmark adapter: modeled-feasible for repair, never comparable in published
    # results. Its explicit verdict decides, unless it lists failures.
    synthetic = {"eligible": True, "comparison_eligibility": "ineligible", "evaluation_status": "SYNTHETIC_MODEL_ONLY"}
    assert _evaluation_eligible(synthetic, child)
    for rejected in (
        # The audit's record: the explicit verdict and the comparison say no, the status says PASSED.
        {"eligible": False, "comparison_eligibility": "ineligible", "evaluation_status": "PASSED"},
        {**passed, "eligible": False},
        # Without an explicit verdict, any negative status wins over a positive one.
        {**passed, "comparison_eligibility": "ineligible"},
        {**passed, "status": "failed"},
        # Listed failures override every positive field, the explicit verdict included.
        {**passed, "failures": [{"code": "weather_infeasible"}]},
        {**synthetic, "modeled_failures": [{"code": "weather_infeasible"}]},
    ):
        assert not _evaluation_eligible(rejected, child), rejected


def test_a_certificate_for_another_plan_or_version_is_not_accepted() -> None:
    child = SimpleNamespace(plan_id="plan_child", content_hash="h" * 64)
    passed = {"comparison_eligibility": "eligible", "evaluation_status": "PASSED"}
    assert not _evaluation_eligible({**passed, "plan_id": "plan_other"}, child)
    assert not _evaluation_eligible({**passed, "plan_id": "plan_child", "plan_content_hash": "x" * 64}, child)
    assert _evaluation_eligible({**passed, "plan_id": "plan_child", "plan_content_hash": "h" * 64}, child)


# BUG-02: reorder rows in a combined draft are final positions, placed together.


def test_combined_reorder_rows_are_placed_together(monkeypatch, tmp_path: Path) -> None:
    calls: list[tuple[str, ...]] = []
    original = FrozenDraftCompiler._compile_stop_sequence

    def recording(self, operations):
        calls.append(tuple(row["target"] for row in operations))
        return original(self, operations)

    monkeypatch.setattr(FrozenDraftCompiler, "_compile_stop_sequence", recording)
    with _client(tmp_path / "combined_order") as client:
        created = client.post("/api/sessions", json={}).json()
        session_id = created["session"]["session_id"]
        headers = {"X-Session-Token": created["mutation_token"]}
        assert _append(client, session_id, headers, revision=0, duration=_duration()).status_code == 200
        for revision, (target, index) in enumerate(
            (("sequoia_national_park", 1), ("kings_canyon_national_park", 0)), start=1
        ):
            response = client.post(
                f"/api/sessions/{session_id}/draft/operations",
                headers=headers,
                json={
                    "expected_revision": revision,
                    "type": "set_stop_order",
                    "target": target,
                    "parameters": {"day": 4, "sequence_index": index},
                    "source": "typed_stop_editor",
                    "evidence_refs": [],
                },
            )
            assert response.status_code == 200, response.json()
        calls.clear()
        preview = client.post(f"/api/sessions/{session_id}/preview", headers=headers, json={"expected_revision": 3})
    assert preview.status_code == 200, preview.json()
    proposal = preview.json()["proposal"]
    assert proposal["execution_mode"] == "atomic_combined_independent_evaluation"
    # Every call gets every row: placing rows one at a time can push an earlier row out of its
    # position ("B 2nd, A 3rd" on A, B, C) and refuse a valid order. (The preview compiles twice.)
    assert calls and set(calls) == {("sequoia_national_park", "kings_canyon_national_park")}
    child = proposal["runtime_execution"]["child_plan"]
    day4 = next(day for day in child["ordered_days"] if day["day"] == 4)
    assert day4["stop_ids"][:2] == ["kings_canyon_national_park", "sequoia_national_park"]


# BUG-03: an answer that drops a requested action is not a restatement.


@pytest.mark.parametrize(
    "message,intents,expected",
    [
        ("Lock Sequoia National Park and make its visit 90 minutes.", [_duration_intent("sequoia", 90)], False),
        (
            "Lock Sequoia National Park and make its visit 90 minutes.",
            [LOCK_S, _duration_intent("sequoia", 90)],
            True,
        ),
        ("Move Sequoia to day 6 and lock it.", [_move("sequoia", 6)], False),
        ("Move Sequoia to day 6 and lock it.", [_move("sequoia", 6), LOCK_S], True),
        ("Lock Sequoia and make Sequoia 90 minutes.", [_duration_intent("sequoia", 90)], False),
    ],
)
def test_every_requested_action_gets_an_edit(message: str, intents: list, expected: bool) -> None:
    assert faithful_to_message(_context(), message, intents) is expected


# BUG-04: a place span names a place only.


def test_a_place_span_cannot_swallow_an_action_a_negation_or_a_value() -> None:
    for name in ("國王峽谷", "金門大橋", "十七英里路", "半月灣", "聖地牙哥動物園", "漁人碼頭"):
        assert _only_a_name(name), name
    for span in ("國王峽谷停留九十分鐘", "不要動國王峽谷", "第六天的國王峽谷", "國王峽谷和紅杉", "國王峽谷，紅杉"):
        assert not _only_a_name(span), span

    def mention(text: str) -> PlaceTranslationSchemaV1:
        return PlaceTranslationSchemaV1(mentions=[PlaceMentionSchemaV1(text=text, place_id="kings_canyon")])

    message = "把紅杉移到第六天，不要動國王峽谷"
    assert apply_place_mentions(_context(), message, mention("不要動國王峽谷")) == message
    assert apply_place_mentions(_context(), message, mention("國王峽谷")).endswith("不要動 Kings Canyon National Park")
    assert apply_place_mentions(_context(), "國王峽谷停留九十分鐘", mention("國王峽谷停留九十分鐘")) == (
        "國王峽谷停留九十分鐘"
    )


# BUG-05: each clock time is read once.


@pytest.mark.parametrize(
    "text,expected",
    [
        ("from 2:30 pm to 4:30 pm", {"14:30", "16:30"}),
        ("2 to 4:30 pm", {"14:00", "16:30"}),
        ("from 9:30 am to 2 pm", {"09:30", "14:00"}),
        ("12 am to 12:30 pm", {"00:00", "12:30"}),
        ("12 pm", {"12:00"}),
        ("from 14:00 to 16:00", {"14:00", "16:00"}),
        ("9:00am-11:00am", {"09:00", "11:00"}),
    ],
)
def test_clock_times_are_read_once(text: str, expected: set[str]) -> None:
    assert _times(text) == expected


def test_a_correct_pm_window_is_accepted() -> None:
    message = "Visit Sequoia National Park from 2:30 pm to 4:30 pm."
    assert faithful_to_message(_context(), message, [_window("sequoia", "14:30", "16:30")])
    assert not faithful_to_message(_context(), message, [_window("sequoia", "02:30", "04:30")])


# BUG-06: a Chinese place in a message that also names an English place.


def test_an_untranslated_chinese_place_does_not_borrow_the_english_one() -> None:
    message = "把 Sequoia 移到第六天，然后在國王峽谷停留九十分鐘"
    wrong = [_move("sequoia", 6), _duration_intent("sequoia", 90)]
    assert not faithful_to_message(_context(), message, wrong)
    translated = "把 Sequoia 移到第六天，然后在 Kings Canyon National Park 停留九十分鐘"
    assert faithful_to_message(_context(), translated, [_move("sequoia", 6), _duration_intent("kings_canyon", 90)])
    assert not faithful_to_message(_context(), translated, wrong)
    # A clause with no place and no locative still refers back to the stop before it.
    assert faithful_to_message(_context(), "把 Sequoia 移到第六天，然后停留九十分鐘", wrong)


class _MixedClient:
    """Place translation first, then the interpretation of the translated message."""

    def __init__(self) -> None:
        self.responses = self
        self.calls: list[dict] = []

    async def parse(self, **kwargs):
        from itinerary_system.product_app.openai_copilot import OpenAIInterpretationSchemaV2

        self.calls.append(kwargs)
        if kwargs["text_format"] is PlaceTranslationSchemaV1:
            return SimpleNamespace(
                output=[],
                output_parsed=PlaceTranslationSchemaV1(
                    mentions=[PlaceMentionSchemaV1(text="國王峽谷", place_id="kings_canyon")]
                ),
            )
        assert "Kings Canyon National Park" in kwargs["input"]
        return SimpleNamespace(
            output=[],
            output_parsed=OpenAIInterpretationSchemaV2(
                schema_version="copilot-interpretation-v2",
                state="proposal_ready",
                assistant_message="x",
                intents=[_duration_intent("sequoia", 60), _duration_intent("kings_canyon", 90)],
            ),
        )


def test_a_mixed_language_message_gets_its_chinese_place_translated() -> None:
    from itinerary_system.product_app.openai_copilot import OpenAICopilotAdapter

    client = _MixedClient()
    adapter = OpenAICopilotAdapter(model="fake-model", api_key="unused", client=client)
    result = asyncio.run(
        adapter.interpret(context=_context(), history=(), message="Sequoia 停留六十分鐘，然后在國王峽谷停留九十分鐘")
    )
    # The Chinese place was translated even though Sequoia is named in English, and the provider's
    # answer passed the fidelity check: this test context does not enable two durations together,
    # so the result is "unsupported", not the local "please restate" question.
    assert len(client.calls) == 2 and client.calls[0]["text_format"] is PlaceTranslationSchemaV1
    assert result.state == "unsupported"


@pytest.mark.parametrize(
    "message,expected",
    [
        ("請把 Bixby Creek Bridge 換成 Pfeiffer Big Sur State Park，並刪除 Yosemite National Park。", False),
        ("把 Griffith Observatory 的停留时间设为 90 分钟。", False),
        ("把 Kings Canyon move to Day 6，排在 Sequoia 後面。", False),
        ("把 Sequoia 移到第六天，然后在國王峽谷停留九十分鐘", True),
        ("把 Sequoia 移到第六天，國王峽谷停留九十分鐘", True),
    ],
)
def test_translation_is_called_only_when_chinese_may_name_a_place(message: str, expected: bool) -> None:
    from itinerary_system.product_app.copilot_place_translation import has_unnamed_chinese

    assert has_unnamed_chinese(message) is expected
