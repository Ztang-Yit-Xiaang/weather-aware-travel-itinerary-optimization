"""Regressions from the 2026-11-28 browser stress run: chat freezes, lockouts and over-strict local guards."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from itinerary_system.product_app import conversations as conversation_module
from itinerary_system.product_app.conversations import ConversationError, ConversationRepository
from itinerary_system.product_app.copilot import is_parser_gap, request_semantic_guard
from itinerary_system.product_app.copilot_memory import empty_memory, guard_contextual_output, project_capabilities
from itinerary_system.product_app.interaction_contracts import typed_edit_capabilities
from itinerary_system.product_app.models import (
    CopilotContextV2,
    CopilotIntentV1,
    CopilotIntentV2,
    CopilotInterpretationV1,
    ProductSession,
)
from itinerary_system.product_app.workspace import WorkspaceError, WorkspaceStore

POSITIONS = (
    {"stop_id": "sequoia", "day": 4, "sequence_index": 0},
    {"stop_id": "kings_canyon", "day": 4, "sequence_index": 1},
)


def _place(place_id: str, name: str) -> dict:
    return {
        "place_id": place_id,
        "name": name,
        "aliases": (),
        "categories": ("itinerary_stop",),
        "region_id": None,
        "route_status": "accepted_stop",
    }


def _context() -> CopilotContextV2:
    return CopilotContextV2(
        run_id="run",
        trip_id="trip",
        session_id="session",
        session_revision=0,
        accepted_plan_id="parent",
        accepted_plan_content_hash="a" * 64,
        selected_day=4,
        selected_stop_id=None,
        selected_segment_id=None,
        selected_candidate_id=None,
        selected_alternative_id=None,
        draft_operations=(),
        evaluated_proposal=None,
        allowed_stop_ids=("sequoia", "kings_canyon"),
        allowed_candidate_ids=(),
        allowed_days=(1, 2, 3, 4, 5, 6, 7),
        known_places=(_place("sequoia", "Sequoia National Park"), _place("kings_canyon", "Kings Canyon National Park")),
        capabilities=project_capabilities(
            {"operations": {}, "candidate_choices": ()},
            registered_repair_current=False,
            typed_capabilities=typed_edit_capabilities(),
            stop_positions=POSITIONS,
        ),
        conversation_memory=empty_memory("parent", "a" * 64),
    )


def _order(stop_id: str, index: int) -> CopilotInterpretationV1:
    return CopilotInterpretationV1(
        state="proposal_ready",
        assistant_message="I prepared a change.",
        intents=(
            CopilotIntentV2(
                type="set_stop_order", target_stop_id=stop_id, parameters={"day": 4, "sequence_index": index}
            ),
        ),
    )


def test_a_real_reorder_is_still_a_proposal() -> None:
    assert guard_contextual_output(_context(), _order("kings_canyon", 0)).state != "answered"


def _clarify(message: str) -> CopilotInterpretationV1:
    return CopilotInterpretationV1(
        state="clarification_required",
        assistant_message=message,
        intents=(CopilotIntentV1(type="request_clarification", clarification_question=message),),
    )


@pytest.mark.parametrize(
    "reply",
    [
        "Which accepted stop should I use for this edit? Nothing was staged or changed.",
        "Please restate this one edit with the accepted stop name and an exact duration in minutes.",
        "Change 2: Which accepted stop should I use for this edit? Nothing was staged or changed.",
        "Your request contains remove, visit and additional details. I have not staged any part because I cannot "
        "safely preserve every clause as one edit. Which single edit should I handle first?",
    ],
)
def test_parser_wording_gaps_go_to_the_provider(reply: str) -> None:
    assert is_parser_gap(_clarify(reply), "Make the wharf visit half an hour.")


@pytest.mark.parametrize(
    "reply,message",
    [
        (
            "Your edit includes a condition or event trigger that this workflow cannot evaluate.",
            "Move Bixby to Day 6 if it rains.",
        ),
        ("Which allowed day (1-7) should Yosemite National Park move to?", "Put Yosemite on Day 9."),
        ("Which accepted stop should I use for this edit?", "Give Stanford a negative thirty-minute visit."),
        ("Which accepted stop should I use for this edit?", "Set the wharf visit to -30 minutes."),
        ("Which destination day should I use for Golden Gate Bridge?", "Move Golden Gate Bridge."),
        (
            "Your request contains keep and additional details. I have not staged any part.",
            "Keep the original plan; email it to me.",
        ),
        (
            "Your request contains lock and additional details. I have not staged any part.",
            "Lock Yosemite and book a hotel near it.",
        ),
    ],
)
def test_real_ambiguity_stays_a_local_question(reply: str, message: str) -> None:
    assert not is_parser_gap(_clarify(reply), message)


@pytest.mark.parametrize(
    "message,expected",
    [
        ("Make the Sequoia visit half an hour.", True),
        ("Keep Sequoia and Kings Canyon.", True),
        ("Give Sequoia 60 minutes and Kings Canyon 90 minutes.", True),
        ("Give COPILOTZHPLACE0 ninety minutes.", False),
        ("Replace that place with somewhere better.", False),
        ("Give Sequoia 60 minutes and also 90 minutes.", False),
        ("Give Sequoia 60 minutes, 90 minutes and Kings Canyon 30 minutes.", False),
        ("Lock Sequoia and email Kings Canyon to me.", False),
        ("Lock Sequoia but don't move Kings Canyon.", False),
        # One stop may get one value of each kind, and a move may name the day it leaves.
        ("Move Sequoia to Day 6 and make it 75 minutes.", True),
        ("Move Sequoia from Day 4 to Day 6.", True),
        ("Move Sequoia to Day 5 and Day 6.", False),
        ("Give Sequoia 60 minutes on Day 4 and 90 minutes.", False),
        ("Set Sequoia to 09:00-18:00 with a 60 minute visit.", False),
    ],
)
def test_named_edits_go_to_the_provider_unless_a_value_conflicts(message: str, expected: bool) -> None:
    reply = "Your request contains give and additional details. I have not staged any part."
    assert is_parser_gap(_clarify(reply), message, _context()) is expected


def test_a_move_that_names_its_old_day_goes_to_the_provider() -> None:
    reply = "Your request names multiple days. Which single destination day should I use?"
    assert is_parser_gap(_clarify(reply), "Move Sequoia from Day 4 to Day 6.", _context())
    assert not is_parser_gap(_clarify(reply), "Move Sequoia to Day 5 and Day 6.", _context())


def test_a_compound_over_known_stops_goes_to_the_provider() -> None:
    reply = "Your request names multiple places. Which single stop and edit should I handle first?"
    assert is_parser_gap(_clarify(reply), "Lock Sequoia and give Kings Canyon two hours.", _context())
    assert not is_parser_gap(_clarify(reply), "Lock Sequoia and give Kings Canyon two hours.")


def _duration(stop_id: str, minutes: int) -> dict:
    return {
        "type": "set_stop_duration",
        "target_stop_id": stop_id,
        "parameters": {
            "duration": {
                "mode": "exact",
                "preferred_minutes": minutes,
                "minimum_minutes": minutes,
                "maximum_minutes": minutes,
            }
        },
    }


@pytest.mark.parametrize(
    "message,intents,expected",
    [
        ("An hour and a half is enough for Sequoia.", [_duration("sequoia", 90)], True),
        ("An hour and a half is enough for Sequoia.", [_duration("sequoia", 60)], False),
        ("An hour and a half is enough for Sequoia.", [_duration("kings_canyon", 90)], False),
        ("Give Sequoia two and a half hours.", [_duration("sequoia", 150)], True),
        (
            "Give Sequoia two and a half hours.",
            [_duration("sequoia", 150), {"type": "lock_stop", "target_stop_id": "sequoia"}],
            False,
        ),
        (
            "Move Sequoia to the sixth day.",
            [{"type": "move_day", "target_stop_id": "sequoia", "destination_day": 6}],
            True,
        ),
        (
            "Move Sequoia to the sixth day.",
            [{"type": "move_day", "target_stop_id": "sequoia", "destination_day": 5}],
            False,
        ),
    ],
)
def test_provider_edit_must_restate_the_message(message: str, intents: list, expected: bool) -> None:
    from itinerary_system.product_app.copilot_fidelity import faithful_to_message

    assert faithful_to_message(_context(), message, intents) is expected


LOCK_S = {"type": "lock_stop", "target_stop_id": "sequoia"}
LOCK_K = {"type": "lock_stop", "target_stop_id": "kings_canyon"}


def _move(stop_id: str, day: int) -> dict:
    return {"type": "move_day", "target_stop_id": stop_id, "destination_day": day}


@pytest.mark.parametrize(
    "message,intents,expected",
    [
        # Each stop gets the value from its own clause.
        (
            "Give Sequoia 60 minutes and Kings Canyon 90 minutes.",
            [_duration("sequoia", 60), _duration("kings_canyon", 90)],
            True,
        ),
        (
            "Give Sequoia 60 minutes and Kings Canyon 90 minutes.",
            [_duration("sequoia", 90), _duration("kings_canyon", 60)],
            False,
        ),
        ("Move Sequoia to Day 5 and Kings Canyon to Day 6.", [_move("sequoia", 5), _move("kings_canyon", 6)], True),
        ("Move Sequoia to Day 5 and Kings Canyon to Day 6.", [_move("sequoia", 6), _move("kings_canyon", 5)], False),
        # One verb or value said once applies to every stop in the clause.
        ("Move Sequoia and Kings Canyon to Day 6.", [_move("sequoia", 6), _move("kings_canyon", 6)], True),
        ("Keep Sequoia and Kings Canyon locked.", [LOCK_S, LOCK_K], True),
        # The verb belongs to its own stop.
        ("Lock Sequoia and give Kings Canyon two hours.", [LOCK_S, _duration("kings_canyon", 120)], True),
        ("Lock Sequoia and give Kings Canyon two hours.", [LOCK_K, _duration("kings_canyon", 120)], False),
        ("Lock Sequoia and give Kings Canyon two hours.", [LOCK_S, _duration("sequoia", 120)], False),
        # A pronoun refers back to the stop just named.
        (
            "Move Kings Canyon to Day 6 and give it 45 minutes.",
            [_move("kings_canyon", 6), _duration("kings_canyon", 45)],
            True,
        ),
        # A dropped clause or a duplicated edit is not a restatement.
        ("Lock Sequoia and give Kings Canyon two hours.", [LOCK_S], False),
        ("Lock Sequoia and Kings Canyon.", [LOCK_S, LOCK_S, LOCK_K], False),
        # Informal verbs still name the edit.
        (
            "nix kings canyon keep sequoia",
            [
                {"type": "remove_stop", "target_stop_id": "kings_canyon"},
                {"type": "keep_stop", "target_stop_id": "sequoia"},
            ],
            True,
        ),
        # "before/after a stop" asks for an order; a move alone drops that clause.
        ("Kings Canyon before Sequoia on Day 6; move it there.", [_move("kings_canyon", 6)], False),
    ],
)
def test_compound_edits_keep_each_value_with_its_stop(message: str, intents: list, expected: bool) -> None:
    from itinerary_system.product_app.copilot_fidelity import faithful_to_message

    assert faithful_to_message(_context(), message, intents) is expected


def test_a_day_phrase_the_parser_missed_goes_to_the_provider() -> None:
    reply = "Which destination day should I use for Sequoia National Park?"
    assert is_parser_gap(_clarify(reply), "Move Sequoia National Park to the sixth day.")


def test_time_ranges_are_not_read_as_negative_quantities() -> None:
    assert is_parser_gap(_clarify("Which accepted stop should I use?"), "Set Main Quad to 10:00-12:00.")


@pytest.mark.parametrize(
    "message",
    [
        "Move Kings Canyon National Park to Day 6 after Sequoia National Park.",
        "Move Kings Canyon National Park to Day 6 before the wharf.",
    ],
)
def test_before_or_after_a_stop_is_an_order_not_a_condition(message: str) -> None:
    output = request_semantic_guard(_context(), message)
    assert output is None or "condition or event trigger" not in output.assistant_message


@pytest.mark.parametrize(
    "message",
    [
        "Move Kings Canyon National Park to Day 6 after it rains.",
        "Move Kings Canyon National Park to Day 6 after the storm.",
        "Move Kings Canyon National Park to Day 6 before the road closes.",
    ],
)
def test_before_or_after_an_event_is_still_a_condition(message: str) -> None:
    output = request_semantic_guard(_context(), message)
    assert output is not None and "condition or event trigger" in output.assistant_message


def _age(store: WorkspaceStore, session: ProductSession, age: timedelta) -> None:
    session.last_accessed_at = (datetime.now(UTC) - age).isoformat()
    store._snapshots.save(session)


def test_full_store_gives_the_idle_session_to_a_new_visitor(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(WorkspaceStore, "MAX_SESSIONS", 2)
    store = WorkspaceStore(tmp_path)
    idle, _ = store.create_session("run", "parent", 1)
    active, _ = store.create_session("run", "parent", 1)
    _age(store, idle, WorkspaceStore.SESSION_EVICTION_IDLE + timedelta(minutes=5))

    fresh, _ = store.create_session("run", "parent", 1)

    assert store.get(fresh.session_id).session_id == fresh.session_id
    assert store.get(active.session_id).session_id == active.session_id
    with pytest.raises(WorkspaceError):
        store.get(idle.session_id)


def test_a_burst_of_new_sessions_cannot_push_out_recent_work(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(WorkspaceStore, "MAX_SESSIONS", 2)
    store = WorkspaceStore(tmp_path)
    first, _ = store.create_session("run", "parent", 1)
    store.create_session("run", "parent", 1)

    with pytest.raises(WorkspaceError, match="^session_capacity_reached$"):
        store.create_session("run", "parent", 1)
    assert store.get(first.session_id).session_id == first.session_id


def _owner() -> ProductSession:
    return ProductSession(
        session_id=f"session_{uuid4().hex}",
        mutation_token_salt="0" * 32,
        mutation_token_verifier="0" * 64,
        trip_id="trip",
        run_id="run",
        revision=0,
        accepted_plan_id="parent",
        selected_day=1,
    )


class _Clock:
    def __init__(self, value: datetime) -> None:
        self.value = value

    def __call__(self) -> datetime:
        return self.value


def test_full_conversation_store_gives_the_idle_conversation_to_a_new_one(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(conversation_module, "MAX_FILES", 2)
    clock = _Clock(datetime(2026, 11, 28, 9, tzinfo=UTC))
    repository = ConversationRepository(tmp_path, clock=clock)
    old = repository.get_or_create(_owner())
    clock.value += conversation_module.EVICTION_IDLE + timedelta(minutes=5)
    recent_owner = _owner()
    recent = repository.get_or_create(recent_owner)

    fresh_owner = _owner()
    fresh = repository.get_or_create(fresh_owner)

    assert repository.get(fresh.conversation_id, fresh_owner.session_id).conversation_id == fresh.conversation_id
    assert repository.get(recent.conversation_id, recent_owner.session_id).conversation_id == recent.conversation_id
    with pytest.raises(ConversationError):
        repository.get(old.conversation_id, old.session_id)


def test_recent_conversations_are_never_evicted(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(conversation_module, "MAX_FILES", 2)
    repository = ConversationRepository(tmp_path, clock=_Clock(datetime(2026, 11, 28, 9, tzinfo=UTC)))
    repository.get_or_create(_owner())
    repository.get_or_create(_owner())

    with pytest.raises(ConversationError, match="^conversation_capacity_reached$"):
        repository.get_or_create(_owner())


def test_provider_must_match_the_local_parse_except_keep_read_as_lock() -> None:
    from itinerary_system.product_app.openai_copilot import _covers_local_parse

    keep = {"type": "keep_stop", "target_stop_id": "a"}
    lock = {"type": "lock_stop", "target_stop_id": "a"}
    move = {"type": "move_day", "target_stop_id": "b", "destination_day": 3}
    assert _covers_local_parse([lock], [keep])
    assert _covers_local_parse([keep, lock], [keep])
    assert _covers_local_parse([move], [move])
    assert not _covers_local_parse([move, lock], [move])
    assert not _covers_local_parse([move, keep], [move])
    assert not _covers_local_parse([lock], [move])
    assert not _covers_local_parse([{**move, "destination_day": 4}], [move])
    assert not _covers_local_parse([{"type": "lock_stop", "target_stop_id": "b"}], [keep])


def test_an_order_on_the_new_day_is_allowed_only_with_the_move() -> None:
    from itinerary_system.product_app.copilot_typed_edits import typed_blocking_reason

    order = CopilotIntentV2(type="set_stop_order", target_stop_id="sequoia", parameters={"day": 6, "sequence_index": 0})
    context = _context()
    if context.capabilities["operations"].get("set_stop_order", {}).get("preview_executable") is not True:
        pytest.skip("set_stop_order is not executable in this minimal context")
    assert "Reordering is supported only" in typed_blocking_reason(context, order)
    assert typed_blocking_reason(context, order, {"sequoia": 6}) is None


def _zh_context() -> CopilotContextV2:
    from dataclasses import replace as dc_replace

    context = _context()
    return dc_replace(
        context,
        known_places=(*context.known_places, _place("golden_gate", "Golden Gate Bridge")),
    )


@pytest.mark.parametrize(
    "mentions,expected",
    [
        ([("紅杉國家公園", "sequoia")], "Sequoia National Park 的停留時間設為四小時。"),
        # A span the traveler did not write, a place outside the trip, or English text: unchanged.
        ([("红杉公园", "sequoia")], None),
        ([("紅杉國家公園", "yosemite")], None),
        ([("Sequoia", "sequoia")], None),
        # The same words cannot name two places.
        ([("紅杉國家公園", "sequoia"), ("紅杉國家公園", "kings_canyon")], None),
    ],
)
def test_only_verified_chinese_place_spans_are_replaced(mentions, expected) -> None:
    from itinerary_system.product_app.copilot_place_translation import (
        PlaceMentionSchemaV1,
        PlaceTranslationSchemaV1,
        apply_place_mentions,
    )

    message = "紅杉國家公園的停留時間設為四小時。"
    parsed = PlaceTranslationSchemaV1(
        mentions=[PlaceMentionSchemaV1(text=text, place_id=place_id) for text, place_id in mentions]
    )
    assert apply_place_mentions(_zh_context(), message, parsed) == (expected or message)


def test_chinese_numbers_are_read_by_the_fidelity_check() -> None:
    from itinerary_system.product_app.copilot_fidelity import _durations, _numbers_as_digits

    for text, minutes in [
        ("停留九十分鐘", 90),
        ("改为一个半小时", 90),
        ("改成兩小時半", 150),
        ("只留四十五分钟", 45),
        ("半小时就好", 30),
    ]:
        assert _durations(_numbers_as_digits(text)) == [minutes]


class _TranslatingClient:
    """First call: place translation; second call: the normal interpretation."""

    def __init__(self, mentions, *, fail=False):
        self.responses = self
        self.calls = []
        self.mentions = mentions
        self.fail = fail

    async def parse(self, **kwargs):
        from types import SimpleNamespace

        from itinerary_system.product_app.copilot_place_translation import (
            PlaceMentionSchemaV1,
            PlaceTranslationSchemaV1,
        )
        from itinerary_system.product_app.openai_copilot import OpenAIInterpretationSchemaV2

        self.calls.append(kwargs)
        if kwargs["text_format"] is PlaceTranslationSchemaV1:
            if self.fail:
                raise RuntimeError("provider unavailable")
            return SimpleNamespace(
                output=[],
                output_parsed=PlaceTranslationSchemaV1(
                    mentions=[PlaceMentionSchemaV1(text=t, place_id=p) for t, p in self.mentions]
                ),
            )
        assert "Sequoia National Park" in kwargs["input"]
        return SimpleNamespace(
            output=[],
            output_parsed=OpenAIInterpretationSchemaV2(
                schema_version="copilot-interpretation-v2",
                state="proposal_ready",
                assistant_message="x",
                intents=[_duration("sequoia", 240)],
            ),
        )


@pytest.mark.parametrize("fail", [False, True])
def test_a_chinese_place_name_is_translated_before_the_edit_is_checked(fail) -> None:
    import asyncio

    from itinerary_system.product_app.openai_copilot import OpenAICopilotAdapter

    client = _TranslatingClient([("紅杉國家公園", "sequoia")], fail=fail)
    adapter = OpenAICopilotAdapter(model="fake-model", api_key="unused", client=client)
    result = asyncio.run(
        adapter.interpret(context=_zh_context(), history=(), message="紅杉國家公園的停留時間設為四小時。")
    )
    if fail:
        # No translation: the traveler gets the local question, and nothing is staged.
        assert len(client.calls) == 1
        assert result.state == "clarification_required"
    else:
        assert len(client.calls) == 2
        assert result.state == "proposal_ready"
        assert [(i.type, i.target_stop_id) for i in result.intents] == [("set_stop_duration", "sequoia")]


def test_an_english_place_name_needs_no_translation_call() -> None:
    from itinerary_system.product_app.copilot_place_translation import needs_place_translation

    assert not needs_place_translation(_zh_context(), "Sequoia 停留四小時", {"sequoia"}, True)
    assert not needs_place_translation(_zh_context(), "Give Sequoia four hours.", set(), True)
    assert not needs_place_translation(_zh_context(), "如果下雨就把紅杉移走", set(), False)


@pytest.mark.parametrize(
    "message,expected",
    [
        ("我想把 Sequoia 換成別的，其他先別動。", True),
        ("把 Sequoia 移到第六天，别动其他天。", True),
        ("去掉第四天的 Sequoia，不替换。", True),
        # A real negation or condition still stays local.
        ("不替换 Sequoia，把它移到第六天。", False),
        ("别把 Sequoia 移走。", False),
        ("如果下雨就把 Sequoia 移到第六天。", False),
    ],
)
def test_leave_the_rest_unchanged_is_not_a_negation(message: str, expected: bool) -> None:
    reply = "Please restate every requested edit with its stop name and exact replacement or duration."
    assert is_parser_gap(_clarify(reply), message, _context()) is expected


def test_a_chinese_after_phrase_asks_for_an_order() -> None:
    from itinerary_system.product_app.copilot_fidelity import faithful_to_message

    message = "把 Kings Canyon move to Day 6，排在 Sequoia 後面。"
    move = _move("kings_canyon", 6)
    order = {"type": "set_stop_order", "target_stop_id": "kings_canyon", "parameters": {"day": 6, "sequence_index": 1}}
    assert faithful_to_message(_context(), message, [move, order])
    assert not faithful_to_message(_context(), message, [move])
