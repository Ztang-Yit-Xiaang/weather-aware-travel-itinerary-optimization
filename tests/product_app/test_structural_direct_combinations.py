"""Structural repair edits (lock, cross-day move, removal) combined with direct edits in one preview.

Direct attribute edits (exact duration, time window, role) are applied before the repair, explicit
same-day order after it, and only the complete child is independently evaluated. Bixby is replaced
in every case because it is weather-infeasible in the coherent demo.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from itinerary_system.product_app.api import create_product_app

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "configs" / "product_app_registry.json"
REPLACE_BIXBY = {
    "type": "replace_nearby",
    "target": "bixby_creek_bridge_viewpoint",
    "parameters": {"candidate_id": "point_lobos_state_natural_reserve"},
}


def _duration(target: str, minutes: int) -> dict:
    exact = {"mode": "exact", "preferred_minutes": minutes, "minimum_minutes": minutes, "maximum_minutes": minutes}
    return {"type": "set_stop_duration", "target": target, "parameters": {"duration": exact}}


def _move(target: str, day: int) -> dict:
    return {"type": "move_day", "target": target, "parameters": {"day": day}}


def _order(target: str, day: int, index: int) -> dict:
    return {"type": "set_stop_order", "target": target, "parameters": {"day": day, "sequence_index": index}}


@pytest.fixture
def client(tmp_path):
    app = create_product_app(
        repository_root=ROOT,
        registry_path=REGISTRY,
        state_root=tmp_path / "state",
        additional_allowed_authorities=("testserver",),
    )
    with TestClient(app) as test_client:
        yield test_client


def _stage(client: TestClient, operations: list[dict]):
    created = client.post("/api/sessions", json={}).json()
    session_id = created["session"]["session_id"]
    headers = {"X-Session-Token": created["mutation_token"]}
    staged = client.post(
        f"/api/sessions/{session_id}/draft/operations",
        headers=headers,
        json={
            "expected_revision": created["session"]["revision"],
            "operations": [{**row, "source": "typed_stop_editor", "evidence_refs": []} for row in operations],
        },
    )
    return created, session_id, headers, staged


def _preview(client: TestClient, operations: list[dict]) -> dict:
    _, session_id, headers, staged = _stage(client, operations)
    assert staged.status_code == 200, staged.text
    preview = client.post(
        f"/api/sessions/{session_id}/preview",
        headers=headers,
        json={"expected_revision": staged.json()["session"]["revision"]},
    )
    assert preview.status_code == 200, preview.text
    return preview.json()["proposal"]


def _child(proposal: dict) -> tuple[dict[int, list[str]], dict[str, dict]]:
    child = proposal["runtime_execution"]["child_plan"]
    days = {row["day"]: row["stop_ids"] for row in child["ordered_days"]}
    stops = {stop.get("stop_id") or stop.get("attraction_id"): stop for stop in child["selected_stops"]}
    return days, stops


def test_capabilities_list_direct_edits_with_the_repair_edits(client):
    created = client.post("/api/sessions", json={}).json()
    combinations = created["workspace"]["draft_capabilities"]["executable_combinations"]
    assert any(
        {"lock_stop", "move_day", "remove_stop", "set_stop_duration", "set_stop_time_window", "set_stop_order"}
        <= set(row["operations"])
        for row in combinations
    )


def test_a_moved_stop_keeps_its_new_duration(client):
    proposal = _preview(client, [REPLACE_BIXBY, _move("stearns_wharf", 7), _duration("stearns_wharf", 75)])
    assert proposal["state"] == "eligible", proposal["reason"]
    days, stops = _child(proposal)
    assert "stearns_wharf" in days[7]
    assert stops["stearns_wharf"]["visit_duration_minutes"] == 75


@pytest.mark.parametrize(
    "operations",
    [
        [
            REPLACE_BIXBY,
            {"type": "lock_stop", "target": "yosemite_national_park", "parameters": {}},
            _duration("stearns_wharf", 45),
        ],
        [
            REPLACE_BIXBY,
            {"type": "remove_stop", "target": "kings_canyon_national_park", "parameters": {}},
            _duration("sequoia_national_park", 300),
        ],
        [
            REPLACE_BIXBY,
            {"type": "lock_stop", "target": "golden_gate_bridge", "parameters": {}},
            {
                "type": "set_stop_time_window",
                "target": "stanford_university_main_quad",
                "parameters": {"earliest_arrival": "11:00", "latest_departure": "14:00"},
            },
        ],
    ],
    ids=["lock+duration", "remove+duration", "lock+window"],
)
def test_structural_and_direct_edits_preview_together(client, operations):
    proposal = _preview(client, operations)
    assert proposal["state"] == "eligible", proposal["reason"]


@pytest.mark.parametrize(
    "index,expected", [(0, ["griffith_observatory", "stearns_wharf"]), (1, ["stearns_wharf", "griffith_observatory"])]
)
def test_a_moved_stop_takes_the_requested_place_on_its_new_day(client, index, expected):
    proposal = _preview(
        client, [REPLACE_BIXBY, _move("griffith_observatory", 6), _order("griffith_observatory", 6, index)]
    )
    assert proposal["state"] == "eligible", proposal["reason"]
    days, _ = _child(proposal)
    assert days[6] == expected


def test_an_order_on_the_new_day_needs_the_move_in_the_same_draft(client):
    _, _, _, staged = _stage(client, [REPLACE_BIXBY, _order("griffith_observatory", 6, 0)])
    assert staged.status_code == 409
    assert staged.json()["detail"] == "draft_order_day_mismatch"


def test_a_removed_stop_cannot_also_get_a_direct_edit(client):
    _, _, _, staged = _stage(
        client,
        [
            REPLACE_BIXBY,
            {"type": "remove_stop", "target": "kings_canyon_national_park", "parameters": {}},
            _duration("kings_canyon_national_park", 60),
        ],
    )
    assert staged.status_code == 409
    assert staged.json()["detail"] == "draft_conflicts_with_removal"
