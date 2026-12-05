"""Public trial: each visitor's session has its own trip.

Without isolation every session of a registered run shares one accepted-trip
pointer, so one visitor's accepted change would become every other visitor's
baseline. Local single-owner use keeps that shared trip on purpose.
"""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient
from test_w5_acceptance_api import _client, _eligible_preview, _session


def _accept(client: TestClient, session: dict, headers: dict[str, str], key: str) -> dict:
    preview = _eligible_preview(client, session, headers)
    accepted = client.post(
        f"/api/sessions/{session['session_id']}/accept",
        headers=headers,
        json={
            "expected_revision": preview["session"]["revision"],
            "confirmation": "accept_evaluated_repair",
            "idempotency_key": key,
        },
    )
    assert accepted.status_code == 200, accepted.text
    return accepted.json()["session"]


def _history(client: TestClient, session: dict, headers: dict[str, str]) -> dict:
    response = client.get(f"/api/sessions/{session['session_id']}/acceptance-decisions", headers=headers)
    assert response.status_code == 200, response.text
    return response.json()


def test_local_sessions_share_the_registered_trip(tmp_path: Path) -> None:
    with _client(tmp_path / "state") as client:
        first, first_headers = _session(client)
        accepted = _accept(client, first, first_headers, "accept-local-owner-0001")
        second, _ = _session(client)
        assert second["trip_id"] == first["trip_id"]
        assert second["accepted_plan_id"] == accepted["accepted_plan_id"]


def test_trial_visitors_each_keep_their_own_trip(tmp_path: Path) -> None:
    with _client(tmp_path / "state") as client:
        client.app.state.product_runtime.require_service().isolate_session_trips = True
        alice, alice_headers = _session(client)
        bob, bob_headers = _session(client)
        assert alice["trip_id"] != bob["trip_id"]
        original = alice["accepted_plan_id"]
        assert bob["accepted_plan_id"] == original

        alice_after = _accept(client, alice, alice_headers, "accept-alice-0001")
        assert alice_after["accepted_plan_id"] != original

        # Bob's trip is untouched: same baseline, no decisions, and his own preview still runs.
        bob_now = client.get(f"/api/sessions/{bob['session_id']}", headers=bob_headers).json()["session"]
        assert bob_now["accepted_plan_id"] == original
        assert _history(client, bob, bob_headers)["decisions"] == []
        bob_after = _accept(client, bob_now, bob_headers, "accept-visitor-bob-0001")
        assert bob_after["accepted_plan_id"] == alice_after["accepted_plan_id"]  # same evaluated child

        # Each visitor's ledger holds only their own decision, and a new visitor starts fresh.
        assert len(_history(client, alice, alice_headers)["decisions"]) == 1
        assert len(_history(client, bob, bob_headers)["decisions"]) == 1
        carol, _ = _session(client)
        assert carol["accepted_plan_id"] == original
        assert len({alice["trip_id"], bob["trip_id"], carol["trip_id"]}) == 3


def test_expired_visitor_trips_and_their_snapshots_are_discarded(tmp_path: Path) -> None:
    from datetime import timedelta

    state_root = tmp_path / "state"
    with _client(state_root) as client:
        service = client.app.state.product_runtime.require_service()
        service.isolate_session_trips = True
        alice, alice_headers = _session(client)
        _accept(client, alice, alice_headers, "accept-alice-expiry-0001")
        snapshots = list((state_root / "acceptance_snapshots").glob("*.json"))
        assert len(snapshots) == 1
        assert snapshots[0].stat().st_size < 2_000_000, "snapshots are written compactly"
        registered = set(service.acceptance.trip_ids()) - {alice["trip_id"]}
        assert registered, "the registered run trip exists alongside the visitor trip"

        # A two-second lifetime lets Alice's session expire while Carol's new one is still fresh; the
        # next visitor's arrival discards expired visitor trips before creating her own.
        service.workspace.SESSION_TTL = timedelta(seconds=2)
        try:
            time.sleep(2.5)
            carol_payload = client.post("/api/sessions", json={}).json()
            assert "session" in carol_payload, carol_payload
            remaining = set(service.acceptance.trip_ids())
        finally:
            service.workspace.SESSION_TTL = timedelta(hours=24)
        assert alice["trip_id"] not in remaining
        assert carol_payload["session"]["trip_id"] in remaining
        assert registered <= remaining, "a registered trip is never discarded"
        assert not list((state_root / "acceptance_snapshots").glob("*.json"))


def test_a_trial_visitor_deletes_only_their_own_conversations(tmp_path: Path) -> None:
    state_root = tmp_path / "state"
    with _client(state_root) as client:
        service = client.app.state.product_runtime.require_service()
        service.isolate_session_trips = True
        alice, alice_headers = _session(client)
        bob, bob_headers = _session(client)
        before = {path.stem for path in (state_root / "conversations").glob("conversation_*.json")}
        assert len(before) == 2, "each visitor has a conversation"
        response = client.request(
            "DELETE",
            "/api/conversations",
            headers={
                **alice_headers,
                "X-Session-Id": alice["session_id"],
                "Origin": "http://127.0.0.1:8127",
            },
            json={"expected_revision": alice["revision"], "confirmation": "delete_all_conversations"},
        )
        assert response.status_code == 200, response.text
        assert response.json()["deleted_count"] == 1
        after = {path.stem for path in (state_root / "conversations").glob("conversation_*.json")}
        assert after == {bob["conversation_id"]}
        assert client.get(f"/api/sessions/{bob['session_id']}", headers=bob_headers).status_code == 200
