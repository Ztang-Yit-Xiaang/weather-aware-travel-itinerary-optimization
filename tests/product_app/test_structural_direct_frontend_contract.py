"""Real combined previews (lock, move or removal with direct edits) pass the frontend validator."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from itinerary_system.product_app.api import create_product_app

ROOT = Path(__file__).resolve().parents[2]
NODE_TEST = ROOT / "tests" / "product_app" / "structural_direct_frontend_contract.test.mjs"
REPLACE_BIXBY = (
    "replace_nearby",
    "bixby_creek_bridge_viewpoint",
    {"candidate_id": "point_lobos_state_natural_reserve"},
)


def _duration(minutes: int) -> dict:
    return {
        "duration": {
            "mode": "exact",
            "preferred_minutes": minutes,
            "minimum_minutes": minutes,
            "maximum_minutes": minutes,
        }
    }


CASES = {
    "move and duration": [
        REPLACE_BIXBY,
        ("move_day", "stearns_wharf", {"day": 7}),
        ("set_stop_duration", "stearns_wharf", _duration(75)),
    ],
    "lock and window": [
        REPLACE_BIXBY,
        ("lock_stop", "yosemite_national_park", {}),
        ("set_stop_time_window", "griffith_observatory", {"earliest_arrival": "17:00", "latest_departure": "19:00"}),
    ],
    "removal and duration": [
        ("remove_stop", "stanford_university_main_quad", {}),
        ("set_stop_duration", "golden_gate_bridge", _duration(120)),
    ],
    "move and order": [
        REPLACE_BIXBY,
        ("move_day", "griffith_observatory", {"day": 6}),
        ("set_stop_order", "griffith_observatory", {"day": 6, "sequence_index": 1}),
    ],
    "move that empties a day": [
        REPLACE_BIXBY,
        ("move_day", "golden_gate_bridge", {"day": 2}),
        ("set_stop_duration", "golden_gate_bridge", _duration(30)),
    ],
}


def test_combined_structural_and_direct_previews_pass_the_frontend_validator(tmp_path):
    app = create_product_app(
        repository_root=ROOT, state_root=tmp_path / "state", additional_allowed_authorities=("testserver",)
    )
    captures = {}
    with TestClient(app) as client:
        for name, operations in CASES.items():
            created = client.post("/api/sessions", json={}).json()
            session_id = created["session"]["session_id"]
            headers = {"X-Session-Token": created["mutation_token"]}
            staged = client.post(
                f"/api/sessions/{session_id}/draft/operations",
                headers=headers,
                json={
                    "expected_revision": created["session"]["revision"],
                    "operations": [
                        {
                            "type": kind,
                            "target": target,
                            "parameters": parameters,
                            "source": "copilot_chat",
                            "evidence_refs": [],
                        }
                        for kind, target, parameters in operations
                    ],
                },
            )
            assert staged.status_code == 200, staged.text
            session = staged.json()["session"]
            preview = client.post(
                f"/api/sessions/{session_id}/preview", headers=headers, json={"expected_revision": session["revision"]}
            )
            assert preview.status_code == 200, preview.text
            assert preview.json()["proposal"]["execution_mode"] == "atomic_combined_independent_evaluation"
            captures[name] = {"workspace": created["workspace"], "session": session, "preview": preview.json()}
    contract_path = tmp_path / "structural_direct_contract.json"
    contract_path.write_text(json.dumps(captures), encoding="utf-8")
    environment = {**os.environ, "ACTUAL_STRUCTURAL_DIRECT_CONTRACT_PATH": str(contract_path)}
    completed = subprocess.run(
        ["node", str(NODE_TEST)], cwd=ROOT, check=False, capture_output=True, encoding="utf-8", env=environment
    )
    assert completed.returncode == 0, completed.stderr
    assert "structural direct frontend contract passed" in completed.stdout
