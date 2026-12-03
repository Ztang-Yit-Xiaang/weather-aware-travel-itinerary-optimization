"""Exercise journaled persistence without dropping canonical integrity checks."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy

import pytest
import verify_e2e1_preview_geography_fault as verifier
import verify_e2e1_vertical_slice as core
from test_e2e1_preview_geography_fault_verifier import case


def journaled_case(kind):
    value, boundary, records, persisted = case(kind)
    stage = records[1]
    request = json.loads(stage["request_body_utf8"])
    request["mutation_id"] = "mutation_" + "a" * 32
    stage["request_body_utf8"] = json.dumps(request)
    response = json.loads(stage["response_body_utf8"])
    receipt = {
        "mutation_id": request["mutation_id"],
        "action": "operations",
        "request_sha256": hashlib.sha256(
            json.dumps(
                {"action": "operations", "payload": request},
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode()
        ).hexdigest(),
        "expected_revision": request["expected_revision"],
        "committed_revision": response["session"]["revision"],
    }
    response["mutation_receipt"] = receipt
    stage["response_body_utf8"] = json.dumps(response)
    stored = json.loads(persisted["utf8"])
    stored["schema_version"] = "product-session-snapshot-v2"
    stored["mutation_receipts"] = [{**receipt, "result": {"operation": deepcopy(response["operation"])}}]
    persisted["utf8"] = json.dumps(stored)
    persisted["sha256"] = hashlib.sha256(persisted["utf8"].encode()).hexdigest()
    return value, boundary, records, persisted


@pytest.mark.parametrize("kind", verifier.CASES)
def test_journaled_snapshot_preserves_the_exact_canonical_result(kind):
    result = verifier.semantic_contract(*journaled_case(kind))
    assert result["kind"] == kind and result["state"] == "PREVIEW_FAILED"
    assert result["staged_draft_retained"] is True


@pytest.mark.parametrize("kind", verifier.CASES)
@pytest.mark.parametrize(
    "fault",
    [
        "wire_proposal",
        "child",
        "certificate",
        "geometry",
        "draft",
        "owner",
        "parent",
        "selection",
        "revision",
        "extra_envelope_field",
        "wrong_schema",
        "missing_receipts",
        "empty_receipts",
        "extra_receipt",
        "receipt_digest",
        "receipt_result",
        "receipt_identity",
        "receipt_revision",
        "raw_token",
        "extra_stage_key",
        "http_receipt_digest",
        "malformed_bound_identity",
    ],
)
def test_journal_support_rejects_canonical_and_receipt_counterexamples(kind, fault):
    value, boundary, records, persisted = journaled_case(kind)
    stored = json.loads(persisted["utf8"])
    session = stored["session"]
    if fault == "wire_proposal":
        session["proposal"] = deepcopy(boundary["wire"]["proposal"])
    elif fault == "child":
        session["proposal"]["runtime_execution"]["child_plan"]["plan_id"] = "foreign"
    elif fault == "certificate":
        session["proposal"]["runtime_execution"]["evaluation_certificate"]["content_hash"] = "f" * 64
    elif fault == "geometry":
        session["proposal"]["geography_plan"]["validated_legs"]["features"] = []
    elif fault == "draft":
        session["draft"] = []
    elif fault == "owner":
        session["trip_id"] = "foreign"
    elif fault == "parent":
        session["accepted_plan_id"] = session["proposal"]["child_plan_id"]
    elif fault == "selection":
        session["selected_day"] = 999
    elif fault == "revision":
        session["revision"] += 1
    elif fault == "extra_envelope_field":
        stored["ignored"] = True
    elif fault == "wrong_schema":
        stored["schema_version"] = "product-session-snapshot-v1"
    elif fault == "missing_receipts":
        del stored["mutation_receipts"]
    elif fault == "empty_receipts":
        stored["mutation_receipts"] = []
    elif fault == "extra_receipt":
        stored["mutation_receipts"] *= 2
    elif fault == "receipt_digest":
        stored["mutation_receipts"][0]["request_sha256"] = "f" * 64
    elif fault == "receipt_result":
        stored["mutation_receipts"][0]["result"]["operation"]["target"] = "foreign"
    elif fault == "receipt_identity":
        stored["mutation_receipts"][0]["mutation_id"] = "mutation_" + "b" * 32
    elif fault == "receipt_revision":
        stored["mutation_receipts"][0]["committed_revision"] += 1
    elif fault == "raw_token":
        stored["token_verifier"] = {"algorithm": "plaintext"}
    else:
        stage = records[1]
        request, response = json.loads(stage["request_body_utf8"]), json.loads(stage["response_body_utf8"])
        if fault == "http_receipt_digest":
            response["mutation_receipt"]["request_sha256"] = "f" * 64
        else:
            if fault == "extra_stage_key":
                request["unrelated"] = True
            else:
                request["mutation_id"] = "malformed"
                response["mutation_receipt"]["mutation_id"] = "malformed"
                stored["mutation_receipts"][0]["mutation_id"] = "malformed"
            digest = hashlib.sha256(
                json.dumps(
                    {"action": "operations", "payload": request},
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                ).encode()
            ).hexdigest()
            response["mutation_receipt"]["request_sha256"] = digest
            stored["mutation_receipts"][0]["request_sha256"] = digest
        stage["request_body_utf8"] = json.dumps(request)
        stage["response_body_utf8"] = json.dumps(response)
    persisted["utf8"] = json.dumps(stored)
    persisted["sha256"] = hashlib.sha256(persisted["utf8"].encode()).hexdigest()
    with pytest.raises(core.E2E1VerificationError):
        verifier.semantic_contract(value, boundary, records, persisted)


def selection_receipt_case(kind):
    value, boundary, records, persisted = journaled_case(kind)
    request = {"expected_revision": 0, "selected_day": 5, "mutation_id": "mutation_" + "b" * 32}
    session = {**deepcopy(value["initial"]["session"]), "revision": 1, "selected_day": 5}
    receipt = {
        "mutation_id": request["mutation_id"],
        "action": "selection",
        "request_sha256": hashlib.sha256(
            json.dumps(
                {"action": "selection", "payload": request},
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode()
        ).hexdigest(),
        "expected_revision": 0,
        "committed_revision": 1,
    }
    records.insert(
        1,
        {
            "url": verifier.BASE_URL + "/api/sessions/session/selection",
            "method": "POST",
            "response_status_code": 200,
            "request_body_utf8": json.dumps(request),
            "response_body_utf8": json.dumps({"session": session, "mutation_receipt": receipt}),
        },
    )
    stored = json.loads(persisted["utf8"])
    stored["mutation_receipts"].insert(0, {**receipt, "result": {}})
    persisted["utf8"] = json.dumps(stored)
    persisted["sha256"] = hashlib.sha256(persisted["utf8"].encode()).hexdigest()
    return value, boundary, records, persisted


@pytest.mark.parametrize("kind", verifier.CASES)
def test_journaled_selection_with_integer_revision_zero_to_one_is_valid(kind):
    assert verifier.semantic_contract(*selection_receipt_case(kind))["staged_draft_retained"] is True


@pytest.mark.parametrize("kind", verifier.CASES)
@pytest.mark.parametrize("location", ["response", "persisted"])
@pytest.mark.parametrize("field", ["expected_revision", "committed_revision"])
@pytest.mark.parametrize("alias", ["bool", "float", "stage_float"])
def test_receipt_revision_types_reject_same_value_python_equality_aliases(kind, location, field, alias):
    value, boundary, records, persisted = (
        journaled_case(kind) if alias == "stage_float" else selection_receipt_case(kind)
    )
    stored = json.loads(persisted["utf8"])
    if location == "response":
        row = records[1]
        response = json.loads(row["response_body_utf8"])
        target = response["mutation_receipt"]
    else:
        target = stored["mutation_receipts"][0]
    target[field] = bool(target[field]) if alias == "bool" else float(target[field])
    if location == "response":
        row["response_body_utf8"] = json.dumps(response)
    persisted["utf8"] = json.dumps(stored)
    persisted["sha256"] = hashlib.sha256(persisted["utf8"].encode()).hexdigest()
    with pytest.raises(core.E2E1VerificationError):
        verifier.semantic_contract(value, boundary, records, persisted)
