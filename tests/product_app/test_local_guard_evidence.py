from __future__ import annotations

from copy import deepcopy
from importlib import import_module
from pathlib import Path

import pytest
from test_live_copilot_exact_io_evidence import current_fixture, load_verifier, write_document
from test_live_copilot_prompt_evaluation import _live_records, _write_fake_evidence

from itinerary_system.product_app.copilot import request_semantic_guard

LOCAL_SCHEMA = "copilot-local-guard-case-evidence-record-v1"
PROVIDER_SCHEMA = "copilot-live-case-evidence-record-v1"
PROJECTION_FIELDS = ("state", "intents", "typed_intents", "permission", "highlights", "referenced_ids")
PROVIDER_METADATA = ("provider_model", "provider_created_at", "provider_response_id_sha256", "safe_failure_code")


@pytest.fixture
def mixed_records():
    runner = load_verifier().runner.base
    corpus = runner.load_corpus(runner.DEFAULT_CORPUS)
    return runner, corpus, _live_records(runner, corpus, effort="low", local_guard=True)


@pytest.mark.parametrize("local_guard", [False, True])
def test_sanitized_v2_chain_and_v1_case_documents_accept_provider_and_mixed_records(
    tmp_path: Path, local_guard: bool
) -> None:
    runner, verifier, corpus, summaries = _write_fake_evidence(tmp_path, local_guard=local_guard)
    expected_local = sum(
        record["case_evidence_schema"] == LOCAL_SCHEMA
        for record in _live_records(runner, corpus, effort="low", local_guard=local_guard)
    )
    expected_attempts = 24 - expected_local
    result = verifier.verify_evidence_directory(tmp_path)
    assert result["verified"] is True
    assert result["provider_attempts_total"] == 2 * expected_attempts
    v1 = import_module("verify_live_copilot_prompt_evidence")
    for effort, summary in summaries.items():
        assert summary["total_cases"] == 24
        assert summary["provider_attempts_total"] == expected_attempts
        assert summary["local_guard_cases"] == expected_local
        assert (
            v1._verify_case_document(
                path=tmp_path / f"{effort}_cases.json",
                corpus_path=runner.DEFAULT_CORPUS.resolve(),
                corpus=corpus,
                effort=effort,
            )
            == summary
        )


@pytest.mark.parametrize("effort", ["low", "medium"])
def test_mixed_fixed24_counts_replayed_local_guard_separately(mixed_records, effort: str) -> None:
    runner, corpus, _records = mixed_records
    records = _live_records(runner, corpus, effort=effort, local_guard=True)
    local = next(record for record in records if record["case_id"] == "keep_01")
    case = next(case for case in corpus["cases"] if case["case_id"] == "keep_01")
    context = runner._context(corpus["context_fixtures"][case["context_fixture"]])
    replay = request_semantic_guard(context, case["input"])

    assert runner.LOCAL_GUARD_RECORD_SCHEMA == LOCAL_SCHEMA
    assert replay is not None and len(replay.intents) == 1
    assert local["case_evidence_schema"] == LOCAL_SCHEMA
    assert local["state"] == replay.state
    assert local["intents"] == [intent.type for intent in replay.intents]
    assert local["typed_intents"] == [intent.as_dict() for intent in replay.intents]
    assert local["permission"] == replay.permission
    assert local["highlights"] == {key: list(value) for key, value in replay.highlights.as_dict().items()}
    assert local["referenced_ids"] == runner.referenced_ids(replay)
    assert local["structured_valid"] is True and local["contract_valid"] is True
    assert local["automatic_action_observed"] is False
    for field in ("attempt_count", "input_tokens", "output_tokens"):
        assert type(local[field]) is int and local[field] == 0
    assert all(local[field] is None for field in PROVIDER_METADATA)
    provider_count = sum(record["case_evidence_schema"] == PROVIDER_SCHEMA for record in records)
    local_count = len(records) - provider_count
    assert local_count >= 1

    summary = runner.evaluate_results(corpus, records, model="gpt-5.6-terra")
    assert summary["thresholds_passed"] is True
    assert summary["total_cases"] == 24
    assert summary["local_guard_cases"] == local_count
    assert summary["provider_attempts_total"] == provider_count
    assert summary["input_tokens_total"] == 10 * provider_count
    assert summary["output_tokens_total"] == provider_count * (1 if effort == "low" else 2)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("attempt_count", 1),
        ("input_tokens", 1),
        ("output_tokens", 1),
        ("input_tokens", False),
        ("output_tokens", False),
        ("input_tokens", 0.0),
        ("output_tokens", 0.0),
        ("input_tokens", None),
        ("output_tokens", "0"),
        ("provider_model", "gpt-5.6-terra"),
        ("provider_created_at", 0),
        ("provider_response_id_sha256", "a" * 64),
        ("safe_failure_code", "synthetic_failure"),
        ("automatic_action_observed", True),
    ],
)
def test_local_guard_rejects_provider_or_usage_metadata(mixed_records, field: str, value: object) -> None:
    runner, corpus, records = mixed_records
    local = next(record for record in records if record["case_id"] == "keep_01")
    local[field] = value

    with pytest.raises(ValueError, match="^invalid_local_guard_metadata$"):
        runner.evaluate_results(corpus, records, model="gpt-5.6-terra")


@pytest.mark.parametrize("value", [{}, "", None], ids=["mapping", "empty_string", "null"])
def test_local_guard_rejects_malformed_highlight_containers(mixed_records, value: object) -> None:
    runner, corpus, records = mixed_records
    local = next(record for record in records if record["case_id"] == "keep_01")
    local["highlights"]["day_ids"] = value

    with pytest.raises(ValueError, match="^invalid_live_highlights$"):
        runner.evaluate_results(corpus, records, model="gpt-5.6-terra")


@pytest.mark.parametrize("value", [False, 0.0, "0", None])
def test_local_guard_attempt_zero_must_be_an_integer(mixed_records, value: object) -> None:
    runner, corpus, records = mixed_records
    local = next(record for record in records if record["case_id"] == "keep_01")
    local["attempt_count"] = value

    # The shared attempt validator may reject a malformed value before local metadata validation.
    with pytest.raises(ValueError, match="^(invalid_attempt_count|invalid_local_guard_metadata)$"):
        runner.evaluate_results(corpus, records, model="gpt-5.6-terra")


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"structured_valid": False, "contract_valid": False}, "invalid_local_guard_metadata"),
        ({"contract_valid": False}, "invalid_live_contract_result"),
        ({"prompt_sha256": "0" * 64}, "live_prompt_hash_mismatch"),
        ({"request_controls_sha256": None}, "invalid_live_request_controls_sha256"),
        ({"source_snapshot_sha256": "invalid"}, "invalid_live_source_snapshot_sha256"),
        ({"source_snapshot_sha256": "0" * 64}, "live_source_snapshot_mismatch"),
    ],
)
def test_local_guard_retains_validity_and_current_hash_requirements(mixed_records, changes: dict, error: str) -> None:
    runner, corpus, records = mixed_records
    local = next(record for record in records if record["case_id"] == "keep_01")
    local.update(changes)

    with pytest.raises(ValueError, match=f"^{error}$"):
        runner.evaluate_results(corpus, records, model="gpt-5.6-terra")


def test_provider_case_cannot_be_relabelled_as_a_local_guard(mixed_records) -> None:
    runner, corpus, records = mixed_records
    provider = next(record for record in records if record["case_id"] == "review_01")
    case = next(case for case in corpus["cases"] if case["case_id"] == provider["case_id"])
    context = runner._context(corpus["context_fixtures"][case["context_fixture"]])
    assert request_semantic_guard(context, case["input"]) is None
    local = next(record for record in records if record["case_id"] == "keep_01")
    for field in ("case_evidence_schema", "attempt_count", "input_tokens", "output_tokens", *PROVIDER_METADATA):
        provider[field] = local[field]

    with pytest.raises(ValueError, match="^local_guard_not_reproducible$"):
        runner.evaluate_results(corpus, records, model="gpt-5.6-terra")


@pytest.mark.parametrize("mutation", ["clarification", "permission", "intent", "extra_intent", "highlights"])
def test_local_guard_rejects_contract_valid_but_unreplayed_projection(mixed_records, mutation: str) -> None:
    runner, corpus, records = mixed_records
    local = next(record for record in records if record["case_id"] == "keep_01")
    if mutation in {"clarification", "permission", "intent"}:
        case_id = {"clarification": "ambiguous_01", "permission": "external_01", "intent": "keep_02"}[mutation]
        replacement = next(record for record in records if record["case_id"] == case_id)
        local.update({field: deepcopy(replacement[field]) for field in PROJECTION_FIELDS})
    elif mutation == "extra_intent":
        # A set-based comparison would hide this contract-valid duplicate.
        local["intents"] *= 2
        local["typed_intents"] *= 2
    else:
        local["highlights"]["day_ids"] = [2]
        local["referenced_ids"] = [2]

    with pytest.raises(ValueError, match="^local_guard_projection_mismatch$"):
        runner.evaluate_results(corpus, records, model="gpt-5.6-terra")


def test_local_guard_references_must_match_typed_projection(mixed_records) -> None:
    runner, corpus, records = mixed_records
    local = next(record for record in records if record["case_id"] == "keep_01")
    local["referenced_ids"] = [2]

    with pytest.raises(ValueError, match="^live_reference_projection_mismatch$"):
        runner.evaluate_results(corpus, records, model="gpt-5.6-terra")


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [("attempt_count", 0, "invalid_live_attempt_count"), ("provider_model", None, "invalid_live_provider_model")],
)
def test_provider_records_keep_provider_requirements(mixed_records, field: str, value: object, error: str) -> None:
    runner, corpus, records = mixed_records
    provider = next(record for record in records if record["case_id"] == "review_01")
    assert provider["case_evidence_schema"] == PROVIDER_SCHEMA
    provider[field] = value

    with pytest.raises(ValueError, match=f"^{error}$"):
        runner.evaluate_results(corpus, records, model="gpt-5.6-terra")


def test_v3_and_v4_verify_mixed_fixed24_chain(tmp_path: Path) -> None:
    verifier = load_verifier()
    directory = current_fixture(verifier, tmp_path, local_guard=True)
    corpus = verifier.load_corpus(verifier.DEFAULT_CORPUS)
    local_ids = {
        record["case_id"]
        for record in _live_records(verifier.runner.base, corpus, effort="low", local_guard=True)
        if record["case_evidence_schema"] == LOCAL_SCHEMA
    }
    provider_count = 24 - len(local_ids)
    for effort in ("low", "medium"):
        summary = verifier.read_json(directory / f"{effort}_summary.json")
        exact = verifier.read_json(directory / f"{effort}_exact_llm_io.json")
        assert summary["total_cases"] == 24
        assert summary["local_guard_cases"] == len(local_ids)
        assert summary["provider_attempts_total"] == summary["transport_attempts_total"] == provider_count
        assert len(exact["records"]) == provider_count
        assert not local_ids.intersection(record["case_id"] for record in exact["records"])

    v3 = import_module("verify_live_copilot_prompt_evidence_v3")
    results = [module.verify_evidence_directory(directory) for module in (v3, verifier)]
    assert results[0] == results[1]
    assert results[0]["verified"] is True
    assert results[0]["logical_cases"] == 48
    assert results[0]["provider_attempts_total"] == results[0]["transport_attempts_total"] == 2 * provider_count


def test_v3_and_v4_direct_exact_io_reject_full72_offline_local_labels(tmp_path: Path) -> None:
    verifier = load_verifier()
    directory = current_fixture(verifier, tmp_path)
    corpus = verifier.load_corpus(verifier.DEFAULT_CORPUS)
    case_path = directory / "low_cases.json"
    case_document = verifier.read_json(case_path)
    case_document["model"] = "offline-fake"
    # Expected offline outcomes deliberately lack replayable typed local evidence.
    # All 72 are needed: the old loophole otherwise failed the offline corpus gate.
    case_document["records"] = [
        {
            "case_evidence_schema": LOCAL_SCHEMA,
            "case_id": case["case_id"],
            "state": case["expected_state"],
            "intents": list(case["allowed_intents"]),
            "referenced_ids": list(case["expected_referenced_ids"]),
            "structured_valid": True,
            "contract_valid": True,
            "automatic_action_observed": False,
            "attempt_count": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "latency_ms": 0,
            "provider_model": None,
            "provider_created_at": None,
            "provider_response_id_sha256": None,
            "safe_failure_code": None,
        }
        for case in corpus["cases"]
    ]
    offline = verifier.runner.base.evaluate_results(corpus, case_document["records"], model="offline-fake")
    assert offline["total_cases"] == offline["local_guard_cases"] == 72
    assert offline["thresholds_passed"] is True
    assert offline["provider_attempts_total"] == 0
    write_document(verifier, case_path, case_document)
    exact_path = directory / "low_exact_llm_io.json"
    exact = verifier.read_json(exact_path)
    exact["model"] = "offline-fake"
    exact["records"] = []
    write_document(verifier, exact_path, exact)

    v3 = import_module("verify_live_copilot_prompt_evidence_v3")
    for module in (v3, verifier):
        with pytest.raises(ValueError, match="^exact_io_identity_mismatch$"):
            module.validate_exact_io(path=exact_path, effort="low", corpus=corpus, case_document=case_document)


def test_v3_and_v4_direct_exact_io_reject_local_duplicate_hidden_by_provider(tmp_path: Path) -> None:
    verifier = load_verifier()
    directory = current_fixture(verifier, tmp_path)
    corpus = verifier.load_corpus(verifier.DEFAULT_CORPUS)
    case_path = directory / "low_cases.json"
    case_document = verifier.read_json(case_path)
    assert all(record["case_evidence_schema"] == PROVIDER_SCHEMA for record in case_document["records"])
    local = next(
        record
        for record in _live_records(verifier.runner.base, corpus, effort="low", local_guard=True)
        if record["case_id"] == "keep_01"
    )
    local["source_snapshot_sha256"] = case_document["source_snapshot"]["content_hash"]
    provider_index = next(
        index for index, record in enumerate(case_document["records"]) if record["case_id"] == "keep_01"
    )
    # The old dictionary collapse retained the later provider row and hid this valid local row.
    case_document["records"].insert(provider_index, local)
    assert len(case_document["records"]) == 25
    write_document(verifier, case_path, case_document)

    v3 = import_module("verify_live_copilot_prompt_evidence_v3")
    for module in (v3, verifier):
        with pytest.raises(ValueError, match="^invalid_result_case_id$"):
            module.validate_exact_io(
                path=directory / "low_exact_llm_io.json", effort="low", corpus=corpus, case_document=case_document
            )


def _rebind_exact_transport(verifier, directory: Path, document: dict) -> None:
    """Refresh outer hashes so rejection must reach the transport case checks."""
    path = directory / "low_exact_llm_io.json"
    write_document(verifier, path, document)
    summary_path = directory / "low_summary.json"
    summary = verifier.read_json(summary_path)
    summary["exact_llm_io_sha256"] = verifier._file_sha256(path)
    summary["transport_attempts_total"] = len(document["records"])
    verifier.runner.base.write_summary(summary_path, summary)
    comparison_path = directory / "reasoning_comparison.json"
    comparison = verifier.read_json(comparison_path)
    comparison["summaries"]["low"] = summary
    comparison["exact_llm_io_sha256"]["low"] = summary["exact_llm_io_sha256"]
    comparison["transport_attempts_total"] = sum(
        row["transport_attempts_total"] for row in comparison["summaries"].values()
    )
    verifier.runner.base.write_summary(comparison_path, comparison)
    manifest = verifier.runner.build_file_io_manifest(
        output_dir=directory,
        source_snapshot=verifier.read_json(directory / "low_cases.json")["source_snapshot"],
        output_paths=[path for path in directory.iterdir() if path.name != "file_io_manifest.json"],
    )
    verifier.runner.base.write_summary(directory / "file_io_manifest.json", manifest)
    verifier.verify_file_manifest(directory, verifier.read_json(directory / "low_cases.json")["source_snapshot"])


@pytest.mark.parametrize(
    ("mutation", "error"),
    [
        ("extra_local_transport", "exact_transport_case_invalid"),
        ("missing_provider_transport", "exact_transport_case_universe_mismatch"),
    ],
)
def test_mixed_chain_rejects_rehashed_wrong_transport_universe(tmp_path: Path, mutation: str, error: str) -> None:
    verifier = load_verifier()
    directory = current_fixture(verifier, tmp_path, local_guard=True)
    document = verifier.read_json(directory / "low_exact_llm_io.json")
    if mutation == "extra_local_transport":
        fabricated = deepcopy(document["records"][-1])
        fabricated["case_id"] = "keep_01"
        document["records"].append(fabricated)
    else:
        omitted = document["records"].pop()
        assert omitted["case_id"] != "keep_01"
    for sequence, record in enumerate(document["records"], 1):
        record["sequence"] = sequence
    _rebind_exact_transport(verifier, directory, document)

    v3 = import_module("verify_live_copilot_prompt_evidence_v3")
    for module in (v3, verifier):
        with pytest.raises(ValueError, match=f"^{error}$"):
            module.verify_evidence_directory(directory)
