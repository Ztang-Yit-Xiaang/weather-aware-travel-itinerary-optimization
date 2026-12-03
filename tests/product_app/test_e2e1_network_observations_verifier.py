"""Independent synthetic counterexamples; not browser cancellation evidence."""

from __future__ import annotations

import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import verify_e2e1_network_observations as verifier  # noqa: E402
import verify_e2e1_vertical_slice as core  # noqa: E402

BASE = "http://127.0.0.1:8127"
MAP = "http://127.0.0.1:8080"
STYLE = MAP + "/styles/pinned.json"
ARCHIVE = MAP + "/data/pinned.pmtiles"
SPRITE = MAP + "/sprites/pinned"


def cohort_inputs(tmp_path, *, expected=None, generations=False, fake=False):
    """Synthetic ownership receipts; never claim these are native pixels or HTTP."""
    document, raw, configuration, style = inputs()
    _, parent = asset_inputs()
    parent.update(expected or {})
    parent.setdefault("preview_state", "PARENT_RENDERED")
    names = ("generation_a", "generation_b") if generations else ("main",)
    data, configs, observations, domains, lifecycle = {}, [], [], [], {}
    for ordinal, name in enumerate(names):

        def at(seconds, ordinal=ordinal):
            return f"2026-09-08T16:00:{ordinal * 10 + seconds:02d}+00:00"

        phase = name if generations else "real_drag"
        record = {**raw[0], "phase": phase, "observed_at": at(1)}
        indexes = [len(observations)]
        observations.append(record)
        copied = receipt(configuration)
        source_file = f"network_config/http_{ordinal + 1:03d}.json"
        configs.append(
            {
                "file": source_file,
                "phase": phase,
                "observed_at": at(0),
                "method": "GET",
                "url": BASE + "/api/map/config",
                "status": 200,
            }
        )
        data[source_file] = copied
        directory = "network/" + name
        ack = deepcopy(parent)
        domain = {
            "name": name,
            "directory": directory,
            "observation_indexes": indexes,
            "configuration_http_file": source_file,
            "ack": ack,
            "network_idle_at": at(2),
            "proof_observed_at": at(6),
            "raw_request_count_at_map_proof": None,
        }
        domains.append(domain)
        lifecycle[name] = {"installed_at": at(0), "finalized_at": at(8)}
        assets, _ = asset_inputs()
        assets.update(
            context=name,
            phase="network_settled",
            observed_at=at(5),
            vector_sources=style["sources"],
            sprite=style["sprite"],
            map_configuration_http_file="http_001.json",
        )
        assets["map_dataset"].update(
            mapReadyAt=at(2),
            renderedMapPlanId=ack["active_plan_id"],
            renderedPlanContentHash=ack["active_plan_content_hash"],
            renderedGeometryHash=ack["rendered_geometry_hash"],
            renderedMarkerIds=json.dumps(ack["rendered_marker_ids"]),
        )
        classified = deepcopy(document)
        classified["rendered_map_asset_sources_file"] = "map_asset_sources.json"
        ready = {
            "map_ready_at": at(2),
            "rendered_plan_id": ack["active_plan_id"],
            "rendered_geometry_hash": ack["rendered_geometry_hash"],
            "screenshot_started_at": at(3),
            "screenshot_completed_at": at(4),
            "stable_readiness_before_and_after": True,
            "coverage_method": "loaded_tile_projected_union_area_v1",
            "visible_tile_area_coverage_ratio": 1,
            "visible_maps": [
                {
                    "plan_id": ack["active_plan_id"],
                    "plan_content_hash": ack["active_plan_content_hash"],
                    "geometry_hash": ack["rendered_geometry_hash"],
                    "marker_ids": ack["rendered_marker_ids"],
                }
            ],
        }
        data.update(
            {
                directory + "/http_001.json": deepcopy(copied),
                directory + "/network_failures.json": [record],
                directory + "/map_asset_sources.json": assets,
                directory + "/network_classification.json": classified,
                directory + "/network_settled.readiness.json": ready,
            }
        )
    completed = "2026-09-08T16:00:19+00:00"
    sdk = []
    if fake:
        sdk = [len(observations)]
        observations.append(
            {
                **raw[0],
                "url": BASE + "/api/sessions/demo/copilot/messages",
                "method": "POST",
                "phase": "conversation_journey",
                "range": None,
                "observed_at": "2026-09-08T16:00:01+00:00",
            }
        )
    for domain in domains:
        data[domain["directory"] + "/network_settled.json"] = {
            "schema_version": "conversation-network-settled-v1",
            "context": domain["name"],
            "phase": "network_settled",
            "ack": domain["ack"],
            "raw_record_count": len(domain["observation_indexes"]),
            "context_closed": True,
            "completed_at": completed,
        }
    data.update(
        {
            "network_observations.json": observations,
            "network_config_index.json": configs,
            "network_partitions.json": {
                "schema_version": "cohort-map-network-partitions-v2",
                "raw_observation_count": len(observations),
                "domains": domains,
                "fake_sdk_stream_abort_indexes": sdk,
                "declared_stale_preview_http_error_indexes": [],
                "context_closed": True,
                "completed_at": completed,
            },
        }
    )
    write_cohort(tmp_path, data)
    return data, {domain["name"]: deepcopy(domain["ack"]) for domain in domains}, lifecycle


def write_cohort(tmp_path, data):
    for name, value in data.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
    for name in data:
        if name.endswith("/network_settled.readiness.json"):
            (tmp_path / name).with_name("network_settled.png").write_bytes(
                b"\x89PNG\r\n\x1a\nunit-only synthetic header"
            )


def cohort_requests(tmp_path, data):
    requests, records = [], []
    for domain in data["network_partitions.json"]["domains"]:
        event = data["network_observations.json"][domain["observation_indexes"][0]]
        config_index = next(
            row for row in data["network_config_index.json"] if row["file"] == domain["configuration_http_file"]
        )
        captured = deepcopy(data[config_index["file"]])
        file = f"http_{len(records) + 1:03d}.json"
        request = {
            "sequence": len(requests) + 1,
            "phase": domain["name"],
            "method": "GET",
            "url": captured["url"],
            "request_body_sha256": captured["request_original_body_sha256"],
            "started_at": config_index["observed_at"],
            "response_at": config_index["observed_at"],
            "finished_at": config_index["observed_at"],
            "failed_at": None,
            "status": 200,
            "failure": None,
            "http_file": file,
            "resource_type": "fetch",
            "is_navigation_request": False,
            "is_main_frame_navigation": False,
            "network_record": None,
        }
        requests.append(request)
        captured.update(request_sequence=request["sequence"], phase=request["phase"])
        records.append(captured)
        (tmp_path / file).write_text(json.dumps(captured), encoding="utf-8")
        requests.append(
            {
                **request,
                "sequence": len(requests) + 1,
                "url": event["url"],
                "response_at": event["observed_at"],
                "finished_at": None,
                "failed_at": event["observed_at"],
                "status": 206,
                "failure": event["failure"],
                "http_file": None,
                "network_record": event,
            }
        )
        domain["raw_request_count_at_map_proof"] = len(requests)
    write_cohort(tmp_path, data)
    return requests, records


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "late_map_abort",
        "late_api_abort",
        "late_sdk_abort",
        "late_stale409",
        "close_exception",
        "original_failure",
        "sdk_before_idle",
        "stale_before_idle",
    ],
)
def test_cohort_close_preserves_late_callbacks_and_seals_only_verified_partitions(tmp_path, fault):
    import ast
    from datetime import UTC, datetime
    from types import SimpleNamespace

    base = tmp_path / ("stale_response" if fault and "stale" in fault else "case")
    data, _, _ = cohort_inputs(base)
    (base / "network_partitions.json").unlink()  # Remove only this synthetic fixture's prebuilt seal.
    producer_path = Path(__file__).parent / "browser/waypoint_ui_fixture.py"
    nodes = ast.parse(producer_path.read_text(encoding="utf-8")).body
    pure = [
        node
        for node in nodes
        if isinstance(node, (ast.Import, ast.ImportFrom))
        or isinstance(node, ast.FunctionDef)
        and node.name in {"map_cancellation_policy", "classify_browser_network"}
    ]
    namespace = {
        "json": json,
        "datetime": datetime,
        "UTC": UTC,
        "BASE_URL": BASE,
        "_write_json": lambda path, value: path.write_text(json.dumps(value), encoding="utf-8"),
    }
    exec(compile(ast.Module(body=pure, type_ignores=[]), str(producer_path), "exec"), namespace)
    source = Path(__file__).parent / "browser/test_e2e1_vertical_slice_live.py"
    function = next(
        node
        for node in ast.parse(source.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name == "_cohort_close_network"
    )
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    network = {
        "records": deepcopy(data["network_observations.json"]),
        "owners": ["real_drag"],
        "config_index": data["network_config_index.json"],
        "domains": [{**data["network_partitions.json"]["domains"][0], "owner_phases": None}],
        "sdk_urls": set(),
        "stale_indexes": [],
        "response_events": {},
    }
    closed = []

    def close():
        closed.append(True)
        if fault is None:
            return
        event = deepcopy(network["records"][0])
        event["observed_at"] = "2026-09-08T16:00:03+00:00"
        if fault in {"late_api_abort", "close_exception", "original_failure"}:
            event.update(method="POST", url=BASE + "/api/sessions/demo/accept")
        elif fault in {"late_sdk_abort", "sdk_before_idle"}:
            url = BASE + "/api/sessions/demo/copilot/messages"
            network["sdk_urls"].add(url)
            event.update(method="POST", url=url, phase="conversation_journey", range=None)
        elif fault in {"late_stale409", "stale_before_idle"}:
            event.update(
                event="http_error",
                method="POST",
                url=BASE + "/api/sessions/session_" + "a" * 32 + "/preview",
                phase="stale_response",
                range=None,
                failure=None,
                http_status=409,
            )
            network["stale_indexes"].append(len(network["records"]))
        if fault in {"sdk_before_idle", "stale_before_idle"}:
            event["observed_at"] = "2026-09-08T16:00:01+00:00"
        if fault in {"late_stale409", "stale_before_idle"}:
            captured = receipt({"detail": "stale_session_revision"})
            captured.update(
                method="POST",
                url=event["url"],
                response_status_code=409,
                phase=event["phase"],
                observed_at=event["observed_at"],
            )
            body = json.dumps({"expected_revision": 2})
            captured.update(
                request_body_utf8=body,
                request_body_sha256=hashlib.sha256(body.encode()).hexdigest(),
                request_original_body_sha256=hashlib.sha256(body.encode()).hexdigest(),
            )
            (base / "first_preview_http.json").write_text(json.dumps(captured), encoding="utf-8")
        network["records"].append(event)
        network["owners"].append(event["phase"])
        if fault == "close_exception":
            raise RuntimeError("synthetic close failed after callback")

    def invoke(completed=True):
        return namespace["_cohort_close_network"](
            SimpleNamespace(close=close),
            base,
            network,
            completed=completed,
            legacy_files=[(base / "legacy-failures.json", network["records"])],
        )

    if fault == "original_failure":
        original = RuntimeError("preserve original synthetic body failure")
        with pytest.raises(RuntimeError) as caught:
            try:
                raise original
            finally:
                invoke(False)
        assert caught.value is original
    elif fault == "close_exception":
        with pytest.raises(RuntimeError, match="synthetic close failed"):
            invoke()
    elif fault and fault.startswith("late_"):
        with pytest.raises((AssertionError, core.E2E1VerificationError)):
            invoke()
    else:
        invoke()
    assert closed == [True]
    assert json.loads((base / "network_observations.json").read_text(encoding="utf-8")) == network["records"]
    assert json.loads((base / "legacy-failures.json").read_text(encoding="utf-8")) == network["records"]
    assert json.loads((base / "network_config_index.json").read_text(encoding="utf-8")) == network["config_index"]
    success = fault is None or fault in {"sdk_before_idle", "stale_before_idle"}
    assert (base / "network_partitions.json").exists() is success


@pytest.mark.parametrize("generations,fake", [(False, False), (True, False), (False, True)])
def test_cohort_preserves_every_raw_observation_in_its_own_closed_domain(tmp_path, generations, fake):
    data, expected, lifecycles = cohort_inputs(tmp_path, generations=generations, fake=fake)
    before = deepcopy(data)
    assert (
        core._verify_cohort_map_network(
            tmp_path,
            BASE,
            expected,
            lifecycles=lifecycles,
            fake_sdk_chat_urls={BASE + "/api/sessions/demo/copilot/messages"} if fake else (),
        )
        == frozenset()
    )
    assert data == before


@pytest.mark.parametrize(
    "fault",
    [
        "omitted_raw",
        "duplicate_domain_index",
        "boolean_index",
        "foreign_domain",
        "wrong_directory",
        "post_close_count",
        "not_closed",
        "foreign_ack",
        "config_copy_bytes",
        "config_not_indexed",
        "config_method",
        "config_http_error",
        "config_origin",
        "config_index_phase",
        "config_index_inventory",
        "late_failure",
        "pre_idle_capture",
        "late_assets",
        "foreign_capture",
        "foreign_markers",
        "coverage",
        "late_generation_config",
        "swapped_generation",
        "foreign_generation_phase",
        "sdk_without_permission",
        "unrelated_post_abort",
        "fake_plus_map_omission",
        "post_idle_sdk",
        "extra_domain",
    ],
)
def test_cohort_rejects_incomplete_or_foreign_ownership_even_after_valid_map_policy(tmp_path, fault):
    generations = fault in {"late_generation_config", "swapped_generation", "foreign_generation_phase"}
    fake = fault in {"sdk_without_permission", "unrelated_post_abort", "fake_plus_map_omission", "post_idle_sdk"}
    data, expected, lifecycles = cohort_inputs(tmp_path, generations=generations, fake=fake)
    assert (
        core._verify_cohort_map_network(
            tmp_path,
            BASE,
            expected,
            lifecycles=lifecycles,
            fake_sdk_chat_urls={BASE + "/api/sessions/demo/copilot/messages"} if fake else (),
        )
        == frozenset()
    )
    proof = data["network_partitions.json"]
    domain = proof["domains"][0]
    prefix = domain["directory"] + "/"
    if fault == "omitted_raw":
        domain["observation_indexes"] = []
        data[prefix + "network_failures.json"] = []
    elif fault == "duplicate_domain_index":
        domain["observation_indexes"] *= 2
    elif fault == "boolean_index":
        domain["observation_indexes"] = [False]
    elif fault == "foreign_domain":
        domain["name"] = "foreign"
    elif fault == "wrong_directory":
        domain["directory"] = "../outside"
    elif fault == "post_close_count":
        proof["raw_observation_count"] += 1
    elif fault == "not_closed":
        proof["context_closed"] = False
    elif fault == "foreign_ack":
        domain["ack"] = {**domain["ack"], "active_plan_content_hash": "foreign"}
    elif fault == "config_copy_bytes":
        data[prefix + "http_001.json"] = {**data[prefix + "http_001.json"], "extra": "different retained bytes"}
    elif fault == "config_not_indexed":
        domain["configuration_http_file"] = "network_config/http_999.json"
    elif fault == "config_method":
        data["network_config_index.json"][0]["method"] = "POST"
    elif fault == "config_http_error":
        data["network_config_index.json"][0]["status"] = 500
    elif fault == "config_origin":
        data["network_config_index.json"][0]["url"] = "http://127.0.0.1:8128/api/map/config"
    elif fault == "config_index_phase":
        data["network_config_index.json"][0]["phase"] = ""
    elif fault == "config_index_inventory":
        data["network_config/http_002.json"] = deepcopy(data["network_config/http_001.json"])
    elif fault == "late_failure":
        data["network_observations.json"][0]["observed_at"] = "2026-09-08T16:00:07+00:00"
    elif fault == "pre_idle_capture":
        domain["network_idle_at"] = "2026-09-08T16:00:05+00:00"
    elif fault == "late_assets":
        data[prefix + "map_asset_sources.json"]["observed_at"] = "2026-09-08T16:00:07+00:00"
    elif fault == "foreign_capture":
        data[prefix + "network_settled.readiness.json"]["visible_maps"][0]["plan_content_hash"] = "foreign"
    elif fault == "foreign_markers":
        data[prefix + "network_settled.readiness.json"]["visible_maps"][0]["marker_ids"] = ["foreign"]
    elif fault == "coverage":
        data[prefix + "network_settled.readiness.json"]["visible_tile_area_coverage_ratio"] = 0.94
    elif fault == "late_generation_config":
        data["network_config_index.json"][0]["observed_at"] = "2026-09-08T16:00:10+00:00"
    elif fault == "swapped_generation":
        proof["domains"].reverse()
    elif fault == "foreign_generation_phase":
        data["network_config_index.json"][0]["phase"] = "generation_b"
    elif fault == "unrelated_post_abort":
        data["network_observations.json"][-1]["url"] = BASE + "/api/sessions/demo/accept"
    elif fault == "fake_plus_map_omission":
        proof["fake_sdk_stream_abort_indexes"] = [0, 1]
        domain["observation_indexes"] = []
    elif fault == "post_idle_sdk":
        data["network_observations.json"][-1]["observed_at"] = "2026-09-08T16:00:03+00:00"
    elif fault == "extra_domain":
        proof["domains"].append(deepcopy(domain))
    write_cohort(tmp_path, data)
    with pytest.raises((core.E2E1VerificationError, KeyError)):
        core._verify_cohort_map_network(
            tmp_path,
            BASE,
            expected,
            lifecycles=lifecycles,
            fake_sdk_chat_urls={BASE + "/api/sessions/demo/copilot/messages"}
            if fake and fault != "sdk_without_permission"
            else (),
        )


def inputs():
    configuration = {
        "schema_version": "product-map-configuration-v2",
        "provider": "maplibre_pmtiles",
        "status": "ready",
        "base_url": MAP,
        "style_url": STYLE,
    }
    sources = {"base": {"type": "vector", "url": "pmtiles://" + ARCHIVE}}
    rendered_style = {"sources": sources, "sprite": SPRITE}
    record = {
        "event": "request_failed",
        "url": ARCHIVE,
        "method": "GET",
        "resource_type": "fetch",
        "phase": "real_drag",
        "observed_at": "2026-09-08T16:00:00+00:00",
        "range": "bytes=0-16383",
        "failure": "net::ERR_ABORTED",
        "http_status": None,
    }
    policy = {
        "schema_version": "local-map-cancellation-policy-v1",
        "source": "actual_api_map_configuration_and_real_map_public_style_getter",
        "map_configuration": deepcopy(configuration),
        "rendered_vector_sources": deepcopy(sources),
        "rendered_sprite_base": SPRITE,
        "allowlisted_urls": sorted(
            [STYLE, ARCHIVE, SPRITE + ".json", SPRITE + ".png", SPRITE + "@2x.json", SPRITE + "@2x.png"]
        ),
        "scope": "Browser-reported cancellation only; no map-disposal cause is inferred. Readiness and identity gates remain mandatory.",
    }
    document = {
        "map_configuration_http_file": "http_001.json",
        "schema_version": "browser-network-classification-v1",
        "policy": policy,
        "raw_record_count": 1,
        "classifications": [
            {"raw_record_index": 0, "classification": "browser_cancelled_local_map_asset", "blocking": False}
        ],
        "browser_cancelled_local_map_asset_indexes": [0],
        "blocking_failure_indexes": [],
    }
    return document, [record], configuration, rendered_style


def receipt(configuration):
    row = {
        "schema_version": "e2e1-product-http-io-v1",
        "url": BASE + "/api/map/config",
        "method": "GET",
        "response_status_code": 200,
        "request_headers_persisted": False,
        "response_headers_persisted": False,
        "authorization_persisted": False,
        "session_token_persisted": False,
        "credential_redactions": {"request": [], "response": []},
        "body_capture": "exact_utf8",
    }
    for side, body in (("request", ""), ("response", json.dumps(configuration))):
        row[side + "_body_utf8"] = body
        row[side + "_body_sha256"] = row[side + "_original_body_sha256"] = hashlib.sha256(body.encode()).hexdigest()
    return row


def run(tmp_path, document, records, configuration, rendered_style, captured=None):
    (tmp_path / "network_classification.json").write_text(json.dumps(document), encoding="utf-8")
    (tmp_path / "http_001.json").write_text(json.dumps(captured or receipt(configuration)), encoding="utf-8")
    return verifier.verify(tmp_path, BASE, records, rendered_style)


@pytest.mark.parametrize(
    "url,resource", [(STYLE, "fetch"), (ARCHIVE, "xhr"), (SPRITE + ".json", "fetch"), (SPRITE + ".png", "fetch")]
)
def test_exact_observed_map_cancellation_is_retained_and_bound(tmp_path, url, resource):
    document, records, configuration, sources = inputs()
    records[0].update(url=url, resource_type=resource)
    before = deepcopy(records)
    result = run(tmp_path, document, records, configuration, sources)
    assert result == {
        "verified": True,
        "raw_observations": 1,
        "browser_cancelled_local_map_assets": 1,
        "blocking_network_failures": 0,
        "map_disposal_cause_claimed": False,
    }
    assert records == before


def test_zero_events_still_require_real_source_binding(tmp_path):
    document, _, configuration, sources = inputs()
    document.update(raw_record_count=0, classifications=[], browser_cancelled_local_map_asset_indexes=[])
    assert run(tmp_path, document, [], configuration, sources)["raw_observations"] == 0


@pytest.mark.parametrize(
    "change",
    [
        {"url": BASE + "/api/sessions"},
        {"url": ARCHIVE + "?x=1"},
        {"url": ARCHIVE.replace(":8080", ":8081")},
        {"url": MAP + "/data/other.pmtiles"},
        {"url": "https://example.com/data/pinned.pmtiles"},
        {"method": "POST"},
        {"resource_type": "document"},
        {"failure": "net::ERR_CONNECTION_REFUSED"},
        {"event": "http_error", "http_status": 503, "failure": None},
        {"http_status": 404},
        {"range": "bytes=invalid"},
        {"phase": ""},
        {"observed_at": "2026-09-08T16:00:00"},
        {"observed_at": "invalid"},
        {"failure": None},
        {"method": None},
        {"extra_unverified": True},
    ],
)
def test_other_failures_or_incomplete_records_cannot_be_excused(tmp_path, change):
    document, records, configuration, sources = inputs()
    records[0].update(change)
    with pytest.raises(core.E2E1VerificationError):
        run(tmp_path, document, records, configuration, sources)


@pytest.mark.parametrize(
    "fault",
    [
        "allowlist",
        "policy_config",
        "policy_sources",
        "scope",
        "count",
        "indexes",
        "duplicate",
        "omitted",
        "classification",
        "blocking",
        "boolean_index",
        "boolean_cancelled_index",
        "numeric_blocking",
        "foreign_file",
        "wrong_endpoint",
        "http_status",
        "http_hash",
        "source_mismatch",
    ],
)
def test_forged_classification_or_receipt_binding_is_rejected(tmp_path, fault):
    document, records, configuration, sources = inputs()
    captured = receipt(configuration)
    if fault == "allowlist":
        document["policy"]["allowlisted_urls"].append(BASE + "/api/health")
    elif fault == "policy_config":
        document["policy"]["map_configuration"]["style_url"] = MAP + "/styles/other.json"
    elif fault == "policy_sources":
        document["policy"]["rendered_vector_sources"]["base"]["url"] = "pmtiles://" + MAP + "/data/other.pmtiles"
    elif fault == "scope":
        document["policy"]["scope"] = "All failures ignored"
    elif fault == "count":
        document["raw_record_count"] = 0
    elif fault == "indexes":
        document["browser_cancelled_local_map_asset_indexes"] = []
    elif fault == "duplicate":
        document["classifications"] *= 2
    elif fault == "omitted":
        document["classifications"] = []
    elif fault == "classification":
        document["classifications"][0]["classification"] = "success"
    elif fault == "blocking":
        document["blocking_failure_indexes"] = [0]
    elif fault == "boolean_index":
        document["classifications"][0]["raw_record_index"] = False
    elif fault == "boolean_cancelled_index":
        document["browser_cancelled_local_map_asset_indexes"] = [False]
    elif fault == "numeric_blocking":
        document["classifications"][0]["blocking"] = 0
    elif fault == "foreign_file":
        document["map_configuration_http_file"] = "../http_001.json"
    elif fault == "wrong_endpoint":
        captured["url"] = BASE + "/api/health"
    elif fault == "http_status":
        captured["response_status_code"] = 500
    elif fault == "http_hash":
        captured["response_body_sha256"] = "0" * 64
    elif fault == "source_mismatch":
        sources["sources"]["base"]["url"] = "pmtiles://" + MAP + "/data/other.pmtiles"
    with pytest.raises(core.E2E1VerificationError):
        run(tmp_path, document, records, configuration, sources, captured)


def asset_inputs():
    parent = {
        "active_plan_id": "parent",
        "active_plan_content_hash": "parent-hash",
        "rendered_map_plan_id": "parent",
        "rendered_geometry_hash": "g" * 64,
        "rendered_marker_ids": ["stop"],
    }
    observed = {
        "schema_version": "real-map-asset-sources-v1",
        "context": "original",
        "phase": "capability_inventory",
        "container_id": "geographic-map",
        "map_dataset": {
            "mapReady": "true",
            "mapTileCoverage": "1",
            "mapCoverageMethod": "loaded_tile_projected_union_area_v1",
            "mapReadyAt": "2026-09-08T16:00:00Z",
            "renderedMapPlanId": "parent",
            "renderedPlanContentHash": "parent-hash",
            "renderedGeometryHash": "g" * 64,
            "renderedMarkerIds": '["stop"]',
        },
    }
    return observed, parent


def test_renderer_source_observation_is_bound_to_ready_canonical_parent():
    verifier.verify_asset_observation(*asset_inputs(), "original")


@pytest.mark.parametrize(
    "field,value",
    [
        ("mapReady", "false"),
        ("mapTileCoverage", "0.94"),
        ("mapTileCoverage", "nan"),
        ("mapCoverageMethod", "source_count"),
        ("renderedMapPlanId", "other"),
        ("renderedPlanContentHash", "other"),
        ("renderedGeometryHash", "other"),
        ("renderedMarkerIds", "[]"),
    ],
)
def test_asset_source_cannot_excuse_an_unready_or_different_map(field, value):
    observed, parent = asset_inputs()
    observed["map_dataset"][field] = value
    with pytest.raises(core.E2E1VerificationError):
        verifier.verify_asset_observation(observed, parent, "original")


# Synthetic producer/consumer counterexamples only; no browser or private state.
def settled_inputs(tmp_path, monkeypatch, *, raw=True, write_image=True):
    document, records, configuration, style = inputs()
    assets, expected = asset_inputs()
    expected["preview_state"] = "PREVIEW_INELIGIBLE"
    context = "owned_protected"
    if not raw:
        records = []
        document.update(raw_record_count=0, classifications=[], browser_cancelled_local_map_asset_indexes=[])
    assets.update(
        context=context,
        phase="network_settled",
        observed_at="2026-09-08T16:00:04+00:00",
        vector_sources=style["sources"],
        sprite=style["sprite"],
        map_configuration_http_file="http_001.json",
    )
    assets["map_dataset"]["mapReadyAt"] = "2026-09-08T16:00:01Z"
    ready = {
        "map_ready_at": "2026-09-08T16:00:01Z",
        "rendered_plan_id": expected["active_plan_id"],
        "rendered_geometry_hash": expected["rendered_geometry_hash"],
        "screenshot_started_at": "2026-09-08T16:00:02+00:00",
        "screenshot_completed_at": "2026-09-08T16:00:03+00:00",
    }
    proof = {
        "schema_version": "conversation-network-settled-v1",
        "context": context,
        "phase": "network_settled",
        "ack": deepcopy(expected),
        "context_closed": True,
        "raw_record_count": len(records),
        "completed_at": "2026-09-08T16:00:05+00:00",
    }
    document["rendered_map_asset_sources_file"] = "map_asset_sources.json"
    data = {
        "network_classification.json": document,
        "network_failures.json": records,
        "network_settled.json": proof,
        "map_asset_sources.json": assets,
        "network_settled.readiness.json": ready,
        "http_001.json": receipt(configuration),
    }
    ready.update(
        stable_readiness_before_and_after=True,
        coverage_method="loaded_tile_projected_union_area_v1",
        visible_tile_area_coverage_ratio=1,
    )
    if write_image:
        (tmp_path / "network_settled.png").write_bytes(b"\x89PNG\r\n\x1a\nsynthetic unit header, not browser pixels")
    return data, expected, context, []


def run_settled(tmp_path, data, expected, context):
    for name, value in data.items():
        (tmp_path / name).write_text(json.dumps(value), encoding="utf-8")
    return verifier.verify_settled_map_network(tmp_path.resolve(), BASE, expected, context)


@pytest.mark.parametrize("raw", [False, True])
def test_closed_terminal_map_proof_binds_all_raw_observations(tmp_path, monkeypatch, raw):
    data, expected, context, observed = settled_inputs(tmp_path, monkeypatch, raw=raw)
    result = run_settled(tmp_path, data, expected, context)
    assert result["verified"] and result["raw_observations"] == int(raw)
    assert result["completed_at"] == data["network_settled.json"]["completed_at"]


@pytest.mark.parametrize(
    "fault",
    [
        "legacy_raw",
        "api_abort",
        "http_error",
        "wrong_host",
        "missing_method",
        "after_ready",
        "after_close",
        "not_closed",
        "wrong_ack",
        "wrong_markers",
        "unready",
        "low_coverage",
        "old_ready",
        "early_asset",
        "early_seal",
        "lost_raw",
        "boolean_count",
        "wrong_context",
        "missing_proof",
        "stale_geometry",
        "unlisted_style_abort",
        "unlisted_sprite_abort",
        "unstable_capture",
        "bad_capture_coverage",
    ],
)
def test_owned_network_cannot_excuse_missing_or_stale_terminal_proof(tmp_path, monkeypatch, fault):
    data, expected, context, _ = settled_inputs(tmp_path, monkeypatch)
    rows = data["network_failures.json"]
    proof, assets, ready = (
        data[name] for name in ("network_settled.json", "map_asset_sources.json", "network_settled.readiness.json")
    )
    if fault == "legacy_raw":
        rows[0] = {"url": ARCHIVE, "failure": "net::ERR_ABORTED"}
    elif fault == "api_abort":
        rows[0]["url"] = BASE + "/api/sessions/demo/preview"
    elif fault == "http_error":
        rows[0].update(event="http_error", http_status=404, failure=None)
    elif fault == "wrong_host":
        rows[0]["url"] = ARCHIVE.replace("127.0.0.1", "localhost")
    elif fault == "missing_method":
        rows[0].pop("method")
    elif fault == "after_ready":
        rows[0]["observed_at"] = "2026-09-08T16:00:01.001+00:00"
    elif fault == "after_close":
        rows[0].update(phase="context_close", observed_at="2026-09-08T16:00:05.001+00:00")
    elif fault == "not_closed":
        proof["context_closed"] = False
    elif fault == "wrong_ack":
        proof["ack"]["active_plan_id"] = "foreign"
    elif fault == "wrong_markers":
        assets["map_dataset"]["renderedMarkerIds"] = "[]"
    elif fault == "unready":
        assets["map_dataset"]["mapReady"] = "false"
    elif fault == "low_coverage":
        assets["map_dataset"]["mapTileCoverage"] = "0.94"
    elif fault == "old_ready":
        ready["map_ready_at"] = "2026-09-08T15:59:59Z"
    elif fault == "early_asset":
        assets["observed_at"] = "2026-09-08T16:00:02+00:00"
    elif fault == "early_seal":
        proof["completed_at"] = "2026-09-08T16:00:03+00:00"
    elif fault == "lost_raw":
        proof["raw_record_count"] = 2
    elif fault == "boolean_count":
        proof["raw_record_count"] = True
    elif fault == "wrong_context":
        proof["context"] = "foreign"
    elif fault == "missing_proof":
        data.pop("network_settled.json")
    elif fault == "stale_geometry":
        ready["rendered_geometry_hash"] = "foreign"
    elif fault == "unlisted_style_abort":
        rows[0]["url"] = STYLE + "?unregistered=true"
    elif fault == "unlisted_sprite_abort":
        rows[0]["url"] = SPRITE + "-unregistered.json"
    elif fault == "unstable_capture":
        ready["stable_readiness_before_and_after"] = False
    elif fault == "bad_capture_coverage":
        ready["visible_tile_area_coverage_ratio"] = 0.94
    with pytest.raises((core.E2E1VerificationError, FileNotFoundError)):
        run_settled(tmp_path, data, expected, context)


def test_terminal_network_still_requires_actual_screenshot_capture(tmp_path, monkeypatch):
    data, expected, context, _ = settled_inputs(tmp_path, monkeypatch, write_image=False)
    with pytest.raises(FileNotFoundError):
        run_settled(tmp_path, data, expected, context)


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "map_asset",
        "foreign_chat",
        "GET",
        "http_error",
        "bad_abort",
        "context_close",
        "range",
        "status",
        "resource",
        "naive_time",
        "missing_time",
        "legacy",
        "extra",
    ],
)
def test_fake_sdk_abort_remains_an_exact_captured_post_stream(fault):
    _, rows, _, _ = inputs()
    row = rows[0]
    url = BASE + "/api/sessions/demo/copilot/messages"
    row.update(url=url, method="POST", range=None, phase="conversation_journey")
    if fault == "map_asset":
        row["url"] = ARCHIVE
    elif fault == "foreign_chat":
        row["url"] = url.replace("demo", "foreign")
    elif fault == "GET":
        row["method"] = "GET"
    elif fault == "http_error":
        row["event"] = "http_error"
    elif fault == "bad_abort":
        row["failure"] = "ignored ERR_ABORTED text"
    elif fault == "context_close":
        row["phase"] = "context_close"
    elif fault == "range":
        row["range"] = "bytes=0-3"
    elif fault == "status":
        row["http_status"] = 503
    elif fault == "resource":
        row["resource_type"] = "document"
    elif fault == "naive_time":
        row["observed_at"] = "2026-09-08T16:00:00"
    elif fault == "missing_time":
        row.pop("observed_at")
    elif fault == "legacy":
        row = {"url": url, "failure": "net::ERR_ABORTED"}
    elif fault == "extra":
        row["unverified"] = True
    assert verifier.is_fake_sdk_stream_abort(row, {url}) is (fault is None)


# Execute the real outer finally block without importing/starting the browser fixture.
def terminal_writer(namespace, original=None, browser_file="test_copilot_conversation_journeys_live.py"):
    import ast

    browser_source = Path(__file__).parent / "browser" / browser_file
    tree = ast.parse(browser_source.read_text(encoding="utf-8"))
    finalizer = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Try)
        and any(isinstance(item, ast.Try) for item in node.finalbody)
        and any("network_failures.json" in ast.unparse(item) for item in node.finalbody)
    )
    unit = ast.parse("def run():\n    try:\n        pass\n    finally:\n        pass\n")
    if original is not None:
        namespace["original"] = original
        unit.body[0].body[0].body = [ast.Raise(exc=ast.Name(id="original", ctx=ast.Load()), cause=None)]
    unit.body[0].body[0].finalbody = deepcopy(finalizer.finalbody)
    exec(compile(ast.fix_missing_locations(unit), str(browser_source), "exec"), namespace)
    namespace["run"]()


def test_actual_terminal_writer_preserves_original_failure_and_complete_raw(tmp_path):
    from types import SimpleNamespace

    raw = [{"url": ARCHIVE, "failure": "net::ERR_ABORTED", "phase": "context_close"}]
    closed = []
    original = AssertionError("retained UI failure")
    namespace = {
        "evidence": tmp_path,
        "http": [],
        "errors": [],
        "failures": raw,
        "completed": False,
        "owned_network": True,
        "browser": SimpleNamespace(close=lambda: closed.append(True)),
        "_write_json": lambda path, value: path.write_text(json.dumps(value), encoding="utf-8"),
    }
    with pytest.raises(AssertionError) as error:
        terminal_writer(namespace, original)
    assert error.value is original and closed == [True]
    assert json.loads((tmp_path / "network_failures.json").read_text(encoding="utf-8")) == raw


def test_actual_terminal_writer_rejects_late_cancel_without_successful_return(tmp_path, monkeypatch):
    from datetime import UTC, datetime
    from types import SimpleNamespace

    data, expected, context, _ = settled_inputs(tmp_path, monkeypatch)
    data["network_failures.json"][0].update(phase="context_close", observed_at="2026-09-08T16:00:05+00:00")
    for name, value in data.items():
        (tmp_path / name).write_text(json.dumps(value), encoding="utf-8")
    closed = []
    namespace = {
        "evidence": tmp_path,
        "http": [],
        "errors": [],
        "failures": data["network_failures.json"],
        "completed": True,
        "owned_network": True,
        "classify_owned_network": lambda: None,
        "network_ack": expected,
        "name": context,
        "BASE_URL": BASE,
        "datetime": datetime,
        "UTC": UTC,
        "verify_settled_map_network": verifier.verify_settled_map_network,
        "browser": SimpleNamespace(close=lambda: closed.append(True)),
        "_write_json": lambda path, value: path.write_text(json.dumps(value), encoding="utf-8"),
    }
    with pytest.raises(core.E2E1VerificationError, match="settled_ack_not_fresh"):
        terminal_writer(namespace)
    assert closed == [True]
    assert json.loads((tmp_path / "network_failures.json").read_text(encoding="utf-8")) == data["network_failures.json"]


def vertical_terminal_writer(
    namespace,
    original=None,
    *,
    browser_filename="test_e2e1_vertical_slice_live.py",
    journey_name="test_route_aware_candidate_discovery_stages_and_renders_exact_child",
):
    import ast

    path = Path(__file__).parent / "browser" / browser_filename
    source = ast.parse(path.read_text(encoding="utf-8"))
    function = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == journey_name)
    finalizer = next(
        n
        for n in ast.walk(function)
        if isinstance(n, ast.Try) and any("network_failures.json" in ast.unparse(item) for item in n.finalbody)
    )
    unit = ast.parse("def run():\n    try:\n        pass\n    finally:\n        pass\n")
    if original is not None:
        namespace["original"] = original
        unit.body[0].body[0].body = [ast.Raise(exc=ast.Name(id="original", ctx=ast.Load()), cause=None)]
    unit.body[0].body[0].finalbody = deepcopy(finalizer.finalbody)
    exec(compile(ast.fix_missing_locations(unit), str(path), "exec"), namespace)
    namespace["run"]()


def test_vertical_terminal_keeps_original_failure_and_late_raw(tmp_path):
    from types import SimpleNamespace

    raw = [{"url": ARCHIVE, "failure": "net::ERR_ABORTED", "phase": "context_close"}]
    closed = []
    original = AssertionError("original route UI assertion")
    namespace = {
        "evidence_dir": tmp_path,
        "http_index": [],
        "http_capture_errors": [],
        "console_errors": [],
        "http_errors": [],
        "request_failures": raw,
        "completed": False,
        "browser": SimpleNamespace(close=lambda: closed.append(True)),
        "_write_json": lambda path, value: path.write_text(json.dumps(value), encoding="utf-8"),
    }
    with pytest.raises(AssertionError) as failure:
        vertical_terminal_writer(namespace, original)
    assert failure.value is original and closed == [True]
    assert json.loads((tmp_path / "network_failures.json").read_text(encoding="utf-8")) == raw
    assert not (tmp_path / "network_settled.json").exists()


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "legacy_raw",
        "omitted_raw",
        "late_after_ready",
        "api_abort",
        "wrong_ack",
        "console",
        "http_capture",
        "missing_seal",
        "not_closed",
    ],
)
def test_vertical_consumer_requires_complete_closed_fresh_proof(tmp_path, monkeypatch, fault):
    import verify_e2e1_poi_controls as controls

    data, expected, context, _ = settled_inputs(tmp_path, monkeypatch)
    context = "route_poi_discovery"
    data["network_settled.json"].update(context=context, ack=deepcopy(expected))
    data["map_asset_sources.json"]["context"] = context
    raw = data["network_failures.json"]
    browser = {
        "parent_map": {"active_plan_id": "plan_parent"},
        "staged_map": {"active_plan_id": "plan_parent"},
        "rendered_map": expected,
        "candidate_ids": ["pfeiffer_big_sur_state_park", "point_lobos_state_natural_reserve"],
        "console_errors": [],
        "request_failures": deepcopy(raw),
        "http_errors": [],
        "http_capture_errors": [],
        "network_settled": deepcopy(expected),
        "llm_call_made": False,
    }
    data.update(
        {
            "trace.json": {
                "assertions_passed": True,
                "child_plan_id": expected["rendered_map_plan_id"],
                "geometry_hash": expected["rendered_geometry_hash"],
            },
            "map_render_ack.json": expected,
            "browser_assertions.json": browser,
            "browser_preview_response.json": {"proposal": {"child_plan_id": expected["rendered_map_plan_id"]}},
            "http_index.json": [{"file": "http_001.json", "url": BASE + "/api/map/config", "status": 200}],
            "console_errors.json": [],
            "response_errors.json": [],
            "capture_errors.json": [],
        }
    )
    if fault == "legacy_raw":
        data["network_failures.json"] = browser["request_failures"] = ["GET " + ARCHIVE + ": net::ERR_ABORTED"]
    elif fault == "omitted_raw":
        browser["request_failures"] = []
    elif fault == "late_after_ready":
        raw[0]["observed_at"] = "2026-09-08T16:00:04+00:00"
        browser["request_failures"] = deepcopy(raw)
    elif fault == "api_abort":
        raw[0]["url"] = BASE + "/api/sessions/session/preview"
        browser["request_failures"] = deepcopy(raw)
    elif fault == "wrong_ack":
        browser["network_settled"]["active_plan_id"] = "other"
    elif fault == "console":
        browser["console_errors"] = ["late real error"]
    elif fault == "http_capture":
        browser["http_capture_errors"] = [{"error": "body capture failed"}]
    elif fault == "missing_seal":
        data.pop("network_settled.json")
    elif fault == "not_closed":
        data["network_settled.json"]["context_closed"] = False
    base = tmp_path / "poi_discovery"
    base.mkdir()
    for name, value in data.items():
        (base / name).write_text(json.dumps(value), encoding="utf-8")
    (base / "network_settled.png").write_bytes((tmp_path / "network_settled.png").read_bytes())
    # The unchanged POI-control subgate is outside this focused integration test.
    # The actual candidate core,HTTP verifier and settled-map verifier all execute.
    monkeypatch.setattr(controls, "verify", lambda *args: None)
    if fault:
        with pytest.raises((core.E2E1VerificationError, OSError, TypeError)):
            core._verify_poi(tmp_path, core._load)
    else:
        core._verify_poi(tmp_path, core._load)


def test_vertical_network_dependency_is_registered_without_changing_72_names():
    from e2e1_source_universe import deterministic_source_inputs
    from run_e2e1_aggregate import EXPECTED_TEST_COUNT, SUITES

    assert "scripts/verify_e2e1_network_observations.py" in deterministic_source_inputs(
        "tests/product_app/browser/test_e2e1_vertical_slice_live.py"
    )
    assert EXPECTED_TEST_COUNT == 72 and len(SUITES) == 23


@pytest.mark.parametrize(
    "fault", [None, "late_after_ready", "context_close_failed", "late_console", "late_http", "late_capture"]
)
def test_actual_vertical_cleanup_rejects_late_or_unclosed_success(tmp_path, monkeypatch, fault):
    import importlib.util
    from datetime import UTC, datetime
    from types import SimpleNamespace

    path = Path(__file__).parent / "browser/waypoint_ui_fixture.py"
    spec = importlib.util.spec_from_file_location("pure_network_producer", path)
    producer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(producer)
    data, expected, _, _ = settled_inputs(tmp_path, monkeypatch)
    data["map_asset_sources.json"]["context"] = "route_poi_discovery"
    for name, value in data.items():
        (tmp_path / name).write_text(json.dumps(value), encoding="utf-8")
    raw = data["network_failures.json"]
    errors = []
    http_errors = []
    capture_errors = []
    closed = []
    if fault == "late_after_ready":
        raw[0].update(phase="context_close", observed_at="2026-09-08T16:00:05+00:00")
    elif fault == "late_console":
        errors.append("real error emitted during close")
    elif fault == "late_http":
        http_errors.append("404 " + ARCHIVE)
    elif fault == "late_capture":
        capture_errors.append({"error": "body read failed during close"})
    assertions = {
        "request_failures": raw,
        "console_errors": errors,
        "http_errors": http_errors,
        "http_capture_errors": capture_errors,
    }
    (tmp_path / "network_settled.json").unlink()
    configuration = json.loads(data["http_001.json"]["response_body_utf8"])
    namespace = {
        "evidence_dir": tmp_path,
        "http_index": [],
        "http_capture_errors": capture_errors,
        "console_errors": errors,
        "http_errors": http_errors,
        "request_failures": raw,
        "completed": True,
        "context_closed": fault != "context_close_failed",
        "assertions": assertions,
        "network_assets": data["map_asset_sources.json"],
        "config": configuration,
        "config_file": "http_001.json",
        "network_ack": expected,
        "BASE_URL": BASE,
        "datetime": datetime,
        "UTC": UTC,
        "map_cancellation_policy": producer.map_cancellation_policy,
        "classify_browser_network": producer.classify_browser_network,
        "verify_settled_map_network": verifier.verify_settled_map_network,
        "browser": SimpleNamespace(close=lambda: closed.append(True)),
        "_write_json": lambda path, value: path.write_text(json.dumps(value), encoding="utf-8"),
    }
    if fault:
        with pytest.raises((AssertionError, core.E2E1VerificationError)):
            vertical_terminal_writer(namespace)
    else:
        vertical_terminal_writer(namespace)
        assert json.loads((tmp_path / "network_settled.json").read_text(encoding="utf-8"))["context_closed"] is True
    assert closed == [True]
    assert json.loads((tmp_path / "network_failures.json").read_text(encoding="utf-8")) == raw
    assert json.loads((tmp_path / "browser_assertions.json").read_text(encoding="utf-8"))["request_failures"] == raw
    if fault in {"context_close_failed", "late_console", "late_http", "late_capture"}:
        assert not (tmp_path / "network_settled.json").exists()


@pytest.mark.parametrize("asset", [STYLE, SPRITE + ".json", SPRITE + ".png", SPRITE + "@2x.json", SPRITE + "@2x.png"])
def test_exact_policy_assets_require_and_accept_fresh_closed_map(tmp_path, monkeypatch, asset):
    data, expected, context, _ = settled_inputs(tmp_path, monkeypatch)
    data["network_failures.json"][0].update(url=asset, range=None)
    result = run_settled(tmp_path, data, expected, context)
    assert result["verified"] and result["raw_observations"] == 1


@pytest.mark.parametrize("suffix", [".json", ".png"])
@pytest.mark.parametrize("fault", ["foreign_url", "unlisted_url", "wrong_type", "wrong_method", "http_error", "late"])
def test_sprite_cancel_does_not_waive_url_type_http_or_time(tmp_path, monkeypatch, suffix, fault):
    data, expected, context, _ = settled_inputs(tmp_path, monkeypatch)
    row = data["network_failures.json"][0]
    row.update(url=SPRITE + suffix, range=None)
    if fault == "foreign_url":
        row["url"] = row["url"].replace("127.0.0.1", "localhost")
    elif fault == "unlisted_url":
        row["url"] += "?unregistered=true"
    elif fault == "wrong_type":
        row["resource_type"] = "image"
    elif fault == "wrong_method":
        row["method"] = "POST"
    elif fault == "http_error":
        row.update(event="http_error", http_status=404, failure=None)
    elif fault == "late":
        row["observed_at"] = "2026-09-08T16:00:01.001+00:00"
    with pytest.raises(core.E2E1VerificationError):
        run_settled(tmp_path, data, expected, context)


@pytest.mark.parametrize("fault", [None, "original_error", "late", "not_closed"])
def test_addition_actual_cleanup_retains_raw_and_guards_closure(tmp_path, monkeypatch, fault):
    import importlib.util
    from datetime import UTC, datetime
    from types import SimpleNamespace

    path = Path(__file__).parent / "browser/waypoint_ui_fixture.py"
    spec = importlib.util.spec_from_file_location("addition_pure_producer", path)
    producer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(producer)
    data, expected, _, _ = settled_inputs(tmp_path, monkeypatch)
    data["map_asset_sources.json"]["context"] = "addition_continuation"
    for name, value in data.items():
        (tmp_path / name).write_text(json.dumps(value), encoding="utf-8")
    raw = data["network_failures.json"]
    closed = []
    if fault == "late":
        raw[0]["observed_at"] = "2026-09-08T16:00:05+00:00"
    (tmp_path / "network_settled.json").unlink()
    ns = {
        "evidence": tmp_path,
        "evidence_dir": tmp_path,
        "http_index": [],
        "http_capture_errors": [],
        "console_errors": [],
        "http_errors": [],
        "request_failures": raw,
        "completed": fault != "original_error",
        "context_closed": fault != "not_closed",
        "assertions": {"request_failures": raw},
        "network_assets": data["map_asset_sources.json"],
        "config": json.loads(data["http_001.json"]["response_body_utf8"]),
        "config_file": "http_001.json",
        "network_ack": expected,
        "BASE_URL": BASE,
        "datetime": datetime,
        "UTC": UTC,
        "map_cancellation_policy": producer.map_cancellation_policy,
        "classify_browser_network": producer.classify_browser_network,
        "verify_settled_map_network": verifier.verify_settled_map_network,
        "browser": SimpleNamespace(close=lambda: closed.append(True)),
        "_write_json": lambda path, value: path.write_text(json.dumps(value), encoding="utf-8"),
    }
    kwargs = {
        "browser_filename": "test_addition_continuation_live.py",
        "journey_name": "test_browser_accept_replacement_then_add_candidate_and_preserve_lineage",
    }
    original = AssertionError("original addition failure") if fault == "original_error" else None
    if fault:
        with pytest.raises((AssertionError, core.E2E1VerificationError)) as caught:
            vertical_terminal_writer(ns, original, **kwargs)
        if original:
            assert caught.value is original
    else:
        vertical_terminal_writer(ns, **kwargs)
    assert closed == [True]
    assert json.loads((tmp_path / "network_failures.json").read_text(encoding="utf-8")) == raw


@pytest.mark.parametrize("fault", [None, "omitted_raw", "wrong_final_map", "missing_seal"])
def test_addition_actual_network_prelude_rejects_missing_or_foreign_proof(tmp_path, monkeypatch, fault):
    import ast

    data, expected, _, _ = settled_inputs(tmp_path, monkeypatch)
    data["network_settled.json"]["context"] = "addition_continuation"
    data["map_asset_sources.json"]["context"] = "addition_continuation"
    errors = {
        "console_errors": [],
        "http_errors": [],
        "http_capture_errors": [],
        "request_failures": data["network_failures.json"],
    }
    assertions = {
        "schema_version": "addition-continuation-browser-v1",
        "assertions_passed": True,
        "mocked_api_responses": False,
        "direct_api_setup_calls": 0,
        "copilot_submissions": 0,
        "session_creation_count": 1,
        "acceptance_count": 2,
        "a": expected,
        "network_settled": deepcopy(expected),
        **errors,
    }
    trace = deepcopy(errors)
    if fault == "omitted_raw":
        assertions["request_failures"] = []
    elif fault == "wrong_final_map":
        assertions["network_settled"]["active_plan_id"] = "foreign"
    elif fault == "missing_seal":
        data.pop("network_settled.json")
    data.update({"browser_assertions.json": assertions, "journey_trace.json": trace})
    base = tmp_path / "addition_continuation"
    base.mkdir()
    for name, value in data.items():
        (base / name).write_text(json.dumps(value), encoding="utf-8")
    (base / "network_settled.png").write_bytes((tmp_path / "network_settled.png").read_bytes())
    tree = ast.parse(Path(core.__file__).read_text(encoding="utf-8"))
    function = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_verify_addition_continuation"
    )
    stop = next(
        i
        for i, n in enumerate(function.body)
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "records" for t in n.targets)
    )
    function.body = function.body[:stop]
    scope = dict(core.__dict__)
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
            "actual_addition_network_prelude",
            "exec",
        ),
        scope,
    )
    if fault:
        with pytest.raises((core.E2E1VerificationError, OSError)):
            scope[function.name](tmp_path, BASE)
    else:
        scope[function.name](tmp_path, BASE)


@pytest.mark.parametrize(
    "mode",
    ["eligible", "ineligible", "unknown_view", "missing_lineage", "missing_unavailable_reason", "hidden_heading"],
)
def test_cleanup_accepts_only_actual_known_evidence_route_views(mode):
    import ast
    import re
    import subprocess
    from html.parser import HTMLParser

    app = core.ROOT / "src/itinerary_system/product_app/static/js/app.js"
    node = r"""
      const fs=require('node:fs');const source=fs.readFileSync(process.argv[1],'utf8');
      const code=source.slice(source.indexOf('function renderEvidence()'),source.indexOf('function renderRepairHistory()'));
      const content={innerHTML:''};const back={addEventListener(){}};
      const normal=process.argv[2]==='eligible';
      const resolution=normal?{state:'selected',evidenceExact:true,option:{method_label:'Selected fixture'},
        plan:{plan_id:'plan_fixture',content_hash:'hash_fixture'},evidence:{certificate:{evaluation_status:'eligible',
          comparison_eligibility:'eligible'},source_hashes:{},methods:{}}}:{state:'missing',evidenceExact:false};
      const state={session:{selected_alternative_id:null,run_id:'fixture'},workspace:{}};
      new Function('state','evidencePresentationContext','resolveCompareSelection','$','escapeHtml','objectDl',
        'routeSummaryForPlan','navigate','downloadEvidenceBundle',code+';renderEvidence();')(
        state,()=>null,()=>resolution,key=>key==='#workspace-content'?content:key==='#evidence-back'?back:null,
        value=>String(value??''),()=>'',()=>'',()=>{},()=>{});
      process.stdout.write(content.innerHTML);
    """
    branch = "eligible" if mode in {"eligible", "missing_lineage"} else "ineligible"
    rendered = subprocess.run(
        ["node", "-e", node, str(app), branch], capture_output=True, text=True, encoding="utf-8", check=True
    ).stdout
    if mode == "unknown_view":
        rendered = rendered.replace("Evidence unavailable", "Unexpected route")
    elif mode == "missing_lineage":
        rendered = rendered.replace("5 · Technical lineage", "Unrelated heading")
    elif mode == "missing_unavailable_reason":
        rendered = re.sub(r"<code>.*?</code>", "<code></code>", rendered)
    elif mode == "hidden_heading":
        rendered = rendered.replace("<h2>", "<h2 hidden>")

    # Minimal generic DOM/locator adapter over actual renderEvidence HTML; no mode-based locator results.
    class DOM(HTMLParser):
        def __init__(self, text):
            super().__init__()
            self.nodes = []
            self.stack = []
            self.feed(text)

        def handle_starttag(self, tag, attrs):
            item = {"tag": tag, "attrs": dict(attrs), "parents": list(self.stack), "text": ""}
            self.nodes.append(item)
            self.stack.append(item)

        def handle_endtag(self, tag):
            for index in range(len(self.stack) - 1, -1, -1):
                if self.stack[index]["tag"] == tag:
                    self.stack = self.stack[:index]
                    break

        def handle_data(self, data):
            for item in self.stack:
                item["text"] += data

    dom = DOM('<main id="workspace-content">' + rendered + "</main>")

    def matches(item, token):
        tag = re.match(r"^[a-z][a-z0-9-]*", token)
        return (
            (not tag or item["tag"] == tag.group())
            and all(item["attrs"].get("id") == v for v in re.findall(r"#([\w-]+)", token))
            and all(v in item["attrs"].get("class", "").split() for v in re.findall(r"\.([\w-]+)", token))
            and all(v in item["attrs"] for v in re.findall(r"\[([\w-]+)\]", token))
        )

    class Locator:
        def __init__(self, items):
            self.items = items

        def inner_text(self):
            assert len(self.items) == 1
            return self.items[0]["text"]

    class Page:
        def locator(self, selector):
            parts = selector.split()
            found = []
            for item in dom.nodes:
                if not matches(item, parts[-1]):
                    continue
                parents = list(item["parents"])
                valid = True
                for token in reversed(parts[:-1]):
                    while parents and not matches(parents[-1], token):
                        parents.pop()
                    if not parents:
                        valid = False
                        break
                    parents.pop()
                if valid:
                    found.append(item)
            return Locator(found)

        def get_by_role(self, role, *, name, exact):
            assert role == "heading" and exact
            return Locator(
                [n for n in dom.nodes if n["tag"] in {"h1", "h2", "h3", "h4", "h5", "h6"} and n["text"] == name]
            )

    class Expect:
        def __init__(self, locator):
            self.locator = locator

        def to_be_visible(self, **kwargs):
            assert len(self.locator.items) == 1
            assert not any("hidden" in n["attrs"] for n in [self.locator.items[0]] + self.locator.items[0]["parents"])

        def to_have_text(self, value, **kwargs):
            self.to_be_visible()
            assert value.search(self.locator.inner_text())

    source = Path(__file__).parent / "browser/test_e2e1_live_copilot_chat.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_wait_evidence_route")
    namespace = {"re": re, "expect": Expect}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    if mode in {"eligible", "ineligible"}:
        title = namespace[function.name](Page())
        assert title == ("Evidence and lineage" if mode == "eligible" else "Evidence unavailable")
        if mode == "ineligible":
            assert not Page().locator("[data-evidence-plan-id]").items
    else:
        with pytest.raises(AssertionError):
            namespace[function.name](Page())


def _alignment_consumer_guard(mode, namespace):
    """Execute the candidate's actual adapter, including the unchanged verifier."""
    import ast
    import inspect

    import verify_e2e1_self_managed as managed

    function = core._verify_map_recovery_case if mode == "recovery" else managed._build_case
    nodes = ast.parse(inspect.getsource(function)).body[0].body
    start = next(
        i
        for i, node in enumerate(nodes)
        if isinstance(node, ast.ImportFrom) and node.module == "verify_e2e1_network_observations"
    )
    stop_reason = "e2e1_recovery_network_final_ready" if mode == "recovery" else "build_network_final_guard"
    stop = next(
        i
        for i, node in enumerate(nodes)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and any(isinstance(arg, ast.Constant) and arg.value == stop_reason for arg in node.value.args)
    )
    exec(
        compile(ast.Module(body=nodes[start : stop + 1], type_ignores=[]), inspect.getfile(function), "exec"),
        {**vars(core if mode == "recovery" else managed), **namespace},
    )


@pytest.mark.parametrize("mode", ["recovery", "build"])
@pytest.mark.parametrize("context", ["original", "accepted_child"])
@pytest.mark.parametrize(
    "fault",
    [
        None,
        "legacy",
        "api",
        "foreign",
        "post",
        "resource",
        "http",
        "error",
        "omitted_raw",
        "config",
        "receipt_sha",
        "wrong_plan",
        "not_closed",
        "late",
        "response_status",
        "negative_guard",
    ],
)
def test_actual_recovery_and_build_network_adapters_fail_closed(tmp_path, monkeypatch, mode, context, fault):
    data, expected, _, _ = settled_inputs(tmp_path, monkeypatch)
    phase = "explicit_retry_after_fault_removed" if mode == "recovery" else "generation_b_reloaded"
    expected["preview_state"] = "PARENT_RENDERED"
    data["map_asset_sources.json"].update(context=context, phase=phase)
    raw = data["network_failures.json"]
    completion = {
        "context": context,
        "context_closed": True,
        "raw_record_count": 1,
        "final_state": "ready" if mode == "recovery" else "source_guard_latched",
        "completed_at": "2026-09-08T16:00:07+00:00",
    }
    ready = data["network_settled.readiness.json"]
    legacy = (
        [f"{row['method']} {row['url']}: {row['failure']}" for row in raw]
        if mode == "recovery"
        else [{"url": row["url"], "failure": row["failure"]} for row in raw]
    )
    guard = {"app_shell_hidden": True, "reload_visible": True, "captured_at": "2026-09-08T16:00:06+00:00"}
    response_errors = []
    errors = []
    if mode == "build":
        for code, phase_name in ((409, "generation_b_old_page"), (503, "generation_b_source_drift")):
            errors.append(
                {
                    "url": BASE + "/api/sessions/unit/draft/operations",
                    "method": "POST",
                    "phase": phase_name,
                    "response_status_code": code,
                }
            )
            response_errors.append(
                {
                    "event": "http_error",
                    "url": errors[-1]["url"],
                    "method": "POST",
                    "resource_type": "fetch",
                    "phase": phase_name,
                    "observed_at": "2026-09-08T16:00:05Z",
                    "range": None,
                    "failure": None,
                    "http_status": code,
                }
            )
    if fault == "legacy":
        raw[:] = [{"url": ARCHIVE, "failure": "net::ERR_ABORTED"}]
    elif fault == "api":
        raw[0]["url"] = BASE + "/api/sessions/unit/preview"
    elif fault == "foreign":
        raw[0]["url"] = "http://foreign.invalid/data/pinned.pmtiles"
    elif fault == "post":
        raw[0]["method"] = "POST"
    elif fault == "resource":
        raw[0]["resource_type"] = "document"
    elif fault == "http":
        raw[0].update(event="http_error", http_status=503, failure=None)
    elif fault == "error":
        raw[0]["failure"] = "net::ERR_FAILED"
    elif fault == "omitted_raw":
        legacy = []
    elif fault == "config":
        data["http_001.json"]["url"] = BASE + "/api/health"
    elif fault == "receipt_sha":
        data["http_001.json"]["response_body_sha256"] = "0" * 64
    elif fault == "wrong_plan":
        data["map_asset_sources.json"]["map_dataset"]["renderedMapPlanId"] = "plan_other"
    elif fault == "not_closed":
        completion["context_closed"] = False
    elif fault == "late":
        raw[0]["observed_at"] = "2026-09-08T16:00:08Z"
    elif fault == "response_status":
        response_errors.append({"event": "http_error", "http_status": 500})
    elif fault == "negative_guard":
        if mode == "build":
            guard["app_shell_hidden"] = False
        else:
            data["map_asset_sources.json"]["map_dataset"]["mapReady"] = "false"
    if fault not in {"omitted_raw", "legacy"}:
        legacy = (
            [f"{row['method']} {row['url']}: {row['failure']}" for row in raw]
            if mode == "recovery"
            else [{"url": row["url"], "failure": row["failure"]} for row in raw]
        )
    trace = {
        "request_failures": legacy,
        "final_map_ack": expected,
        "rendered_geometry_hash": expected["rendered_geometry_hash"],
        "rendered_marker_ids": expected["rendered_marker_ids"],
    }
    data.update(
        {
            "network_completion.json": completion,
            "response_errors.json": response_errors,
            "product_server_build_changed_visible_recovery.json": guard,
        }
    )
    for name, value in data.items():
        (tmp_path / name).write_text(json.dumps(value), encoding="utf-8")
    namespace = {
        "base": tmp_path.resolve(),
        "base_url": BASE,
        "context": context,
        "trace": trace,
        "child_id": expected["active_plan_id"],
        "child_hash": expected["active_plan_content_hash"],
        "browser_errors": {"request_failures": legacy},
        "rendered": expected,
        "ready": ready,
        "errors": errors,
    }
    if fault:
        with pytest.raises((core.E2E1VerificationError, KeyError, TypeError, ValueError)):
            _alignment_consumer_guard(mode, namespace)
    else:
        _alignment_consumer_guard(mode, namespace)


@pytest.mark.parametrize("browser", ["test_map_initialization_recovery_live.py", "test_build_coherence_live.py"])
def test_recovery_and_build_bind_existing_policy_dependencies(browser):
    from e2e1_source_universe import deterministic_source_inputs

    paths = deterministic_source_inputs("tests/product_app/browser/" + browser)
    assert "tests/product_app/browser/waypoint_ui_fixture.py" in paths
    assert "scripts/verify_e2e1_network_observations.py" in paths
    assert len(paths) == len(set(paths))


@pytest.mark.parametrize("mode", ["recovery", "build"])
@pytest.mark.parametrize("fault", [None, "original_error", "late_api", "late_http", "late_console"])
def test_actual_adoption_finalizers_retain_late_raw_and_never_seal_failure(tmp_path, mode, fault):
    import ast
    from datetime import UTC, datetime
    from types import SimpleNamespace

    # Load only the real pure classifier definitions: no browser fixture import.
    producer_path = Path(__file__).parent / "browser/waypoint_ui_fixture.py"
    nodes = ast.parse(producer_path.read_text(encoding="utf-8")).body
    pure = [
        node
        for node in nodes
        if isinstance(node, ast.Import)
        or isinstance(node, ast.ImportFrom)
        or isinstance(node, ast.FunctionDef)
        and node.name in {"map_cancellation_policy", "classify_browser_network"}
    ]
    producer = {}
    exec(compile(ast.Module(body=pure, type_ignores=[]), str(producer_path), "exec"), producer)
    document, raw, configuration, _ = inputs()
    if fault == "late_api":
        raw[0]["url"] = BASE + "/api/sessions/unit/preview"
    legacy = (
        [f"{row['method']} {row['url']}: {row['failure']}" for row in raw]
        if mode == "recovery"
        else [{"url": row["url"], "failure": row["failure"]} for row in raw]
    )
    response_errors = [] if mode == "recovery" else [{"http_status": 409}, {"http_status": 503}]
    if fault == "late_http":
        response_errors.append({"event": "http_error", "http_status": 500})
    console = ["late console error"] if fault == "late_console" else []
    (tmp_path / "http_001.json").write_text(json.dumps(receipt(configuration)), encoding="utf-8")
    trace = {"request_failures": [], "console_errors": [], "http_errors": []}
    writes = []
    closed = []
    namespace = {
        "json": json,
        "datetime": datetime,
        "UTC": UTC,
        "completed": fault != "original_error",
        "evidence": tmp_path,
        "plan_context": "original",
        "network_failures": raw,
        "request_failures": legacy,
        "response_errors": response_errors,
        "network_policy": document["policy"],
        "network_assets": {"map_configuration_http_file": "http_001.json"},
        "classify_browser_network": producer["classify_browser_network"],
        "response_log": [
            {
                "file": "http_001.json",
                "phase": "explicit_retry_after_fault_removed",
                "method": "GET",
                "url": BASE + "/api/map/config",
            }
        ],
        "request_log": [],
        "http_index": [],
        "requests": [],
        "injection_log": [],
        "checkpoints": [] if mode == "recovery" else {},
        "trace": trace,
        "page_errors": [],
        "console_errors": console,
        "http_errors": [],
        "BASE_URL": BASE,
        "browser": SimpleNamespace(close=lambda: closed.append(True)),
        "_write_json": lambda path, value: (
            writes.append(path.name),
            path.write_text(json.dumps(value), encoding="utf-8"),
        )[1],
    }
    browser = "test_map_initialization_recovery_live.py" if mode == "recovery" else "test_build_coherence_live.py"
    original = RuntimeError("retained original failure") if fault == "original_error" else None
    if fault:
        with pytest.raises(RuntimeError if original else AssertionError) as caught:
            terminal_writer(namespace, original, browser)
        if original:
            assert caught.value is original
        assert not (tmp_path / "network_completion.json").exists()
    else:
        terminal_writer(namespace, browser_file=browser)
        assert json.loads((tmp_path / "network_completion.json").read_text(encoding="utf-8"))["raw_record_count"] == 1
    assert json.loads((tmp_path / "network_failures.json").read_text(encoding="utf-8")) == raw
    required = ["network_failures.json", "response_errors.json"] + (
        [
            "retry_attempts.json",
            "retry_response.json",
            "browser_http_index.json",
            "browser_requests.json",
            "fault_injections.json",
            "checkpoints.json",
        ]
        if mode == "recovery"
        else ["http_index.json", "request_index.json", "map_checkpoints.json", "browser_errors.json"]
    )
    assert all(writes.count(name) == 1 for name in required), writes
    assert closed == [True]


@pytest.mark.parametrize(
    ("browser", "callback", "consumer_module"),
    [
        (
            "test_optional_evidence_fault_live.py",
            "record",
            "verify_e2e1_optional_evidence_fault",
        ),
        (
            "test_preview_geography_fault_live.py",
            "response_record",
            "verify_e2e1_preview_geography_fault",
        ),
    ],
    ids=["optional", "geography"],
)
def test_actual_response_callbacks_keep_first_header_time_across_reentrant_body_read(
    tmp_path, browser, callback, consumer_module
):
    import ast
    from datetime import UTC, datetime, timedelta
    from importlib import import_module

    class Clock:
        ticks = 0

        @classmethod
        def now(cls, zone):
            cls.ticks += 1
            return datetime(2026, 9, 8, 16, tzinfo=zone) + timedelta(milliseconds=cls.ticks)

    class Page:
        def __init__(self):
            self.callbacks = {}
            self.main_frame = object()

        def on(self, name, handler):
            self.callbacks.setdefault(name, []).append(handler)

        def emit(self, name, value):
            for handler in self.callbacks[name]:
                handler(value)

    class Request:
        method = "GET"
        url = BASE + "/api/map/config"
        post_data = None
        resource_type = "fetch"

        def is_navigation_request(self):
            return False

    page, request = Page(), Request()
    body_reads = []
    namespace = {
        "BASE_URL": BASE,
        "UTC": UTC,
        "datetime": Clock,
        "Path": Path,
        "hashlib": hashlib,
        "json": json,
        "page": page,
        "evidence": tmp_path,
        "phase": "generation_a",
        "requests": [],
        "request_rows": {},
        "http": [],
        "observed": {},
    }
    browser_root = Path(__file__).parent / "browser"
    emitter = browser_root / "test_e2e1_live_copilot_chat.py"
    definitions = [
        node
        for node in ast.parse(emitter.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"_write_json", "_hash_text", "_credential_safe_body", "_http_record"}
    ]
    assert len(definitions) == 4
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(emitter), "exec"), namespace)
    shared = browser_root / "test_e2e1_vertical_slice_live.py"
    observer = next(
        node
        for node in ast.parse(shared.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name == "_cohort_observe_network"
    )
    exec(compile(ast.Module(body=[observer], type_ignores=[]), str(shared), "exec"), namespace)
    network = namespace["_cohort_observe_network"](
        page, tmp_path, lambda: "generation_a", observe_request_failures=False
    )
    namespace["network"] = network
    source = browser_root / browser
    tree = ast.parse(source.read_text(encoding="utf-8"))
    journey = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"))
    callbacks = [
        node
        for node in ast.walk(journey)
        if isinstance(node, ast.FunctionDef) and node.name in {"now", "requested", callback}
    ]
    assert len(callbacks) == 3
    exec(compile(ast.Module(body=callbacks, type_ignores=[]), str(source), "exec"), namespace)
    registrations = sorted(
        (
            node
            for node in ast.walk(journey)
            if isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and isinstance(node.value.func.value, ast.Name)
            and node.value.func.value.id == "page"
            and node.value.func.attr == "on"
            and isinstance(node.value.args[0], ast.Constant)
            and node.value.args[0].value in {"request", "response", "requestfinished"}
        ),
        key=lambda node: node.lineno,
    )
    assert len(registrations) == 3
    exec(compile(ast.Module(body=registrations, type_ignores=[]), str(source), "exec"), namespace)

    class Response:
        status = 200
        url = request.url

        def __init__(self):
            self.request = request

        def body(self):
            body_reads.append(True)
            if len(body_reads) == 1:
                # The real first observer is already in its body read. Dispatch
                # completion before the later local response callback executes.
                assert namespace["request_rows"][request]["response_at"] is None
                assert self in network["response_events"]
                page.emit("requestfinished", request)
                assert namespace["request_rows"][request]["finished_at"] is not None
            return b'{"status":"ready"}'

    response = Response()
    page.emit("request", request)
    page.emit("response", response)
    assert len(body_reads) == 2  # Shared configuration capture and real local HTTP emitter.
    raw = namespace["request_rows"][request]
    captured = json.loads((tmp_path / raw["http_file"]).read_text(encoding="utf-8"))
    first_header_at = network["response_events"][response]["observed_at"]
    assert raw["response_at"] == captured["observed_at"] == first_header_at
    assert captured["request_sequence"] == raw["sequence"] == 1
    assert captured["response_status_code"] == raw["status"] == 200
    assert raw["started_at"] < first_header_at < raw["finished_at"]
    core._verify_product_http_capture(captured)
    consumer = import_module(consumer_module)
    witness = {
        "installed_at": "2026-09-08T16:00:00+00:00",
        "finalized_at": "2026-09-08T16:00:10+00:00",
    }
    consumer.raw_http_contract(namespace["requests"], [captured], [witness, witness])
    for field, invalid in (
        ("response_at", "2026-09-08T16:00:05+00:00"),
        ("started_at", "2026-09-08T15:59:59+00:00"),
        ("response_at", None),
        ("finished_at", None),
    ):
        tampered = deepcopy(namespace["requests"])
        tampered[0][field] = invalid
        with pytest.raises(core.E2E1VerificationError):
            consumer.raw_http_contract(tampered, [captured], [witness, witness])
