"""Independent required official-live proof; core zero-egress proof is separate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import verify_e2e1_network_observations as network
import verify_e2e1_vertical_slice as core
from verify_e2e1_chat_closure import identity, undo_mutation_envelope
from verify_e2e1_self_managed import _http, _proposal, _stream

TEST = "test_official_live_replan_preserves_accepted_plan"
BROWSER = "tests/product_app/browser/test_official_live_replan.py"
URLS = {
    "big_sur_park": "https://www.parks.ca.gov/?page_id=570",
    "highway_1": "https://roads.dot.ca.gov/roadscell.php?roadnumber=1",
    "hearst_castle": "https://hearstcastle.org/plan/faqs/",
    "yosemite_lower_fall": "https://www.nps.gov/yose/planyourvisit/lowerfalltrail.htm",
    "yosemite_cooks_meadow": "https://www.nps.gov/yose/planyourvisit/cooksmeadowtrail.htm",
    "yosemite_glacier_point": "https://www.nps.gov/yose/planyourvisit/glacierpoint.htm",
    "yosemite_sentinel_dome": "https://www.nps.gov/places/000/sentinel-dome-and-taft-point-trailhead.htm",
    "yosemite_mariposa_grove": "https://www.nps.gov/yose/planyourvisit/mg.htm",
    "yosemite_wawona_history": "https://www.nps.gov/yose/learn/historyculture/historycenter.htm",
    "yosemite_conditions": "https://www.nps.gov/yose/planyourvisit/conditions.htm",
}
PARAMETERS = {
    "start_city": "Los Angeles",
    "coastal": False,
    "required_place_ids": [],
    "excluded_place_ids": [],
    "avoid_regions": [],
    "verify_official": False,
    "max_daily_drive_minutes": 720,
}
MESSAGE = "我朋友要求我從洛杉磯出發玩加州。"
YOSEMITE_MESSAGE = "我現在時間更充裕了，想多三天去優勝美地玩，幫我安排一下"
YOSEMITE_PARAMETERS = {
    **PARAMETERS,
    "start_city": None,
    "required_place_ids": ["yosemite_national_park"],
    "verify_official": True,
    "additional_yosemite_days": 3,
}


def require(value, reason):
    core._require(value, "e2e1_official_replan_" + reason)


def sha(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def stamp(value):
    parsed = datetime.fromisoformat(value)
    require(parsed.utcoffset() is not None, "timestamp_timezone")
    return parsed


def planning_hash(value):
    """Independent canonical binary64 digest specified by planning-bundle-v1."""
    return hashlib.sha256(_planning_text(value).encode()).hexdigest()


def _planning_text(value):
    # The protocol hashes one complete canonical text, not child digests.
    if value is None or isinstance(value, (str, bool)):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    if isinstance(value, (int, float)):
        require(math.isfinite(value), "planning_number")
        return "#" + struct.pack(">d", float(value)).hex()
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_planning_text(item) for item in value) + "]"
    return (
        "{"
        + ",".join(json.dumps(key, ensure_ascii=False) + ":" + _planning_text(value[key]) for key in sorted(value))
        + "}"
    )


def official_response(root, row, source, operation, parent, request_id, completed_at):
    raw = core._safe_path(root, row["body_file"]).read_bytes()
    require(
        row["url"] == row["response_url"] == source["url"] == URLS[source["source_id"]]
        and row["source_id"] == source["source_id"]
        and row["reader_url"] == row["url"]
        and row["method"] == "GET"
        and type(row["status"]) is int
        and row["status"] == 200
        and row["timeout_seconds"] == 8
        and row["error_type"] is None
        and type(row["body_bytes"]) is int
        and row["body_bytes"] == len(raw) <= 1_000_000
        and raw
        and row["body_sha256"] == source["body_sha256"] == hashlib.sha256(raw).hexdigest()
        and source["status"] == "retrieved"
        and row["request_id"] == request_id
        and row["operation"] == operation
        and row["parent_plan_id"] == parent["active_plan_id"]
        and row["parent_content_hash"] == parent["active_plan_content_hash"],
        "official_response_unbound",
    )
    tls = row["tls"]
    from urllib.parse import urlsplit

    require(
        isinstance(tls, dict) and set(tls) == {"server_hostname", "check_hostname", "verify_mode", "version"},
        "official_TLS_receipt_shape",
    )
    require(
        row["resolved_addresses"]
        and row["connections"]
        and all(item["address"] in row["resolved_addresses"] and item["port"] == 443 for item in row["connections"])
        and tls["server_hostname"] == urlsplit(row["url"]).hostname
        and tls["check_hostname"] is True
        and tls["verify_mode"] == 2
        and tls["version"] in {"TLSv1.2", "TLSv1.3"},
        "official_transport_unbound",
    )
    require(
        stamp(row["started_at"]) <= stamp(row["completed_at"]) <= stamp(source["retrieved_at"]) <= stamp(completed_at)
        and 0 <= (stamp(completed_at) - stamp(source["retrieved_at"])).total_seconds() <= 1800,
        "official_freshness_unbound",
    )


def trip_preview(trace, payload, official, root, *, parameters=PARAMETERS):
    parent, operation = trace["parent"], trace["operation"]
    proposal = payload["proposal"]
    normalized = {key: value for key, value in operation.items() if key != "created_at"}
    require(
        set(normalized) == {"operation_id", "type", "target", "parameters", "source", "evidence_refs"}
        and re.fullmatch(r"operation_[0-9a-f]{32}", operation["operation_id"]) is not None
        and operation["type"] == "replan_trip"
        and operation["target"] == "trip"
        and operation["parameters"] == parameters
        and operation["source"] == "copilot"
        and payload["session"]["draft"] == [operation]
        and payload["session"]["accepted_plan_id"] == parent["active_plan_id"]
        and proposal["state"] == proposal["eligibility"] == "eligible"
        and proposal["execution_mode"] == "trip_replan_independent_evaluation"
        and proposal["compiled_request"]["operations"] == [normalized],
        "trip_operation",
    )
    execution = proposal["runtime_execution"]
    bundle, certificate, diff = (execution[key] for key in ("planning_bundle", "evaluation_certificate", "plan_diff"))
    plan, run, solution = bundle["plan"], bundle["planner_run"], bundle["solver"]
    key = core._artifact_content_hash({"parent": parent["active_plan_content_hash"], "operation": normalized})
    request_id = "trip_request_" + key
    require(
        execution["schema_version"] == "trip-planning-execution-v1"
        and bundle["schema_version"] == "trip-planning-bundle-v1"
        and planning_hash({name: value for name, value in bundle.items() if name != "content_hash"})
        == bundle["content_hash"]
        and bundle["request_id"]
        == execution["repair_request"]["request_id"]
        == proposal["compiled_request"]["source_request_id"]
        == request_id
        and bundle["parameters"] == execution["repair_request"]["parameters"] == parameters
        and bundle["parent_plan_id"]
        == plan["parent_plan_id"]
        == diff["parent_plan_id"]
        == proposal["parent_plan_id"]
        == parent["active_plan_id"]
        and bundle["parent_content_hash"] == proposal["parent_plan_content_hash"] == parent["active_plan_content_hash"],
        "trip_bundle_identity",
    )
    require(
        core._artifact_content_hash(plan)
        == plan["content_hash"]
        == certificate["plan_content_hash"]
        == proposal["child_plan_content_hash"]
        and core._artifact_content_hash(certificate)
        == certificate["content_hash"]
        == proposal["certificate_content_hash"]
        and core._artifact_content_hash(diff) == proposal["diff_content_hash"]
        and plan["plan_id"]
        == certificate["plan_id"]
        == diff["child_plan_id"]
        == run["result_plan_id"]
        == proposal["child_plan_id"]
        and run["run_id"] == plan["source_run_id"]
        and run["planning_request_id"] == plan["planning_request_id"] == request_id
        and run["method_requested"] == run["method_executed"] == "trip_milp_v1"
        and run["execution_status"] == "COMPLETED"
        and run["solver_backend"] == solution["solver_backend"] == "scipy_highs_milp"
        and solution["status"] in {"OPTIMAL", "FEASIBLE"}
        and all(
            run[name] == solution[name]
            for name in ("objective_value", "best_bound", "optimality_gap", "runtime_seconds")
        )
        and math.isfinite(solution["objective_value"])
        and math.isfinite(solution["runtime_seconds"])
        and solution["runtime_seconds"] >= 0
        and certificate["comparison_eligibility"] == "eligible"
        and certificate["failures"] == []
        and certificate["certificate_id"] == proposal["certificate_id"]
        and diff["diff_id"] == proposal["diff_id"],
        "trip_solver_evaluation",
    )
    sources = bundle["official_sources"]
    rows = [row for row in official if row["request_id"] == request_id]
    require(
        len(sources) == len(rows) == (10 if parameters.get("additional_yosemite_days") == 3 else 3)
        and {row["source_id"] for row in sources}
        == set(list(URLS) if parameters.get("additional_yosemite_days") == 3 else list(URLS)[:3])
        and [row["source_id"] for row in rows]
        == (list(URLS) if parameters.get("additional_yosemite_days") == 3 else list(URLS)[:3])
        and execution["official_sources"] == sources
        and execution["solver"] == solution,
        "official_source_set",
    )
    for source, row in zip(sources, rows, strict=True):
        official_response(root, row, source, normalized, parent, request_id, trace["completed_at"])
        require(
            stamp(source["retrieved_at"]) <= stamp(bundle["created_at"]) <= stamp(trace["completed_at"]),
            "bundle_timestamp",
        )
    matrix = bundle["route_matrix"]
    require(planning_hash(matrix["cells"]) == matrix["source_content_sha256"], "matrix_digest")
    cells = {(row["origin_id"], row["destination_id"]): row for row in matrix["cells"]}
    sequence = [stop for day in bundle["days"] for stop in day["stop_ids"]]
    selected = plan["selected_stops"]
    expected_positions = [
        (stop, day["day"], order) for day in bundle["days"] for order, stop in enumerate(day["stop_ids"], 1)
    ]
    require(
        [(stop["poi_id"], stop["day"], stop["stop_order"]) for stop in selected] == expected_positions
        and plan["day_assignments"] == {stop: day for stop, day, _ in expected_positions}
        and bundle["days"][0]["start_anchor_id"] == bundle["start_anchor_id"]
        and bundle["days"][-1]["end_anchor_id"] == bundle["end_anchor_id"],
        "plan_day_position_semantics",
    )
    require(
        sequence == plan["sequence"]
        and len(set(sequence)) == len(sequence)
        and (
            parameters["start_city"] != "Los Angeles"
            or bundle["start_anchor_id"] == "los_angeles_international_airport"
        )
        and [day["day"] for day in bundle["days"]]
        == list(range(1, 11 if parameters.get("additional_yosemite_days") == 3 else 8))
        and set(bundle["required_stop_ids"]) <= set(sequence)
        and not set(bundle["excluded_stop_ids"]) & set(sequence),
        "trip_schedule",
    )
    previous = None
    for day in bundle["days"]:
        require(day["stop_ids"] and (previous is None or previous == day["start_anchor_id"]), "overnight_continuity")
        previous = day["end_anchor_id"]
        points = [day["start_anchor_id"], *day["stop_ids"], day["end_anchor_id"]]
        drive = 0
        for origin, destination in zip(points, points[1:], strict=False):
            cell = cells[origin, destination]
            require(
                cell["road_validated"] is True
                and cell["fallback_used"] is False
                and cell["provider"] == "runtime_osrm"
                and cell["routing_profile"] == "driving"
                and (cell["routing_status"], cell["geometry_source"])
                in {
                    ("osrm_route_validated", "runtime_osrm_geojson"),
                    ("osrm_waypoint_detour_validated", "runtime_osrm_geojson_via_highway_101"),
                }
                and cell["distance_source"] == cell["duration_source"] == "runtime_osrm_route"
                and len(cell["geometry"]) >= 2
                and math.isfinite(cell["duration_s"])
                and cell["duration_s"] >= 0,
                "unvalidated_road_leg",
            )
            drive += cell["duration_s"] / 60
        require(drive <= 720 + 1e-6, "driving_limit")
    route = certificate["route_validation"]
    require(
        route["required_leg_count"] > 0
        and route["road_validated_leg_count"] == route["required_leg_count"]
        and route["fallback_leg_count"] == route["missing_leg_count"] == 0,
        "route_certificate",
    )
    require(set(trace["rendered"]["rendered_marker_ids"]) == set(sequence), "trip_markers")
    core._verify_plan_ack(trace["rendered"], proposal)
    return request_id


def accepted_reference(before, after, trace, context):
    require(before == after and before["assertions_passed"] is True, "accepted_pointer_changed")
    pointer, accepted, original = (before[key] for key in ("durable_pointer", "accepted_plan", "original_plan"))
    require(
        pointer["content_hash"] == sha({key: value for key, value in pointer.items() if key != "content_hash"})
        and accepted["content_hash"]
        == core._artifact_content_hash(accepted)
        == trace["parent"]["active_plan_content_hash"]
        and accepted["plan_id"] == pointer["accepted_plan_id"] == trace["parent"]["active_plan_id"]
        and pointer["accepted_plan_content_hash"] == accepted["content_hash"]
        and original["content_hash"] == core._artifact_content_hash(original) == pointer["original_plan_content_hash"]
        and original["plan_id"] == pointer["original_plan_id"] == trace["initial"]["active_plan_id"]
        and set(before["public_pointer"])
        == {"schema_version", "accepted_plan_id", "accepted_plan_content_hash", "decision_id", "revision"}
        and before["public_pointer"] == {key: pointer[key] for key in before["public_pointer"]}
        and before["session_identity"]["session_id"] == trace["session_id"]
        and before["session_identity"]["accepted_plan_id"] == pointer["accepted_plan_id"],
        "accepted_reference",
    )
    if context == "original":
        require(
            accepted == original
            and pointer["revision"] == 0
            and pointer["decision_id"] is None
            and before["decision"] is None,
            "original_context",
        )
    else:
        decision = before["decision"]
        require(
            accepted["parent_plan_id"] == original["plan_id"]
            and accepted != original
            and decision["content_hash"]
            == sha({key: value for key, value in decision.items() if key != "content_hash"})
            and decision["decision_id"] == pointer["decision_id"]
            and decision["selected_plan_id"] == accepted["plan_id"]
            and decision["selected_plan_content_hash"] == accepted["content_hash"]
            and pointer["revision"] == decision["pointer_revision_after"],
            "accepted_child_context",
        )


def official_read(root, guard, trace, parameters):
    operation = {key: value for key, value in trace["operation"].items() if key != "created_at"}
    request_id = "trip_request_" + core._artifact_content_hash(
        {"parent": trace["parent"]["active_plan_content_hash"], "operation": operation}
    )
    reads = [row for row in guard["official_reads"] if row["request_id"] == request_id]
    extension = parameters.get("additional_yosemite_days") == 3
    expected = list(URLS) if extension else list(URLS)[:3]
    require(
        len(reads) == 1
        and trace["operation"]["parameters"] == parameters
        and set(operation) == {"operation_id", "type", "target", "parameters", "source", "evidence_refs"}
        and operation["type"] == "replan_trip"
        and operation["target"] == "trip"
        and operation["source"] == "copilot"
        and re.fullmatch(r"operation_[0-9a-f]{32}", operation["operation_id"]) is not None,
        "official_read_operation",
    )
    read = reads[0]
    require(
        read["operation"] == operation
        and read["parent_plan_id"] == trace["parent"]["active_plan_id"]
        and read["parent_content_hash"] == trace["parent"]["active_plan_content_hash"]
        and read["flags"]
        == {"big_sur": True, "hearst": True, "channel_islands": False, "redwood": False, "yosemite": extension}
        and [row["source_id"] for row in read["records"]] == expected,
        "actual_reader_return",
    )
    rows = [row for row in guard["official_requests"] if row["request_id"] == request_id]
    require(
        len(rows) == len(expected) and [row["source_id"] for row in rows] == expected, "official_read_network_universe"
    )
    for row, source in zip(rows, read["records"], strict=True):
        official_response(root, row, source, operation, trace["parent"], request_id, trace["completed_at"])
        require(
            stamp(source["retrieved_at"]) <= stamp(read["returned_at"]) <= stamp(trace["completed_at"]),
            "reader_return_time",
        )
    return request_id, read["records"]


def yosemite_refusal(trace, payload, status, sources, reloaded, controls):
    """A source-aware negative is valid behavior, never positive guide coverage."""
    require(
        trace["case"] == "yosemite"
        and type(status) is int
        and status == 409
        and payload == {"detail": "trip_planning_official_access_unresolved"}
        and next(source["park_access"] for source in sources if source["source_id"] == "yosemite_conditions")
        == "closed_or_unknown"
        and reloaded["proposal"] is None
        and identity(trace["rendered"], trace["parent"])
        and trace["guide_status"] == "EXTERNAL_BLOCKED_CURRENT_OFFICIAL_ACCESS"
        and controls == [],
        "actual_source_refusal",
    )
    absence = trace["guide_absence"]
    require(
        all(type(absence[key]) is int and absence[key] == 0 for key in ("open_count", "guide_count", "day_count"))
        and identity(absence["parent_map"], trace["parent"]),
        "guide_absence_not_positive_credit",
    )


def guide_proofs(base, trace, bundle, controls, photos):
    import ast

    tree = ast.parse((core.ROOT / "src/itinerary_system/product_app/yosemite_extension.py").read_text(encoding="utf-8"))
    known = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "YOSEMITE_POIS" for target in node.targets)
    )
    groups = (
        {"yosemite_lower_fall", "yosemite_cooks_meadow"},
        {"yosemite_glacier_point", "yosemite_sentinel_dome"},
        {"yosemite_mariposa_grove", "yosemite_wawona_history"},
    )
    stops = {row["poi_id"]: row for row in bundle["plan"]["selected_stops"]}
    anchor = stops["yosemite_national_park"]["day"]
    require(
        bundle["parameters"] == YOSEMITE_PARAMETERS
        and len(bundle["days"]) == 10
        and bundle["solver"]["status"] == "FEASIBLE"
        and bundle["solver"]["best_bound"] is None
        and bundle["solver"]["optimality_gap"] is None,
        "extension_not_joint_optimum",
    )
    for offset, group in enumerate(groups, 1):
        day = next(row for row in bundle["days"] if row["day"] == anchor + offset)
        require(
            set(day["stop_ids"]) == group and day["start_anchor_id"] == day["end_anchor_id"], "extension_distinct_days"
        )
        for key in group:
            require(
                stops[key]["day"] == anchor + offset
                and all(
                    stops[key][name] == known[key][name]
                    for name in ("guide", "latitude", "longitude", "visit_duration_minutes")
                ),
                "guide_source_content",
            )
    cards = json.loads((base / "guide_cards.json").read_text(encoding="utf-8"))
    require(len(cards) == 6 and {card["stop"] for card in cards} == set(known), "guide_card_universe")
    for card in cards:
        expected = known[card["stop"]]["guide"]
        require(
            expected["intro"] in card["text"]
            and expected["review_disclosure"] in card["text"]
            and expected["photo"]["credit"] in card["text"]
            and expected["photo"]["source_url"] in card["links"]
            and card["image"]["url"] == expected["photo"]["url"]
            and card["image"]["alt"] == expected["photo"]["alt"]
            and card["image"]["width"] > 0
            and card["image"]["height"] > 0,
            "guide_photo_intro",
        )
        if expected["visitor_reviews"]:
            require(
                all(
                    review["summary"] in card["text"]
                    and review["author"] in card["text"]
                    and review["source_url"] in card["links"]
                    for review in expected["visitor_reviews"]
                ),
                "guide_attributed_review",
            )
        else:
            require("目前未取得可核實的遊客評論。" in card["text"], "guide_honest_review_absence")
    require(
        {row["url"] for row in photos} == {row["guide"]["photo"]["url"] for row in known.values()},
        "photo_network_universe",
    )
    for row in photos:
        raw = core._safe_path(base, row["file"]).read_bytes()
        require(
            row["method"] == "GET"
            and row["resource_type"] == "image"
            and row["status"] == 200
            and row["body_bytes"] == len(raw)
            and row["body_sha256"] == hashlib.sha256(raw).hexdigest()
            and (
                raw.startswith(b"\xff\xd8")
                or raw.startswith(b"\x89PNG\r\n\x1a\n")
                or raw[:4] == b"RIFF"
                and raw[8:12] == b"WEBP"
            ),
            "actual_photo_bytes",
        )
    require(
        [row["binding_id"] for row in controls] == ["yosemite_guide_open", "yosemite_guide_day"],
        "guide_controls_missing",
    )
    for row in controls:
        before, event = row["before"], row["event"]
        rect = before["rect"]
        require(
            row["context"] == trace["context"]
            and before["disabled"] is False
            and before["hit"] is True
            and rect["width"] > 0
            and rect["height"] > 0
            and event["trusted"] is True
            and rect["x"] <= event["x"] <= rect["x"] + rect["width"]
            and rect["y"] <= event["y"] <= rect["y"] + rect["height"],
            "guide_trusted_hit",
        )
    require(
        controls[0]["event"]["id"] == "open-yosemite-guide" and controls[0]["guide_in_viewport"] is True,
        "guide_open_result",
    )
    day = controls[1]
    target = stops["yosemite_wawona_history"]
    require(
        day["event"]["day"] == str(target["day"])
        and day["event"]["stop"] == target["poi_id"]
        and day["request"]["selected_day"] == day["response"]["session"]["selected_day"] == target["day"]
        and day["request"]["selected_stop_id"] == day["response"]["session"]["selected_stop_id"] == target["poi_id"]
        and day["response"]["session"]["accepted_plan_id"] == trace["parent"]["active_plan_id"]
        and identity(day["map"], trace["rendered"]),
        "guide_day_selection",
    )


def verify(root):
    try:
        return _verify(Path(root).resolve())
    except (OSError, KeyError, TypeError, ValueError, AttributeError, StopIteration, ET.ParseError) as error:
        if isinstance(error, core.E2E1VerificationError):
            raise
        raise core.E2E1VerificationError("e2e1_official_replan_evidence_malformed") from error


def _verify(root):
    manifest = core._load(root / "file_io_manifest.json")
    require(
        manifest["schema_version"] == "e2e1-official-live-replan-manifest-v1"
        and manifest["assertions_passed"] is True
        and manifest["pytest_exit_code"] == manifest["server_exit_code"] == 0
        and manifest["required_for_full_phase"] is True
        and manifest["zero_egress_claimed"] is False,
        "outer_manifest",
    )
    require(
        manifest["content_hash"] == sha({key: value for key, value in manifest.items() if key != "content_hash"}),
        "manifest_digest",
    )
    require(type(manifest["pytest_exit_code"]) is int and type(manifest["server_exit_code"]) is int, "exit_types")
    require(
        re.fullmatch(r"http://127\.0\.0\.1:([1-9][0-9]{0,4})", manifest["base_url"]) is not None
        and int(manifest["base_url"].rsplit(":", 1)[1]) <= 65535
        and manifest["health"]["build_id"] == manifest["expected_build_id"],
        "actual_build_origin",
    )
    files = manifest["files"]
    require(
        len(files) == len({row["path"] for row in files})
        and {row["path"] for row in files}
        == {
            path.relative_to(root).as_posix()
            for path in root.rglob("*")
            if path.is_file()
            and path.relative_to(root).as_posix() not in {"file_io_manifest.json", "verification.json"}
        },
        "file_universe",
    )
    for row in files:
        path = core._safe_path(root, row["path"])
        require(path.stat().st_size == row["size_bytes"] and core._sha256(path) == row["sha256"], "file_digest")
    require(manifest["source_inputs"] == manifest["source_inputs_after"], "source_changed")
    from run_e2e1_official_live_replan import input_paths

    require({row["path"] for row in manifest["source_inputs"]} == set(input_paths()), "source_universe")
    for row in manifest["source_inputs"]:
        path = core._safe_path(core.ROOT, row["path"])
        require(path.stat().st_size == row["size_bytes"] and core._sha256(path) == row["sha256"], "source_digest")
    guard = core._load(root / "official_isolation.json")
    require(
        guard["schema_version"] == "e2e1-official-source-isolation-v1"
        and guard["profile"] == "required_official_live_replan"
        and guard["run_id"] == manifest["run_id"]
        and guard["zero_egress_claimed"] is False
        and guard["official_get_cap"] == 26
        and guard["finalized"] is True
        and guard["app_initialized"] is True
        and guard["server_started"] is True
        and guard["server_stopped"] is True
        and guard["api_key_disabled"] is True
        and guard["actual_adapter"] == "DeterministicCopilotAdapter"
        and guard["effective_adapter"] == "deterministic"
        and guard["sent_provider_calls"] == 0
        and guard["blocked_attempts"] == []
        and guard["failure_code"] is None,
        "isolation_incomplete",
    )
    require(
        guard["guard_boundaries"]
        == [
            "httpx.Client.send",
            "httpx.AsyncClient.send",
            "socket.connect",
            "urllib.request.OpenerDirector.open",
            "socket.getaddrinfo",
            "ssl.SSLContext.wrap_socket",
        ],
        "isolation_boundaries",
    )
    official = guard["official_requests"]
    require(
        len(official) == 26
        and all(type(row["sequence"]) is int for row in official)
        and [row["sequence"] for row in official] == list(range(1, 27))
        and len({row["body_file"] for row in official}) == 26
        and len(guard["official_reads"]) == 4,
        "official_request_universe",
    )
    require(
        all(
            stamp(guard["installed_at"])
            <= stamp(row["started_at"])
            <= stamp(row["completed_at"])
            <= stamp(guard["finalized_at"])
            for row in official
        )
        and stamp(guard["finalized_at"]) <= stamp(manifest["generated_at"]),
        "official_lifecycle",
    )
    junit = ET.parse(root / "pytest_junit.xml").getroot()
    cases = list(junit.iter("testcase"))
    require(
        [row.get("name") for row in cases] == [TEST + "[original]", TEST + "[accepted_child]"]
        and all(row.get("classname") == "tests.product_app.browser.test_official_live_replan" for row in cases)
        and not any(row.tag in {"failure", "error", "skipped"} for row in junit.iter()),
        "native_universe",
    )
    output = (root / "pytest_output.txt").read_text(encoding="utf-8")
    require(re.search(r"\b2 passed in \d+\.\d+s", output) is not None, "pytest_result")
    summaries, request_ids, evaluated = [], [], {}
    guide_contexts, yosemite_outcomes, guide_control_proofs, operation_ids = [], [], [], []
    for context in ("original", "accepted_child"):
        base = root / "official_replan" / context
        trace = core._load(base / "browser_assertions.json")
        require(
            trace["context"] == context
            and trace["assertions_passed"] is True
            and trace["scope"] == "LA_evaluated_and_source_aware_Yosemite_extension"
            and [row["case"] for row in trace["journeys"]] == ["la", "yosemite"],
            "case_scope",
        )
        records = _http(base, manifest["base_url"], statuses=(200, 409))
        posts = [row for row in records if row["method"] == "POST"]
        before, after = (
            core._load(base / name) for name in ("accepted_reference_before.json", "accepted_reference_after.json")
        )
        accepted_reference(before, after, trace, context)
        accepts = [row for row in posts if row["url"].endswith("/accept")]
        require(
            len(accepts) == int(context == "accepted_child") and all(row["phase"] == "baseline" for row in accepts),
            "unexpected_accept",
        )
        plan_ids = {trace["initial"]["active_plan_id"], trace["parent"]["active_plan_id"]}
        labels = ["initial", "parent"]
        if accepts:
            baseline = core._load(base / "baseline_preview.json")
            _proposal(baseline["proposal"], trace["parent"])
            require(
                json.loads(accepts[0]["response_body_utf8"])["result"]["decision"] == before["decision"],
                "baseline_acceptance",
            )
            labels += ["baseline_staged", "baseline_preview", "baseline_accept_ready", "accepted_child"]
        la_child = None
        refused_http = []
        for row in trace["journeys"]:
            label = row["case"]
            parameters = PARAMETERS if label == "la" else YOSEMITE_PARAMETERS
            message = MESSAGE if label == "la" else YOSEMITE_MESSAGE
            require(
                row["context"] == context
                and row["parent"] == trace["parent"]
                and row["initial"] == trace["initial"]
                and row["session_id"] == trace["session_id"]
                and row["assertions_passed"] is True,
                "journey_binding",
            )
            stage = [http for http in posts if http["phase"] == label and http["url"].endswith("/draft/operations")]
            previews = [http for http in posts if http["phase"] == label and http["url"].endswith("/preview")]
            chats = [http for http in posts if http["phase"] == label and http["url"].endswith("/copilot/messages")]
            require(len(stage) == len(previews) == len(chats) == 1, "fresh_ui_request_counts")
            request, events = _stream(chats[0])
            turn = events[-1]["payload"]
            require(
                request["message"] == message
                and turn == core._load(base / (label + "_chat.json"))
                and turn["turn"]["provider"] == "deterministic"
                and turn["turn"]["interpretation"]["state"] == "proposal_ready"
                and len(turn["turn"]["interpretation"]["intents"]) == 1
                and turn["turn"]["interpretation"]["intents"][0]["type"] == "replan_trip"
                and turn["turn"]["interpretation"]["intents"][0]["parameters"] == parameters
                and turn["session"]["draft"] == [],
                "typed_chat",
            )
            staged, stage_result = (json.loads(stage[0][key]) for key in ("request_body_utf8", "response_body_utf8"))
            require(
                set(staged) == {"expected_revision", "type", "target", "parameters", "source", "mutation_id"}
                and set(stage_result) == {"operation", "session", "mutation_receipt"}
                and type(staged["expected_revision"]) is int
                and staged["expected_revision"] == turn["session"]["revision"]
                and re.fullmatch(r"mutation_[0-9a-f]{32}", staged["mutation_id"]) is not None,
                "stage_envelope",
            )
            require(
                stage_result["operation"] == row["operation"]
                and stage_result["session"]["draft"] == [row["operation"]]
                and all(staged[key] == row["operation"][key] for key in ("type", "target", "parameters", "source"))
                and stage_result["mutation_receipt"]
                == {
                    "mutation_id": staged["mutation_id"],
                    "action": "operations",
                    "request_sha256": sha({"action": "operations", "payload": staged}),
                    "expected_revision": staged["expected_revision"],
                    "committed_revision": staged["expected_revision"] + 1,
                }
                and stage_result["session"]["revision"] == staged["expected_revision"] + 1,
                "stage_receipt",
            )
            payload = json.loads(previews[0]["response_body_utf8"])
            require(payload == core._load(base / (label + "_preview.json")), "preview_http")
            key, sources = official_read(root, guard, row, parameters)
            request_ids.append(key)
            operation_ids.append(row["operation"]["operation_id"])
            reloads = [
                json.loads(http["response_body_utf8"])["session"]
                for http in records
                if http["phase"] == label
                and http["method"] == "GET"
                and http["url"].endswith("/api/sessions/" + trace["session_id"])
            ]
            require(
                len(reloads) == 1
                and reloads[0]["draft"] == [row["operation"]]
                and reloads[0]["accepted_plan_id"] == trace["parent"]["active_plan_id"],
                "reload_binding",
            )
            refusal = row["outcome"] == "official_access_refused"
            if refusal:
                yosemite_refusal(
                    row, payload, previews[0]["response_status_code"], sources, reloads[0], trace["guide_controls"]
                )
                require(
                    json.loads((base / "photo_responses.json").read_text(encoding="utf-8")) == [],
                    "refusal_has_no_guide_photo_fetch",
                )
                refused_http.append(previews[0])
                labels.append("yosemite_refusal")
                yosemite_outcomes.append(
                    {
                        "context": context,
                        "outcome": "safe_refusal",
                        "code": "trip_planning_official_access_unresolved",
                        "positive_guide_verified": False,
                    }
                )
            else:
                require(
                    row["outcome"] == "evaluated"
                    and previews[0]["response_status_code"] == 200
                    and reloads[0]["proposal"] == payload["proposal"],
                    "evaluated_outcome",
                )
                require(
                    trip_preview(row, payload, official, root, parameters=parameters) == key
                    and payload["proposal"]["runtime_execution"]["official_sources"] == sources,
                    "trip_reader_binding",
                )
                transition = payload["proposal"]["runtime_execution"]["snapshot_transition"]
                require(
                    transition
                    == {
                        "parent_catalog": before["accepted_plan"]["catalog_snapshot_id"],
                        "parent_context": before["accepted_plan"]["context_snapshot_id"],
                        "child_catalog": payload["proposal"]["runtime_execution"]["planning_bundle"]["plan"][
                            "catalog_snapshot_id"
                        ],
                        "child_context": payload["proposal"]["runtime_execution"]["planning_bundle"]["plan"][
                            "context_snapshot_id"
                        ],
                    },
                    "snapshot_transition",
                )
                evaluated[key] = payload["proposal"]["runtime_execution"]["planning_bundle"]
                plan_ids.add(payload["proposal"]["child_plan_id"])
                labels.append(label + "_preview")
                if label == "la":
                    la_child = payload["proposal"]["child_plan_id"]
                else:
                    require(
                        next(
                            source["park_access"] for source in sources if source["source_id"] == "yosemite_conditions"
                        )
                        == "open_with_hazards",
                        "actual_open_evidence",
                    )
                    photos = json.loads((base / "photo_responses.json").read_text(encoding="utf-8"))
                    guide_proofs(base, row, evaluated[key], trace["guide_controls"], photos)
                    selected = [
                        http for http in posts if http["phase"] == "yosemite" and http["url"].endswith("/selection")
                    ]
                    require(
                        len(selected) == 1
                        and json.loads(selected[0]["request_body_utf8"]) == trace["guide_controls"][1]["request"]
                        and json.loads(selected[0]["response_body_utf8"]) == trace["guide_controls"][1]["response"],
                        "guide_day_actual_HTTP",
                    )
                    guide_contexts.append(context)
                    labels += ["yosemite_guide_open", "yosemite_guide_day"]
                    guide_control_proofs.extend(
                        {
                            "context": context,
                            "binding_id": control["binding_id"],
                            "status": "executed",
                            "artifact": "official_replan/" + context + "/browser_assertions.json",
                            "screenshot": "official_replan/" + context + "/" + control["screenshot"],
                        }
                        for control in trace["guide_controls"]
                    )
                    yosemite_outcomes.append(
                        {"context": context, "outcome": "evaluated_10_day", "positive_guide_verified": True}
                    )
            undo = [http for http in posts if http["phase"] == label + "_undo" and http["url"].endswith("/draft/undo")]
            require(len(undo) == 1, "undo_count")
            prior = (
                trace["guide_controls"][1]["response"]["session"] if label == "yosemite" and not refusal else reloads[0]
            )
            _, undone = undo_mutation_envelope(undo[0], prior["revision"], "official_undo_receipt")
            require(
                undone["undone"] == row["operation"]
                and undone["session"]["draft"] == []
                and undone["session"]["proposal"] is None
                and undone["session"]["accepted_plan_id"] == trace["parent"]["active_plan_id"]
                and identity(row["restored"], trace["parent"]),
                "undo_parent",
            )
            final_reads = [
                json.loads(http["response_body_utf8"])["session"]
                for http in records
                if http["phase"] == label + "_undo"
                and http["method"] == "GET"
                and http["url"].endswith("/api/sessions/" + trace["session_id"])
            ]
            require(
                len(final_reads) == 1
                and final_reads[0]["draft"] == []
                and final_reads[0]["proposal"] is None
                and final_reads[0]["accepted_plan_id"] == trace["parent"]["active_plan_id"],
                "undo_reload",
            )
            require(core._load(base / (label + "_accepted_reference.json")) == before, "intermediate_accepted_pointer")
            labels += [
                label + "_proposal",
                label + "_staged",
                label + "_reload",
                label + "_undo",
                label + "_undo_reload",
            ]
        require(la_child is not None, "LA_evaluation_required")
        require(
            [http for http in records if http["response_status_code"] != 200] == refused_http, "unexpected_HTTP_error"
        )
        errors = core._load(base / "browser_errors.json")
        failures = json.loads((base / "network_failures.json").read_text(encoding="utf-8"))
        require(
            errors["request_failures"] == failures and errors["page_errors"] == [] and errors["browser_denials"] == [],
            "raw_errors",
        )
        refused_urls = {http["url"] for http in refused_http}
        expected = [
            index
            for index, item in enumerate(failures)
            if item["event"] == "http_error"
            and item["method"] == "POST"
            and type(item["http_status"]) is int
            and item["http_status"] == 409
            and item["phase"] == "yosemite"
            and item["url"] in refused_urls
            and item["failure"] is None
        ]
        require(
            len(expected) == len(refused_http)
            and all(
                item["phase"] == "yosemite"
                and item["location"].get("url") in refused_urls
                and "status of 409" in item["text"].lower()
                for item in errors["console_errors"]
            ),
            "declared_refusal_error_binding",
        )
        require(
            all(
                set(failures[index])
                == {
                    "event",
                    "url",
                    "method",
                    "resource_type",
                    "phase",
                    "observed_at",
                    "range",
                    "failure",
                    "http_status",
                }
                and failures[index]["resource_type"] in {"fetch", "xhr"}
                and failures[index]["range"] is None
                and stamp(failures[index]["observed_at"]) is not None
                for index in expected
            ),
            "refusal_raw_shape",
        )
        document = core._load(base / "network_classification.json")
        remaining = [index for index in range(len(failures)) if index not in expected]
        require(
            document["expected_official_refusal_raw_indexes"] == expected
            and document["remaining_raw_indexes"] == remaining,
            "no_network_record_discarded",
        )
        network.verify(
            base,
            manifest["base_url"],
            [failures[index] for index in remaining],
            core._load(base / "rendered_style.json"),
        )
        core._verify_journey_captures(base, labels, plan_ids)
        require((base / "website_journey.webm").stat().st_size > 0, "video_missing")
        summaries.append(
            {
                "context": context,
                "parent_plan_id": trace["parent"]["active_plan_id"],
                "parent_plan_content_hash": trace["parent"]["active_plan_content_hash"],
                "operation_id": trace["journeys"][0]["operation"]["operation_id"],
                "child_plan_id": la_child,
                "test_name": TEST + "[" + context + "]",
                "operation_artifact": "official_replan/" + context + "/browser_assertions.json",
                "preview_artifact": "official_replan/" + context + "/la_preview.json",
            }
        )
    require(
        len(set(request_ids)) == len(set(operation_ids)) == 4
        and {row["request_id"] for row in official} == set(request_ids),
        "operation_isolation",
    )
    caches = sorted((root / "planning_cache").glob("*.json"))
    require(
        {path.stem for path in caches} == {key.removeprefix("trip_request_") for key in evaluated},
        "real_cache_universe",
    )
    for path in caches:
        require(core._load(path) == evaluated["trip_request_" + path.stem], "real_cache_bytes")
    retention = core._load(root / "state_retention.json")
    require(
        retention["server_terminal"] is True
        and {row["retained_path"] for row in retention["files"]} == {"planning_cache/" + path.name for path in caches}
        and all(
            row["sha256"] == row["retained_sha256"] == core._sha256(root / row["retained_path"])
            for row in retention["files"]
        ),
        "generated_output_retention",
    )
    core._verify_runtime_environments(root, {**manifest, "provider_isolation": {"record": guard}})
    guide_verified = guide_contexts == ["original", "accepted_child"]
    return {
        "schema_version": "official-live-replan-verification-v1",
        "verified": True,
        "required_for_full_phase": True,
        "zero_egress_claimed": False,
        "official_GETs": 26,
        "OpenAI_calls": 0,
        "source_inputs": manifest["source_inputs"],
        "cases": summaries,
        "yosemite_outcomes": yosemite_outcomes,
        "guide_positive_verified": guide_verified,
        "guide_control_proofs": guide_control_proofs,
        "guide_gate_status": "POSITIVE_GUIDE_VERIFIED"
        if guide_verified
        else "EXTERNAL_BLOCKED_CURRENT_OFFICIAL_ACCESS",
        "full_phase_completion_claimed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.directory), indent=2))


if __name__ == "__main__":
    main()
