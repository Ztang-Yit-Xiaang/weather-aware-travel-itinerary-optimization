"""Two required official-live journeys, outside the unchanged core72 contract."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from test_chat_runtime_closure_live import _assert_accepted_reference, _identity
from test_e2e1_live_copilot_chat import (
    CHROME,
    _capture_ready,
    _http_record,
    _independent_geometry_hash,
    _map_ack,
    _preserve_browser_evidence,
    _sse_events,
    _write_json,
    expect,
    sync_playwright,
)
from waypoint_ui_fixture import (
    CURRENT_MAP,
    OBSERVE_REAL_MAPS,
    browser_network_record,
    classify_browser_network,
    map_cancellation_policy,
)

ROOT = Path(__file__).resolve().parents[3]
BASE_URL = os.environ.get("PRODUCT_E2E_BASE_URL")
MESSAGE = "我朋友要求我從洛杉磯出發玩加州。"
YOSEMITE_MESSAGE = "我現在時間更充裕了，想多三天去優勝美地玩，幫我安排一下"
YOSEMITE_PARAMETERS = {
    "start_city": None,
    "coastal": False,
    "required_place_ids": ["yosemite_national_park"],
    "excluded_place_ids": [],
    "avoid_regions": [],
    "verify_official": True,
    "max_daily_drive_minutes": 720,
    "additional_yosemite_days": 3,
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


@pytest.mark.skipif(
    not BASE_URL or os.environ.get("PRODUCT_E2E_OFFICIAL_REPLAN_DISPOSABLE") != "1",
    reason="Requires the separately authorized official-live disposable runner",
)
@pytest.mark.parametrize("plan_context", ["original", "accepted_child"])
def test_official_live_replan_preserves_accepted_plan(tmp_path, plan_context):
    from itinerary_system.product_app.copilot import DeterministicCopilotAdapter
    from itinerary_system.product_app.registry import ProductRunRegistry
    from itinerary_system.product_app.service import ProductService

    evidence = Path(os.environ.get("PRODUCT_E2E_OFFICIAL_REPLAN_EVIDENCE_DIR", tmp_path)) / plan_context
    evidence.mkdir(parents=True, exist_ok=False)
    state = Path(os.environ["PRODUCT_E2E_OFFICIAL_REPLAN_STATE_ROOT"])
    observer = ProductService(
        ProductRunRegistry(ROOT, ROOT / "configs/product_app_registry.json"),
        state,
        copilot=DeterministicCopilotAdapter(),
    )
    from itinerary_system.product_app.yosemite_extension import YOSEMITE_POIS

    photo_urls = {row["guide"]["photo"]["url"] for row in YOSEMITE_POIS.values()}
    records, errors, failures, observed = [], [], [], {}
    photo_responses, browser_denials, page_errors = [], [], []
    phase = "initial"
    completed = False
    proof = {
        "context": plan_context,
        "assertions_passed": False,
        "scope": "LA_evaluated_and_source_aware_Yosemite_extension",
        "journeys": [],
        "guide_controls": [],
    }
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(
            headless=True, **({"executable_path": str(CHROME)} if CHROME.is_file() else {})
        )
        context = browser.new_context(viewport={"width": 1440, "height": 900}, record_video_dir=str(evidence / "video"))
        context.add_init_script(OBSERVE_REAL_MAPS)
        context.add_init_script("""(() => {
          window.__officialGuideEvents=[];
          document.addEventListener('click',event=>{
            const button=event.target.closest?.('#open-yosemite-guide,[data-yosemite-day]');
            if(button) window.__officialGuideEvents.push({trusted:event.isTrusted,id:button.id,
              day:button.dataset.yosemiteDay??null,stop:button.dataset.yosemiteStopId??null,
              x:event.clientX,y:event.clientY,at:Date.now()});
          },true);
        })()""")

        def browser_route(route):
            request = route.request
            parsed = urlsplit(request.url)
            if parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost", "::1"}:
                route.continue_()
            elif request.url in photo_urls and request.method == "GET" and request.resource_type == "image":
                route.continue_()
            else:
                browser_denials.append(
                    {
                        "method": request.method,
                        "origin": parsed.scheme + "://" + parsed.netloc,
                        "resource_type": request.resource_type,
                    }
                )
                route.abort()

        context.route("**/*", browser_route)
        page = context.new_page()
        page.on(
            "console",
            lambda item: (
                errors.append({"text": item.text, "location": item.location, "phase": phase})
                if item.type == "error"
                else None
            ),
        )
        page.on("pageerror", lambda item: page_errors.append(str(item)))
        page.on("requestfailed", lambda request: failures.append(browser_network_record(request, phase)))

        def record(response, raw=None):
            if response.url in photo_urls:
                body = response.body()
                name = f"photo_{len(photo_responses) + 1:03d}.body"
                (evidence / name).write_bytes(body)
                photo_responses.append(
                    {
                        "url": response.url,
                        "method": response.request.method,
                        "status": response.status,
                        "resource_type": response.request.resource_type,
                        "file": name,
                        "body_sha256": hashlib.sha256(body).hexdigest(),
                        "body_bytes": len(body),
                        "phase": phase,
                    }
                )
                return
            if response.status >= 400:
                failures.append(browser_network_record(response.request, phase, http_status=response.status))
            if not urlsplit(response.url).path.startswith("/api/") or (
                response.url.endswith("/copilot/messages") and raw is None
            ):
                return
            row = {"phase": phase, **_http_record(response, response_body=raw)}
            name = f"http_{len(records) + 1:03d}.json"
            _write_json(evidence / name, row)
            records.append(
                {
                    "file": name,
                    "phase": phase,
                    "method": row["method"],
                    "url": row["url"],
                    "status": row["response_status_code"],
                }
            )
            if raw is None and response.status == 200:
                body = json.loads(row["response_body_utf8"])
                if isinstance(body, dict):
                    for key in ("session", "workspace"):
                        if key in body:
                            observed[key] = body[key]
                if response.url.endswith("/api/map/config"):
                    observed["configuration"] = body
                    observed["configuration_http"] = name

        page.on("response", record)

        def clickable(control):
            control.scroll_into_view_if_needed()
            state = control.evaluate("""e=>{const r=e.getBoundingClientRect(),x=r.x+r.width/2,y=r.y+r.height/2;
              const hit=document.elementFromPoint(x,y);return {id:e.id,day:e.dataset.yosemiteDay??null,
                stop:e.dataset.yosemiteStopId??null,disabled:e.disabled,hit:hit===e||e.contains(hit),
                rect:{x:r.x,y:r.y,width:r.width,height:r.height}};}""")
            assert state["hit"] and not state["disabled"] and state["rect"]["width"] > 0 and state["rect"]["height"] > 0
            return state

        def chat(message):
            if not page.locator("#copilot-dock").is_visible():
                page.locator("#open-copilot").click()
            expect(page.locator("#copilot-input")).to_be_visible()
            expect(page.locator("#copilot-input")).to_have_attribute("aria-busy", "false")
            expect(page.locator("#copilot-submit")).to_have_attribute("data-mode", "send")
            page.locator("#copilot-input").fill(message)
            with page.expect_response(
                lambda response: response.url.endswith("/copilot/messages"), timeout=30_000
            ) as sent:
                page.locator("#copilot-submit").click()
            assert sent.value.status == 200
            raw = sent.value.text()
            record(sent.value, raw)
            events = _sse_events(raw)
            payload = events[-1]["payload"]
            assert events[-1]["type"] == "turn.completed"
            assert payload["turn"]["provider"] == "deterministic"
            assert payload["turn"]["interpretation"]["state"] == "proposal_ready"
            observed["session"] = payload["session"]
            expect(page.locator("#copilot-input")).to_have_attribute("aria-busy", "false")
            expect(page.locator("#copilot-submit")).to_have_attribute("data-mode", "send")
            return payload

        def stage_and_preview(kind, target, parameters, *, allow_source_refusal=False):
            actions = page.locator(".copilot-proposal-actions").last
            add = actions.get_by_role("button", name="Add to draft", exact=False)
            expect(add).to_be_enabled()
            with page.expect_response(lambda response: response.url.endswith("/draft/operations")) as staged:
                add.click()
            assert staged.value.status == 200
            request, response = staged.value.request.post_data_json, staged.value.json()
            assert {key: request[key] for key in ("type", "target", "parameters", "source")} == {
                "type": kind,
                "target": target,
                "parameters": parameters,
                "source": "copilot",
            }
            assert len(response["session"]["draft"]) == 1
            operation = response["operation"]
            assert response["session"]["draft"] == [operation]
            _capture_ready(page, evidence / (phase + "_staged.png"))
            preview = page.locator(".copilot-proposal-actions").last.get_by_role(
                "button", name="Preview this repair", exact=False
            )
            expect(preview).to_be_enabled()
            with page.expect_response(lambda item: item.url.endswith("/preview"), timeout=90_000) as finished:
                preview.click()
            payload = finished.value.json()
            _write_json(evidence / (phase + "_preview.json"), payload)
            if allow_source_refusal and finished.value.status == 409:
                assert payload == {"detail": "trip_planning_official_access_unresolved"}
                expect(page.locator(".map-stage")).to_have_attribute(
                    "data-preview-state", "PREVIEW_FAILED", timeout=30_000
                )
                return operation, payload, _map_ack(page)
            assert finished.value.status == 200, finished.value.text()
            assert payload["session"]["draft"] == [operation]
            assert payload["proposal"]["state"] == "eligible", payload["proposal"].get("reason")
            expect(page.locator(".map-stage")).to_have_attribute(
                "data-preview-state", "PREVIEW_RENDERED", timeout=45_000
            )
            ack = _map_ack(page)
            proposal = payload["proposal"]
            assert ack["active_plan_id"] == ack["rendered_map_plan_id"] == proposal["child_plan_id"]
            assert ack["active_plan_content_hash"] == proposal["child_plan_content_hash"]
            assert ack["rendered_geometry_hash"] == _independent_geometry_hash(page, proposal["geography_plan"])
            assert set(ack["rendered_marker_ids"]) == {
                item["properties"]["stop_id"] for item in proposal["geography_plan"]["stops"]["features"]
            }
            _capture_ready(page, evidence / (phase + "_preview.png"))
            return operation, payload, ack

        def reference(parent, initial):
            session = observed["session"]
            pointer = observer.acceptance.load_pointer(session["trip_id"])
            accepted = observer.acceptance.plan_repository.load(pointer["accepted_plan_id"]).to_record(
                include_content_hash=True
            )
            original = observer.acceptance.plan_repository.load(pointer["original_plan_id"]).to_record(
                include_content_hash=True
            )
            decision = next(
                (
                    item
                    for item in observer.acceptance.history(session["trip_id"])
                    if item["decision_id"] == pointer["decision_id"]
                ),
                None,
            )
            return _assert_accepted_reference(
                pointer,
                observed["workspace"]["accepted_plan_pointer"],
                session,
                accepted,
                original,
                parent,
                initial,
                decision,
            )

        try:
            with _preserve_browser_evidence(
                context, page, evidence, {"console_errors": errors, "request_failures": failures}
            ):
                page.goto(f"{BASE_URL}/app/itinerary", wait_until="domcontentloaded")
                initial = _map_ack(page)
                _capture_ready(page, evidence / "initial.png")
                if plan_context == "accepted_child":
                    phase = "baseline"
                    chat("Replace Bixby Creek Bridge with Pfeiffer Big Sur State Park.")
                    _, baseline, _ = stage_and_preview(
                        "replace_nearby",
                        "bixby_creek_bridge_viewpoint",
                        {"candidate_id": "pfeiffer_big_sur_state_park"},
                    )
                    page.locator("#close-copilot").click()
                    page.locator('.nav-item[data-route="/app/itinerary"]').click()
                    expect(page.locator("#accept-repair")).to_be_visible()
                    expect(page.locator("#accept-repair")).to_be_enabled()
                    _capture_ready(page, evidence / "baseline_accept_ready.png")
                    with page.expect_response(
                        lambda response: response.url.endswith("/accept"), timeout=60_000
                    ) as accepted:
                        page.locator("#accept-repair").click()
                        dialog = page.get_by_role("dialog", name="Confirm trip decision", exact=True)
                        expect(dialog).to_be_visible()
                        dialog.get_by_role("button", name="Accept repair", exact=True).click()
                    assert accepted.value.status == 200
                    assert accepted.value.json()["session"]["accepted_plan_id"] == baseline["proposal"]["child_plan_id"]
                    page.reload(wait_until="domcontentloaded")
                    expect(page.locator(".map-stage")).to_have_attribute(
                        "data-preview-state", "PARENT_RENDERED", timeout=40_000
                    )
                    _capture_ready(page, evidence / "accepted_child.png")
                parent = _map_ack(page)
                before = reference(parent, initial)
                _write_json(evidence / "accepted_reference_before.json", before)
                _write_json(evidence / "parent_workspace.json", observed["workspace"])
                _capture_ready(page, evidence / "parent.png")
                for label, message, parameters in (
                    ("la", MESSAGE, PARAMETERS),
                    ("yosemite", YOSEMITE_MESSAGE, YOSEMITE_PARAMETERS),
                ):
                    phase = label
                    row = {
                        "context": plan_context,
                        "parent": parent,
                        "initial": initial,
                        "started_at": datetime.now(UTC).isoformat(),
                        "case": label,
                        "assertions_passed": False,
                    }
                    turn = chat(message)
                    intent = turn["turn"]["interpretation"]["intents"]
                    assert (
                        len(intent) == 1
                        and intent[0]["type"] == "replan_trip"
                        and intent[0]["parameters"] == parameters
                    )
                    _write_json(evidence / (label + "_chat.json"), turn)
                    _capture_ready(page, evidence / (label + "_proposal.png"))
                    operation, payload, rendered = stage_and_preview(
                        "replan_trip", "trip", parameters, allow_source_refusal=label == "yosemite"
                    )
                    refused = payload == {"detail": "trip_planning_official_access_unresolved"}
                    row.update(
                        operation=operation,
                        rendered=rendered,
                        session_id=observed["session"]["session_id"],
                        outcome="official_access_refused" if refused else "evaluated",
                    )
                    if refused:
                        assert label == "yosemite" and _identity(rendered) == _identity(parent)
                        expect(page.locator("#open-yosemite-guide")).to_have_count(0)
                        expect(page.locator("#yosemite-guide")).to_have_count(0)
                        row["guide_absence"] = {
                            "open_count": page.locator("#open-yosemite-guide").count(),
                            "guide_count": page.locator("#yosemite-guide").count(),
                            "day_count": page.locator("[data-yosemite-day]").count(),
                            "parent_map": _map_ack(page),
                        }
                        row["guide_status"] = "EXTERNAL_BLOCKED_CURRENT_OFFICIAL_ACCESS"
                        _capture_ready(page, evidence / "yosemite_refusal.png")
                    else:
                        execution = payload["proposal"]["runtime_execution"]
                        assert execution["schema_version"] == "trip-planning-execution-v1"
                        assert execution["evaluation_certificate"]["failures"] == []
                        assert execution["planning_bundle"]["plan"]["parent_plan_id"] == parent["active_plan_id"]
                        assert set(rendered["rendered_marker_ids"]) == set(
                            execution["planning_bundle"]["plan"]["sequence"]
                        )
                    assert reference(parent, initial) == before
                    page.reload(wait_until="domcontentloaded")
                    expected_state = "PREVIEW_FAILED" if refused else "PREVIEW_RENDERED"
                    # A refused proposal is not persisted as a successful preview.
                    if refused:
                        expect(page.locator(".map-stage")).to_have_attribute(
                            "data-preview-state", "PARENT_RENDERED", timeout=40_000
                        )
                        assert _identity(_map_ack(page)) == _identity(parent)
                        assert observed["session"]["proposal"] is None
                    else:
                        expect(page.locator(".map-stage")).to_have_attribute(
                            "data-preview-state", expected_state, timeout=40_000
                        )
                        assert _map_ack(page) == rendered
                    assert observed["session"]["draft"] == [operation]
                    _capture_ready(page, evidence / (label + "_reload.png"))
                    if label == "yosemite" and not refused:
                        guide = page.locator("#yosemite-guide")
                        opening = page.locator("#open-yosemite-guide")
                        expect(opening).to_be_enabled()
                        opening_before = clickable(opening)
                        opening.click()
                        expect(guide).to_be_in_viewport(ratio=0.1)
                        cards = []
                        stops = payload["proposal"]["runtime_execution"]["planning_bundle"]["plan"]["selected_stops"]
                        for stop in (stop for stop in stops if stop.get("guide")):
                            card = guide.locator('[data-yosemite-stop="' + stop["poi_id"] + '"]')
                            expect(card).to_contain_text(stop["guide"]["intro"])
                            expect(card).to_contain_text(stop["guide"]["review_disclosure"])
                            image = card.locator("img")
                            expect(image).to_have_attribute("src", stop["guide"]["photo"]["url"])
                            expect(image).to_have_js_property("complete", True, timeout=30_000)
                            assert image.evaluate("(e)=>e.naturalWidth>0 && e.naturalHeight>0")
                            if not stop["guide"]["visitor_reviews"]:
                                expect(card).to_contain_text("目前未取得可核實的遊客評論。")
                            cards.append(
                                card.evaluate("""e=>({stop:e.dataset.yosemiteStop,text:e.innerText,
                              links:[...e.querySelectorAll('a')].map(a=>a.href),
                              image:{url:e.querySelector('img').currentSrc,alt:e.querySelector('img').alt,
                                width:e.querySelector('img').naturalWidth,height:e.querySelector('img').naturalHeight}})""")
                            )
                        _write_json(evidence / "guide_cards.json", cards)
                        _capture_ready(page, evidence / "yosemite_guide_open.png")
                        proof["guide_controls"].append(
                            {
                                "binding_id": "yosemite_guide_open",
                                "context": plan_context,
                                "before": opening_before,
                                "event": page.evaluate("window.__officialGuideEvents.at(-1)"),
                                "guide_in_viewport": True,
                                "screenshot": "yosemite_guide_open.png",
                            }
                        )
                        target = next(stop for stop in stops if stop["poi_id"] == "yosemite_wawona_history")
                        button = guide.locator(
                            '[data-yosemite-day="'
                            + str(target["day"])
                            + '"][data-yosemite-stop-id="'
                            + target["poi_id"]
                            + '"]'
                        )
                        expect(button).to_be_enabled()
                        day_before = clickable(button)
                        with page.expect_response(lambda response: response.url.endswith("/selection")) as selection:
                            button.click()
                        assert selection.value.status == 200
                        selected = selection.value.json()["session"]
                        assert (
                            selected["selected_day"] == target["day"]
                            and selected["selected_stop_id"] == target["poi_id"]
                        )
                        assert selected["accepted_plan_id"] == parent["active_plan_id"]
                        expect(page.locator("#workspace-content")).to_have_js_property("scrollTop", 0)
                        assert _identity(_map_ack(page)) == _identity(rendered)
                        _capture_ready(page, evidence / "yosemite_guide_day.png")
                        proof["guide_controls"].append(
                            {
                                "binding_id": "yosemite_guide_day",
                                "context": plan_context,
                                "before": day_before,
                                "event": page.evaluate("window.__officialGuideEvents.at(-1)"),
                                "request": selection.value.request.post_data_json,
                                "response": selection.value.json(),
                                "map": _map_ack(page),
                                "screenshot": "yosemite_guide_day.png",
                            }
                        )
                        row["guide_status"] = "POSITIVE_GUIDE_VERIFIED"
                    phase = label + "_undo"
                    undo = page.locator("#inline-undo")
                    expect(undo).to_be_enabled()
                    with page.expect_response(lambda response: response.url.endswith("/draft/undo")) as undone:
                        undo.click()
                    assert undone.value.status == 200 and undone.value.json()["undone"] == operation
                    assert undone.value.json()["session"]["draft"] == []
                    expect(page.locator(".map-stage")).to_have_attribute(
                        "data-preview-state", "PARENT_RENDERED", timeout=30_000
                    )
                    restored = _map_ack(page)
                    assert _identity(restored) == _identity(parent)
                    assert reference(parent, initial) == before
                    _capture_ready(page, evidence / (label + "_undo.png"))
                    page.reload(wait_until="domcontentloaded")
                    expect(page.locator(".map-stage")).to_have_attribute(
                        "data-preview-state", "PARENT_RENDERED", timeout=40_000
                    )
                    assert _identity(_map_ack(page)) == _identity(parent)
                    assert observed["session"]["draft"] == [] and observed["session"]["proposal"] is None
                    _capture_ready(page, evidence / (label + "_undo_reload.png"))
                    row.update(restored=restored, completed_at=datetime.now(UTC).isoformat(), assertions_passed=True)
                    proof["journeys"].append(row)
                    _write_json(evidence / (label + "_accepted_reference.json"), reference(parent, initial))
                after = reference(parent, initial)
                assert after == before
                _write_json(evidence / "accepted_reference_after.json", after)
                style = page.evaluate(CURRENT_MAP + ".getStyle()")
                policy = map_cancellation_policy(observed["configuration"], style)
                _write_json(evidence / "rendered_style.json", style)
                proof.update(parent=parent, initial=initial, session_id=observed["session"]["session_id"])
                proof["completed_at"] = datetime.now(UTC).isoformat()
                completed = True
        finally:
            _write_json(evidence / "http_index.json", records)
            _write_json(
                evidence / "browser_errors.json",
                {
                    "console_errors": errors,
                    "page_errors": page_errors,
                    "browser_denials": browser_denials,
                    "request_failures": failures,
                },
            )
            _write_json(evidence / "photo_responses.json", photo_responses)
            _write_json(evidence / "network_failures.json", failures)
            proof["assertions_passed"] = False
            _write_json(evidence / "browser_assertions.json", proof)
            browser.close()
        assert completed and not page_errors and not browser_denials
        refusals = [
            row
            for row in records
            if row["phase"] == "yosemite" and row["url"].endswith("/preview") and row["status"] == 409
        ]
        refusal_urls = {row["url"] for row in refusals}
        expected = [
            index
            for index, row in enumerate(failures)
            if row["event"] == "http_error"
            and row["method"] == "POST"
            and row["http_status"] == 409
            and row["phase"] == "yosemite"
            and row["url"] in refusal_urls
        ]
        assert len(expected) == len(refusals)
        assert all(
            item["phase"] == "yosemite"
            and item["location"].get("url") in refusal_urls
            and "status of 409" in item["text"].lower()
            for item in errors
        )
        retained = [row for index, row in enumerate(failures) if index not in expected]
        network = classify_browser_network(retained, policy)
        _write_json(
            evidence / "network_classification.json",
            {
                "map_configuration_http_file": observed["configuration_http"],
                "expected_official_refusal_raw_indexes": expected,
                "remaining_raw_indexes": [i for i in range(len(failures)) if i not in expected],
                **network,
            },
        )
        assert network["blocking_failure_indexes"] == []
        proof["assertions_passed"] = True
        _write_json(evidence / "browser_assertions.json", proof)
