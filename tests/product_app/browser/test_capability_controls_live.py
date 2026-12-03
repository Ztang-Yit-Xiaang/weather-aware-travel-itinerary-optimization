"""Real controls prove draft-only semantics, disabled options, and family rejection.

One ordinary disposable server, two ordered cases. The accepted-child case builds
its baseline through actual Replace, Preview, Accept, and Reload controls.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

import pytest

pytest.importorskip("playwright.sync_api")
from test_e2e1_live_copilot_chat import (
    CHROME,
    _capture_ready,
    _hide_interest_layer,
    _http_record,
    _map_ack,
    _open_visit_details,
    _preserve_browser_evidence,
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
TARGET = "griffith_observatory"
ROUTE_LEG = "leg_portola_hotel_monterey_stearns_wharf"

CONDITIONAL_DELIVERY_FAULTS = r"""(() => {
  const nativeFetch = window.fetch.bind(window);
  window.__binaryResponseCaptures = [];
  const original = async (...args) => {
    const url = new URL(typeof args[0] === 'string' ? args[0] : args[0].url, location.href);
    const method = (args[1]?.method || args[0]?.method || 'GET').toUpperCase();
    const requested_at = new Date().toISOString();
    const response = await nativeFetch(...args);
    if (url.origin === location.origin && method === 'GET' && url.pathname.endsWith('/evidence-bundle')) {
      const clone = response.clone();
      const row = {schema_version:'browser-response-clone-v1', phase:window.__binaryCapturePhase,
        page_role:window.__binaryCapturePageRole, method, url:url.href, response_url:response.url,
        response_status_code:response.status, content_type:response.headers.get('content-type'),
        response_substituted:false, requested_at, headers_at:new Date().toISOString()};
      window.__binaryResponseCaptures.push(row);
      clone.arrayBuffer().then(async bytes => {
        row.response_body_bytes = bytes.byteLength;
        row.response_body_sha256 = [...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))]
          .map(value=>value.toString(16).padStart(2,'0')).join('');
        row.completed_at = new Date().toISOString();
      }).catch(error=>{row.error=String(error);});
    }
    return response;
  };
  const state = window.__conditionalDelivery = {armed:null, calls:[]};
  const now = () => new Date().toISOString();
  window.__conditionalJournalWrites = [];
  const store = Storage.prototype.setItem;
  Storage.prototype.setItem = function(key,value) {
    const result = store.call(this,key,value);
    if (key==='itinerary-repair-copilot.pending-mutation.v1'
        || key.startsWith('itinerary-repair-copilot.pending-mutation.v1:')) {
      window.__conditionalJournalWrites.push({key,raw:value,at:now(),
        storage:this===sessionStorage?'sessionStorage':'localStorage'});
    }
    return result;
  };
  window.__armConditionalDelivery = specification => {
    if (state.armed || !['before_send','before_body'].includes(specification.boundary)
        || !['GET','POST'].includes(specification.method)
        || !/^\/api\/sessions\/[a-zA-Z0-9_-]+(?:\/selection|\/draft\/impact-preview|\/map\/interest-regions)?$/.test(specification.path)) {
      throw new Error('invalid bounded delivery fault');
    }
    state.armed = {...specification, armed_at:now()};
  };
  window.fetch = async (...args) => {
    const url = new URL(typeof args[0] === 'string' ? args[0] : args[0].url, location.href);
    const method = (args[1]?.method || args[0]?.method || 'GET').toUpperCase();
    const specification = state.armed;
    if (!specification || url.origin !== location.origin
        || url.pathname !== specification.path || method !== specification.method) return original(...args);
    state.armed = null;
    const row = {...specification, url:url.href, request_body_utf8:args[1]?.body || '',
      requested_at:now(), dispatch_at:null, response_status:null, response_body_utf8:null,
      body_completed_at:null, application_json_read_at:null, failed_at:null,
      response_substituted:false};
    state.calls.push(row);
    if (specification.boundary === 'before_send') {
      row.failed_at = now();
      throw new TypeError('Recorded test-only failure before dispatch');
    }
    row.dispatch_at = now();
    const response = await original(...args);
    row.response_status = response.status;
    row.response_body_utf8 = await response.clone().text();
    row.body_completed_at = now();
    response.json = async () => {
      row.application_json_read_at = now();
      row.failed_at = now();
      throw new TypeError('Recorded test-only failure before application JSON consumption');
    };
    return response;
  };
})();"""


def map_identity(ack):
    return {key: value for key, value in ack.items() if key != "preview_state"}


@pytest.mark.skipif(
    not BASE_URL or os.environ.get("PRODUCT_E2E_CAPABILITY_CONTROLS_DISPOSABLE") != "1",
    reason="Requires a fresh deterministic capability-controls server; never attach to user state",
)
@pytest.mark.parametrize("plan_context", ["original", "accepted_child"])
def test_real_control_variants_preserve_draft_only_and_disabled_semantics(tmp_path, plan_context):
    sys.path.insert(0, str(ROOT / "scripts"))
    from e2e1_interaction_coverage import required_variants

    evidence = Path(os.environ.get("PRODUCT_E2E_CAPABILITY_CONTROLS_EVIDENCE_DIR", tmp_path)) / plan_context
    evidence.mkdir(parents=True, exist_ok=False)
    registry = json.loads((ROOT / "configs/e2e1_interaction_coverage.json").read_text(encoding="utf-8"))
    http, operations, inventory, disabled, combinations, errors, failures = [], [], [], [], [], [], []
    binary_http, source_http, source_http_records, auth_requests, availability = [], {}, [], [], []
    browser_blocked, wire_sessions = [], {"primary": [], "secondary": []}
    request_phases = {}
    general_inventory, general_journeys, prior_general_events = [], [], []
    responsive_journeys, control_actions = [], []
    bindings = registry["source_bindings"] + registry["native_controls"]
    observed = {}
    map_configuration = None
    map_configuration_http_file = None
    network_policy = None
    phase = "initial"
    inventory_batch_verified = False
    state_root = Path(os.environ["PRODUCT_E2E_CAPABILITY_CONTROLS_STATE_ROOT"]).resolve(strict=True)
    assert state_root.name == "state" and urlsplit(BASE_URL).hostname in {"127.0.0.1", "localhost"}
    assert state_root.is_relative_to((ROOT / "tmp").resolve()) and state_root.parent.name.startswith("e2e1-run-")
    provider_gate = state_root / "nearby_places" / "provider.json"
    assert not provider_gate.is_symlink() and provider_gate.resolve().is_relative_to(state_root)
    original_gate = provider_gate.read_bytes() if provider_gate.exists() else None
    fault_gate = json.dumps({"next_attempt_at": time.time() + 7200, "error_code": "nearby_refresh_cooldown"}).encode()
    provider_fixture = {
        "schema_version": "task-private-nearby-cooldown-v1",
        "context": plan_context,
        "state_root": str(state_root),
        "path": str(provider_gate),
        "base_url": BASE_URL,
        "disposable_server_flag": os.environ["PRODUCT_E2E_CAPABILITY_CONTROLS_DISPOSABLE"],
        "original_utf8": original_gate.decode() if original_gate is not None else None,
        "original_sha256": hashlib.sha256(original_gate).hexdigest() if original_gate is not None else None,
        "fault_utf8": fault_gate.decode(),
        "fault_sha256": hashlib.sha256(fault_gate).hexdigest(),
        "installed_at": None,
        "restored_at": None,
        "restored_sha256": None,
        "scope": "Only the isolated server's provider cooldown; no POI/API response substitution or online call.",
    }
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(
            headless=True, **({"executable_path": str(CHROME)} if CHROME.is_file() else {})
        )
        context = browser.new_context(viewport={"width": 1440, "height": 900})

        def restrict_browser_request(route):
            url = urlsplit(route.request.url)
            if url.scheme in {"http", "https"} and url.hostname in {"localhost", "127.0.0.1", "::1"}:
                route.continue_()
            else:
                browser_blocked.append(
                    {
                        "phase": phase,
                        "method": route.request.method,
                        "origin": f"{url.scheme}://{url.netloc}",
                        "path": url.path,
                        "at": datetime.now(UTC).isoformat(),
                        "request_body_or_headers_persisted": False,
                    }
                )
                route.abort("blockedbyclient")

        context.route("**/*", restrict_browser_request)
        context.add_init_script(OBSERVE_REAL_MAPS)
        from control_action_fixture import (
            OBSERVE_CONTROL_ACTIONS,
            after_action,
            before_action,
            select_native_option,
        )

        context.add_init_script(OBSERVE_CONTROL_ACTIONS)
        context.add_init_script(CONDITIONAL_DELIVERY_FAULTS)
        # Read-only capture records real trusted DOM input. Inventory presence is
        # kept separate from a completed semantic journey and never credits it.
        context.add_init_script(
            """(() => {
          const bindings = __BINDINGS__;
          window.__controlReceiptEvents = [];
          for (const type of ['click','change','submit']) document.addEventListener(type,event => {
            const target = event.target;
            if (!(target instanceof Element)) return;
            window.__controlReceiptEvents.push({type, trusted:event.isTrusted, at:Date.now(),
              path:location.pathname, target_tag:target.tagName.toLowerCase(), target_id:target.id,
              ancestors:[target,...Array.from((function*(){let p=target.parentElement;
                while(p){yield p;p=p.parentElement;}})())].map(e=>({tag:e.tagName.toLowerCase(),id:e.id,
                  classes:[...e.classList],attributes:Object.fromEntries([...e.attributes].map(a=>[a.name,a.value]))})),
              matches:bindings.flatMap(binding=>binding.event===type ? binding.selectors.filter(selector=>target.closest(selector))
                .map(selector=>({binding_id:binding.binding_id,selector})) : []),
              text:target.textContent.trim(), value:target.value ?? null});
          },true);
        })();""".replace("__BINDINGS__", json.dumps(bindings))
        )
        page = context.new_page()
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
        page.on("requestfailed", lambda request: failures.append(browser_network_record(request, phase)))

        def record(response, page_role="primary"):
            nonlocal map_configuration, map_configuration_http_file
            if response.status >= 400:
                failures.append(browser_network_record(response.request, phase, http_status=response.status))
            path = urlsplit(response.url).path
            if path in {
                "/static/js/app.js",
                "/static/js/deployment.js",
                "/static/js/deployment-client.js",
            }:
                row = {
                    "page_role": page_role,
                    "source_path": f"src/itinerary_system/product_app{path}",
                    **(
                        _http_record(response)
                        if response.status == 200
                        else {
                            "method": response.request.method,
                            "url": response.url,
                            "response_status_code": response.status,
                            "response_body_utf8": None,
                            "response_body_sha256": None,
                        }
                    ),
                }
                row["schema_version"] = "e2e1-served-source-http-v1"
                name = f"source_http_{len(source_http_records) + 1:03d}.json"
                _write_json(evidence / name, row)
                if response.status == 200:
                    source_http[path] = name
                source_http_records.append({"file": name, "path": path, "page_role": page_role})
                _write_json(
                    evidence / "source_http_index.json", {"latest": source_http, "records": source_http_records}
                )
                return
            if not path.startswith("/api/"):
                return
            if path.endswith("/evidence-bundle"):
                name = f"binary_http_{len(binary_http) + 1:03d}.json"
                row = {
                    "schema_version": "e2e1-binary-download-http-v2",
                    "phase": request_phases[response.request],
                    "page_role": page_role,
                    "method": response.request.method,
                    "url": response.url,
                    "response_status_code": response.status,
                    "content_type": response.headers.get("content-type"),
                    "body_observation_file": None,
                    "response_body_sha256": None,
                    "response_body_bytes": None,
                    "authorization_persisted": False,
                    "session_token_persisted": False,
                }
                _write_json(evidence / name, row)
                binary_http.append({"file": name, **row})
                _write_json(evidence / "binary_http_index.json", binary_http)
                return
            row = {"phase": request_phases[response.request], "page_role": page_role, **_http_record(response)}
            name = f"http_{len(http) + 1:03d}.json"
            _write_json(evidence / name, row)
            http.append(
                {
                    "file": name,
                    "phase": row["phase"],
                    "method": row["method"],
                    "url": row["url"],
                    "status": row["response_status_code"],
                }
            )
            if row["response_status_code"] == 200:
                payload = json.loads(row["response_body_utf8"])
                if response.url == f"{BASE_URL}/api/map/config":
                    assert map_configuration is None or payload == map_configuration, (
                        "Map configuration changed during the journey"
                    )
                    map_configuration, map_configuration_http_file = payload, name
                if isinstance(payload, dict):
                    if "session" in payload:
                        wire_sessions[page_role].append({"file": name, "session": payload["session"]})
                    for key in ("workspace", "session"):
                        if key in payload and page_role == "primary":
                            observed[key] = payload[key]
                            if key == "workspace":
                                observed["workspace_file"] = name
                    if path.endswith("/workspace") and row["method"] == "GET" and page_role == "primary":
                        observed["workspace"] = payload
                        observed["workspace_file"] = name
                    if row["url"].endswith("/draft/impact-preview") and page_role == "primary":
                        observed["impact"] = payload
                    if path.endswith("/map/interest-regions"):
                        observed["interest"] = payload
                        observed["interest_file"] = name

        def record_request(request):
            if urlsplit(request.url).path.startswith("/api/"):
                request_phases[request] = phase
            if "/auth/v1/" in urlsplit(request.url).path:
                auth_requests.append(
                    {
                        "path": urlsplit(request.url).path,
                        "method": request.method,
                        "at": datetime.now(UTC).isoformat(),
                        "request_body_or_headers_persisted": False,
                    }
                )

        page.on("response", record)
        page.on("request", record_request)

        def expand(details):
            if details.get_attribute("open") is None:
                details.locator(":scope > summary").click()

        def wait_selected(response):
            assert response.status == 200, response.text()
            session = response.json()["session"]
            for _ in range(600):
                if observed.get("impact", {}).get("session_revision") == session["revision"]:
                    break
                page.wait_for_timeout(50)
            assert observed.get("impact", {}).get("session_revision") == session["revision"]
            expect(page.locator(f'.day-card[data-day="{session["selected_day"]}"]')).to_have_attribute(
                "aria-pressed", "true"
            )
            assert map_identity(_map_ack(page)) == map_identity(parent)

        def open_stop(day=7):
            if page.locator("#map-edit-dialog").is_visible():
                page.locator("#close-map-edit").click()
            with page.expect_response(
                lambda response: (
                    response.url.endswith("/selection") and response.request.post_data_json.get("selected_day") == day
                )
            ) as selected:
                page.locator(f'.day-card[data-day="{day}"]').click()
            wait_selected(selected.value)
            page.locator("#map-edit-button").click()
            _map_ack(page)
            _open_visit_details(page)
            page.locator("#inspect-edit-stop").click()
            expect(page.locator('[data-editor-kind="stop"]')).to_be_visible()

        def form(kind):
            selected = page.locator(f'[data-typed-operation="{kind}"]')
            details = selected.locator("xpath=ancestor::details[1]")
            if details.count():
                expand(details)
            expect(selected).to_be_visible()
            return selected

        def legacy():
            expand(page.locator(".legacy-edit-controls"))

        def count_mutations(suffix):
            return sum(row["method"] == "POST" and row["url"].endswith(suffix) for row in http)

        def take_inventory(label):
            take_general_inventory(label)
            for mapping in registry["rows"]:
                if plan_context not in mapping["contexts"]:
                    continue
                query = ", ".join(part.strip() for part in mapping["selector"].split(";"))
                controls = page.locator(query).evaluate_all("""elements => elements.map(element => ({
                  tag:element.tagName.toLowerCase(),id:element.id,disabled:element.matches(':disabled'),
                  visible:!!(element.offsetWidth || element.offsetHeight || element.getClientRects().length),
                  label:element.getAttribute('aria-label') || element.textContent.trim(),title:element.title,
                  form_operation:element.closest('[data-typed-operation]')?.dataset.typedOperation || null,
                  options:[...element.closest('form')?.querySelectorAll('select') || []].map(select => ({
                    name:select.name,value:select.value,options:[...select.options].map(option => ({
                      value:option.value,label:option.textContent,disabled:option.disabled,selected:option.selected}))}))
                }))""")
                inventory.append(
                    {
                        "phase": label,
                        "context": plan_context,
                        "action_id": mapping["action_id"],
                        "operation": mapping["operation"],
                        "capability_group": mapping["capability_group"],
                        "selector": mapping["selector"],
                        "actual_dom_query": query,
                        "controls": controls,
                        "observed_count": len(controls),
                    }
                )
            _write_json(
                evidence / "runtime_control_inventory.json",
                {
                    "schema_version": "runtime-control-inventory-v1",
                    "context": plan_context,
                    "observations": inventory,
                    "absent_controls_are_not_claimed_tested": True,
                },
            )

        def take_general_inventory(label):
            nonlocal inventory_batch_verified
            projection = """element => ({
                      tag:element.tagName.toLowerCase(),id:element.id,
                      disabled:element.matches(':disabled'), aria_disabled:element.getAttribute('aria-disabled'),
                      visible:!!(element.offsetWidth || element.offsetHeight || element.getClientRects().length)
                        && getComputedStyle(element).visibility !== 'hidden',
                      label:element.getAttribute('aria-label') || element.textContent.trim(),
                      attributes:Object.fromEntries([...element.attributes].map(a=>[a.name,a.value]))
                    })"""
            ordinary = None
            if not inventory_batch_verified:
                ordinary = [
                    {
                        "binding_id": mapping["binding_id"],
                        "selector": selector,
                        "controls": page.locator(selector).evaluate_all("elements=>elements.map(" + projection + ")"),
                    }
                    for mapping in bindings
                    for selector in mapping["selectors"]
                ]
            batch = page.evaluate(
                "bindings=>{const project=" + projection + ";return bindings.flatMap(mapping=>"
                "mapping.selectors.map(selector=>({binding_id:mapping.binding_id,selector,"
                "controls:Array.from(document.querySelectorAll(selector),project)})));}",
                bindings,
            )
            if not inventory_batch_verified:
                _write_json(
                    evidence / "inventory-batch-equivalence.json",
                    {
                        "context": plan_context,
                        "phase": label,
                        "ordinary": ordinary,
                        "batched": batch,
                        "equal": ordinary == batch,
                        "scope": "Actual read-only DOM projections; no actions or outputs replaced",
                    },
                )
                assert ordinary == batch, "Batched inventory must preserve every actual selector and field"
                inventory_batch_verified = True
            for item in batch:
                general_inventory.append(
                    {
                        "phase": label,
                        "context": plan_context,
                        **item,
                        "observed_count": len(item["controls"]),
                        "path": urlsplit(page.url).path,
                        "viewport": page.viewport_size,
                    }
                )
            _write_json(
                evidence / "general_control_inventory.json",
                {
                    "schema_version": "general-control-inventory-v1",
                    "context": plan_context,
                    "observations": general_inventory,
                    "presence_is_not_execution": True,
                    "absent_is_not_unsupported": True,
                },
            )

        def settled_surface():
            route = urlsplit(page.url).path
            if route in {"/app/itinerary", "/app/map"}:
                _map_ack(page)
            if route == "/app/compare":
                expect(page.locator("[data-compare-workspace]")).to_be_visible(timeout=45_000)
                page.wait_for_function(
                    """() => {
                  const maps=[...document.querySelectorAll('[data-compare-map-canvas]')].filter(e=>e.getClientRects().length);
                  return maps.length>0 && maps.every(e=>e.dataset.mapReady==='true' && Number(e.dataset.mapTileCoverage)>=.95);
                }""",
                    timeout=45_000,
                )

        def client_session():
            chips = page.locator("#context-chips span").all_text_contents()
            matches = [match for text in chips if (match := re.fullmatch(r"Revision (\d+)", text))]
            assert len(matches) == 1, f"Primary application must render one actual revision: {chips!r}"
            revision = int(matches[0][1])
            candidates = [row for row in wire_sessions["primary"] if row["session"]["revision"] == revision]
            assert candidates, "Primary DOM revision must match a primary-page HTTP session"
            return json.loads(json.dumps(candidates[-1]["session"]))

        def read_only_surface():
            value = page.evaluate(
                """() => {
              const visible = e => !!e && !!e.getClientRects().length && getComputedStyle(e).visibility!=='hidden';
              const field = id => document.getElementById(id)?.value ?? null;
              const map = """
                + CURRENT_MAP
                + """;
              const style = map?.getStyle();
              const relevant = name => name.startsWith('interest-') || name==='v2-exploratory-pin';
              return {
                path:location.pathname,
                context_chips:document.querySelector('#context-chips')?.textContent??null,
                context_chip_values:[...document.querySelectorAll('#context-chips span')].map(e=>e.textContent),
                selected_day:document.querySelector('.day-card[aria-pressed=true]')?.dataset.day??null,
                draft_count_text:document.querySelector('.draft-bar strong')?.textContent??null,
                layer_pressed:document.querySelector('#map-interest-button')?.getAttribute('aria-pressed') ?? null,
                panel_visible:visible(document.querySelector('.interest-region-panel')),
                preference:field('interest-preference'), mass:field('interest-mass-level'),
                area:field('interest-search-area'), radius:field('interest-radius'),
                scope:field('interest-place-scope'), selected_place:field('interest-place-selector'),
                focused_element_id:document.activeElement?.id ?? null,
                status:document.querySelector('.interest-region-status')?.textContent ?? null,
                disclosure:[...document.querySelectorAll('.interest-place-source,.interest-region-caveat')]
                  .map(e=>e.textContent),
                selected_place_detail:document.querySelector('.interest-place-detail')?.textContent ?? null,
                visible_place_ids:[...document.querySelectorAll('#interest-place-results [data-interest-place]')]
                  .filter(visible).map(e=>e.dataset.interestPlace),
                impact:{retry_visible:visible(document.querySelector('[data-retry-draft-impact]')),
                  text:document.querySelector('#typed-edit-surface .typed-impact')?.textContent??null},
                destination_stop:document.querySelector('#map-context-title')?.textContent ?? null,
                destination_tab:document.querySelector('[data-destination-tab][aria-selected=true]')?.dataset.destinationTab ?? null,
                destination_expanded:document.querySelector('#expand-destination-details')?.getAttribute('aria-expanded') ?? null,
                destination_panels:[...document.querySelectorAll('.destination-content [role=tabpanel]')]
                  .map(e=>({id:e.id,hidden:e.hidden,visible:visible(e)})),
                recovery:{visible:visible(document.querySelector('#mutation-recovery-banner')),
                  text:document.querySelector('#mutation-recovery-banner')?.textContent ?? null,
                  buttons:[...document.querySelectorAll('#mutation-recovery-banner button')]
                    .map(e=>({attributes:Object.fromEntries([...e.attributes].map(a=>[a.name,a.value])),
                      text:e.textContent,visible:visible(e),disabled:e.disabled}))},
                sources:Object.fromEntries(Object.entries(style?.sources || {}).filter(([name])=>relevant(name))),
                layers:(style?.layers || []).filter(layer=>relevant(layer.id)),
                camera:map?{center:map.getCenter().toArray(),zoom:map.getZoom()}:null,
                evidence:document.querySelector('[data-evidence-plan-id]')?
                  {...document.querySelector('[data-evidence-plan-id]').dataset}:null,
              };
            }"""
            )
            value["map_ack"] = _map_ack(page) if page.locator("#geographic-map").count() else None
            value["session"] = client_session()
            value["map_source_capture_schema"] = "map-style-data-files-v1"
            value["source_data_files"] = {}
            for source_id, source in value["sources"].items():
                if source.get("type") != "geojson" or not isinstance(source.get("data"), dict):
                    continue
                raw = json.dumps(
                    source.pop("data"), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
                ).encode("utf-8")
                digest = hashlib.sha256(raw).hexdigest()
                name = f"mapdata_{digest[:24]}.json"
                target = evidence / name
                if target.exists():
                    assert not target.is_symlink() and target.read_bytes() == raw, (
                        "Map-data hash collision or changed capture"
                    )
                else:
                    target.write_bytes(raw)
                value["source_data_files"][source_id] = {"file": name, "sha256": digest, "bytes": len(raw)}
            return value

        def compact_workspace_receipt(binding_id, workspace):
            if binding_id.startswith("evidence_back_"):
                return {"alternative_evidence": workspace["alternative_evidence"]}
            if binding_id not in {
                "select_day",
                "text_select_stop",
                "text_select_leg",
                "candidate_select",
                "compare_select",
            }:
                return None
            plans = []
            for plan in workspace["geography"]["plans"]:
                plans.append({key: plan[key] for key in ("plan_id", "content_hash", "stops", "validated_legs")})
            return {
                "geography": {"plans": plans},
                "alternatives": [
                    {"plan_id": row["plan_id"], "plan_content_hash": row["plan_content_hash"]}
                    for row in workspace["alternatives"]
                ],
                "draft_capabilities": {"candidate_choices": workspace["draft_capabilities"]["candidate_choices"]},
            }

        def general_action(
            binding_id,
            selector,
            outcome,
            *,
            select_value=None,
            variant="default",
            target_selector=None,
            allow_draft=False,
        ):
            nonlocal phase
            if binding_id == "evidence_download":
                http_start = len(http)
                workspace_before = json.loads(json.dumps(observed["workspace"]))
                workspace_before_http_file = observed["workspace_file"]
            phase = "general_" + binding_id + "_" + str(len(general_journeys))
            control = page.locator(target_selector or selector)
            expect(control).to_be_visible()
            expect(control).to_be_enabled()
            take_general_inventory(phase + "_before")
            event_start = page.evaluate("window.__controlReceiptEvents.length")
            if binding_id != "evidence_download":
                http_start = len(http)
                workspace_before = compact_workspace_receipt(binding_id, observed["workspace"])
            input_attributes = control.evaluate("e=>Object.fromEntries([...e.attributes].map(a=>[a.name,a.value]))")
            session_before = client_session()
            evidence_before = (
                page.locator("#workspace-content").evaluate("""e=>({
              heading:e.querySelector('h2')?.textContent,
              evidence:[...e.querySelectorAll('[data-evidence-plan-id]')].map(p=>({...p.dataset})),
              code:e.querySelector('code')?.textContent??null
            })""")
                if binding_id.startswith("evidence_back_")
                else None
            )
            selection = None
            selected_plan = None
            if binding_id in {"compare_choose", "context_choose"}:
                selected_id = page.locator('[data-compare-option][aria-pressed="true"]').get_attribute(
                    "data-compare-option"
                )
                selected_plan = next(
                    plan for plan in observed["workspace"]["geography"]["plans"] if plan["plan_id"] == selected_id
                )
            if binding_id in {
                "select_day",
                "text_select_stop",
                "text_select_leg",
                "candidate_select",
                "compare_select",
            }:
                with page.expect_response(
                    lambda response: response.url.endswith("/selection") and response.request.method == "POST"
                ) as changed:
                    if select_value is None:
                        control.click()
                    elif binding_id == "candidate_select":
                        options = control.locator("option").evaluate_all("elements=>elements.map(option=>option.value)")
                        assert options[-1] == select_value, (
                            "Case requires the alternate candidate to be the final native option"
                        )
                        control.press("End")
                    else:
                        control.select_option(select_value)
                assert changed.value.status == 200, changed.value.text()
                selection = {"request": changed.value.request.post_data_json, "response": changed.value.json()}
                if binding_id != "compare_select":
                    wait_selected(changed.value)
                else:
                    expect(page.locator(target_selector)).to_have_attribute("aria-pressed", "true")
                assert observed["session"] == selection["response"]["session"]
            elif binding_id == "evidence_download":
                page.evaluate(
                    "phase=>{window.__binaryCapturePhase=phase;window.__binaryCapturePageRole='primary';}", phase
                )
                binary_start = len(binary_http)
                with page.expect_download() as pending_download:
                    control.click()
                download = pending_download.value
                download_file = f"selected_evidence_{len(binary_http):03d}.zip"
                download.save_as(evidence / download_file)
                download_completed_at = datetime.now(UTC).isoformat()
                assert len(binary_http) == binary_start + 1 and binary_http[-1]["response_status_code"] == 200
                page.wait_for_function(
                    "phase=>window.__binaryResponseCaptures.some(row=>row.phase===phase && (row.completed_at||row.error))",
                    arg=phase,
                )
                captures = page.evaluate("phase=>window.__binaryResponseCaptures.filter(row=>row.phase===phase)", phase)
                assert len(captures) == 1 and "error" not in captures[0]
                body = captures[0]
                assert all(
                    body[key] == binary_http[-1][key]
                    for key in ("phase", "page_role", "method", "url", "response_status_code", "content_type")
                )
                assert body["response_url"] == body["url"] and body["response_substituted"] is False
                body_file = f"binary_body_{len(binary_http):03d}.json"
                _write_json(evidence / body_file, body)
                binary_http[-1].update(
                    body_observation_file=body_file,
                    response_body_sha256=body["response_body_sha256"],
                    response_body_bytes=body["response_body_bytes"],
                )
                _write_json(
                    evidence / binary_http[-1]["file"],
                    {key: value for key, value in binary_http[-1].items() if key != "file"},
                )
                _write_json(evidence / "binary_http_index.json", binary_http)
                raw = (evidence / download_file).read_bytes()
                assert hashlib.sha256(raw).hexdigest() == binary_http[-1]["response_body_sha256"]
                assert len(raw) == binary_http[-1]["response_body_bytes"]
                observed["download"] = {
                    "response_metadata_file": binary_http[-1]["file"],
                    "download_file": download_file,
                    "download_sha256": hashlib.sha256(raw).hexdigest(),
                    "download_bytes": len(raw),
                    "download_name": download.suggested_filename,
                    "download_completed_at": download_completed_at,
                    "capture_finalized_at": datetime.now(UTC).isoformat(),
                    "workspace_before_http_file": workspace_before_http_file,
                    "http_before_action_count": http_start,
                }
            elif select_value is None:
                control.click()
            elif binding_id == "destination_day_select":
                options = control.locator("option").evaluate_all("elements=>elements.map(option=>option.value)")
                assert options[-1] == select_value, "Case requires the destination day to be the final native option"
                control.press("End")
            else:
                enabled = control.locator("option:not(:disabled)").evaluate_all("elements=>elements.map(e=>e.value)")
                if control.input_value() != select_value and select_value in {enabled[0], enabled[-1]}:
                    control.press("Home" if select_value == enabled[0] else "End")
                else:
                    select_native_option(control, select_value)
            if "path" in outcome:
                expect(page).to_have_url(f"{BASE_URL}{outcome['path']}")
            if "selector" in outcome:
                result = page.locator(outcome["selector"])
                if "visible" in outcome:
                    (expect(result).to_be_visible if outcome["visible"] else expect(result).to_be_hidden)()
                if "attribute" in outcome:
                    expect(result).to_have_attribute(outcome["attribute"], outcome["value"])
                if "text" in outcome:
                    expect(result).to_contain_text(outcome["text"])
                if "value_text" in outcome:
                    expect(result).to_have_value(outcome["value_text"])
                if "open" in outcome:
                    assert result.evaluate("e=>(e.closest('details')||e).open") is outcome["open"]
                if "focused" in outcome:
                    assert result.evaluate("e=>document.activeElement===e") is outcome["focused"]
            settled_surface()
            take_general_inventory(phase + "_after")
            events = page.evaluate("start=>window.__controlReceiptEvents.slice(start)", event_start)
            assert any(event["trusted"] for event in events)
            assert observed["session"]["accepted_plan_id"] == parent["active_plan_id"]
            assert observed["session"]["draft"] == (session_before["draft"] if allow_draft else [])
            selected_map = _map_ack(page) if selected_plan else None
            if selected_plan:
                assert selected_map["rendered_map_plan_id"] == selected_plan["plan_id"]
                assert selected_map["active_plan_content_hash"] == selected_plan["content_hash"]
            dom_matches = (
                page.locator(outcome["selector"]).evaluate_all("""elements=>elements.map(e=>({
              attributes:Object.fromEntries([...e.attributes].map(a=>[a.name,a.value])),
              text:e.textContent,value:e.value??null,visible:!!e.getClientRects().length && getComputedStyle(e).visibility!=='hidden',
              open:(e.closest('details')||e).open??null, focused:document.activeElement===e,
              selected_tab:document.querySelector('[data-destination-tab][aria-selected=true]')?.dataset.destinationTab??null,
              selected_tab_aria_selected:document.querySelector('[data-destination-tab][aria-selected=true]')?.getAttribute('aria-selected')??null,
              details_expanded:document.querySelector('.destination-details')?.classList.contains('is-expanded')??null
            }))""")
                if "selector" in outcome
                else []
            )
            if "selector" in outcome:
                assert len(dom_matches) == 1 or (not dom_matches and outcome.get("visible") is False)
            dom_result = (
                (dom_matches[0] if dom_matches else {"absent": True, "visible": False})
                if "selector" in outcome
                else None
            )
            general_journeys.append(
                {
                    "binding_id": binding_id,
                    "selector": selector,
                    "context": plan_context,
                    "phase": phase,
                    "variant": variant,
                    "input": {"select_value": select_value},
                    "trusted_events": events,
                    "outcome": outcome,
                    "dom_result": dom_result,
                    "dom_matches": dom_matches,
                    "input_attributes": input_attributes,
                    "session_before": session_before,
                    "workspace_before": workspace_before,
                    "evidence_before": evidence_before,
                    "selection": selection,
                    "session_after": client_session(),
                    "selection_map": _map_ack(page) if selection and binding_id != "compare_select" else None,
                    "compare_maps": page.locator("[data-compare-map-canvas]").evaluate_all(
                        "elements=>elements.map(e=>({...e.dataset}))"
                    )
                    if binding_id == "compare_select"
                    else [],
                    "path": urlsplit(page.url).path,
                    "http_files": [row["file"] for row in http[http_start:]],
                    "accepted_plan_id": parent["active_plan_id"],
                    "accepted_plan_content_hash": parent["active_plan_content_hash"],
                    "selected_plan": selected_plan,
                    "selected_map": selected_map,
                    "compare_visible_panes": page.locator("[data-compare-map-pane]").evaluate_all(
                        "elements=>elements.filter(e=>e.getClientRects().length).map(e=>e.dataset.compareMapPane)"
                    ),
                    "draft": json.loads(json.dumps(observed["session"]["draft"])),
                    "assertions_passed": True,
                }
            )
            screenshot = f"{phase}.png"
            page.screenshot(path=str(evidence / screenshot), full_page=True)
            general_journeys[-1]["screenshot"] = screenshot
            _write_json(
                evidence / "general_control_journeys.json",
                {
                    "schema_version": "general-control-journeys-v1",
                    "context": plan_context,
                    "journeys": general_journeys,
                    "inventory_is_not_execution": True,
                },
            )
            return general_journeys[-1]

        def flush_general_journeys():
            _write_json(
                evidence / "general_control_journeys.json",
                {
                    "schema_version": "general-control-journeys-v1",
                    "context": plan_context,
                    "journeys": general_journeys,
                    "inventory_is_not_execution": True,
                },
            )

        def arm_fault(method, suffix, boundary):
            page.evaluate(
                "spec=>window.__armConditionalDelivery(spec)",
                {
                    "method": method,
                    "path": f"/api/sessions/{observed['session']['session_id']}{suffix}",
                    "boundary": boundary,
                },
            )

        def save_fault(label, *, http_start, **extra):
            assert type(http_start) is int and 0 <= http_start <= len(http)
            fault_phase = phase
            calls = page.evaluate("window.__conditionalDelivery.calls")
            assert calls and calls[-1]["failed_at"] and calls[-1]["response_substituted"] is False
            call = calls[-1]
            if call["boundary"] == "before_body":
                deadline = time.monotonic() + 5
                while True:
                    wire = []
                    for item in http[http_start:]:
                        record = json.loads((evidence / item["file"]).read_text(encoding="utf-8"))
                        if (
                            item["phase"] == record["phase"] == fault_phase
                            and record["page_role"] == "primary"
                            and record["method"] == call["method"]
                            and record["url"] == call["url"]
                            and record["request_body_utf8"] == call["request_body_utf8"]
                            and record["response_body_utf8"] == call["response_body_utf8"]
                            and record["response_status_code"] == call["response_status"]
                        ):
                            wire.append(record)
                    assert len(wire) <= 1, "duplicate completed fault wire"
                    if wire:
                        break
                    assert time.monotonic() < deadline, "fault wire capture did not complete"
                    page.wait_for_timeout(25)
            name = f"fault_{label}.json"
            _write_json(
                evidence / name,
                {
                    "schema_version": "native-delivery-fault-v1",
                    "context": plan_context,
                    "recorded_at": datetime.now(UTC).isoformat(),
                    "call": call,
                    "http_files": [item["file"] for item in http[http_start:]],
                    **extra,
                },
            )
            return name

        def journal():
            return page.evaluate("""() => {
              const key='itinerary-repair-copilot.pending-mutation.v1';
              const session=JSON.parse(sessionStorage.getItem('itinerary-repair-copilot.session.v1'));
              const scoped=key+':'+session.session_id;
              const raw=sessionStorage.getItem(key) ?? localStorage.getItem(scoped);
              let parsed=null; try { parsed=JSON.parse(raw); } catch {}
              return {tab_key:key,persistent_key:scoped,raw,parsed,
                tab_raw:sessionStorage.getItem(key),persistent_raw:localStorage.getItem(scoped)};
            }""")

        def retain_events_before_reload():
            prior_general_events.extend(page.evaluate("window.__controlReceiptEvents || []"))

        def conditional_read_only():
            nonlocal phase
            general_action("navigate_global", '.nav-item[data-route="/app/map"]', {"path": "/app/map"})
            _hide_interest_layer(page)
            open_stop(7)
            page.locator("#close-map-edit").click()
            for key in ("overview", "visit", "photos", "reviews", "sources"):
                before = read_only_surface()
                row = general_action(
                    "destination_details_tab",
                    "[data-destination-tab]",
                    {
                        "selector": f"#destination-panel-{key}",
                        "visible": True,
                    },
                    target_selector=f'[data-destination-tab="{key}"]',
                    variant=key,
                )
                row["semantic"] = {
                    "schema_version": "control-destination-details-v1",
                    "before": before,
                    "after": read_only_surface(),
                }
                assert row["semantic"]["after"]["destination_tab"] == key
                if key == "photos":
                    assert page.locator("#destination-panel-photos img").count() == 0
                    expect(page.locator("#destination-panel-photos")).to_contain_text("No sourced photos")
                flush_general_journeys()
            for expanded in ("true", "false"):
                before = read_only_surface()
                row = general_action(
                    "destination_details_expand",
                    "#expand-destination-details",
                    {
                        "selector": "#expand-destination-details",
                        "attribute": "aria-expanded",
                        "value": expanded,
                    },
                    variant=expanded,
                )
                row["semantic"] = {
                    "schema_version": "control-destination-details-v1",
                    "before": before,
                    "after": read_only_surface(),
                }
                flush_general_journeys()

            # The offline tabs cover the genuine no-sourced-photo branch. NPS
            # image delivery is a separately recorded official-live obligation.
            open_stop(3)
            page.locator("#close-map-edit").click()
            expand(page.locator(".textual-map-alternative"))
            accepted_plan = next(
                plan
                for plan in observed["workspace"]["geography"]["plans"]
                if plan["plan_id"] == parent["active_plan_id"]
            )
            leg_id = next(
                feature["properties"]["route_leg_id"]
                for feature in accepted_plan["validated_legs"]["features"]
                if feature["properties"]["day"] == 3
            )
            with page.expect_response(lambda response: response.url.endswith("/selection")) as selected:
                page.locator(f'[data-geo-route-leg="{leg_id}"]').click()
            wait_selected(selected.value)

            def interest(binding, selector, outcome, *, fetch=False, select_value=None, fault_file=None, target=None):
                before, previous, start = read_only_surface(), observed.get("interest_file"), len(http)
                if fetch:
                    with page.expect_response(
                        lambda response: urlsplit(response.url).path.endswith("/map/interest-regions")
                    ) as changed:
                        row = general_action(
                            binding, selector, outcome, select_value=select_value, target_selector=target
                        )
                    assert changed.value.status == 200
                    expect(page.locator("#refresh-interest-regions")).to_be_enabled()
                    expect(page.locator(".interest-region-status")).to_contain_text("not calibrated")
                else:
                    row = general_action(binding, selector, outcome, select_value=select_value, target_selector=target)
                used = [
                    item["file"]
                    for item in http[start:]
                    if urlsplit(item["url"]).path.endswith("/map/interest-regions")
                ]
                row["semantic"] = {
                    "schema_version": "control-interest-v1",
                    "before": before,
                    "after": read_only_surface(),
                    "response_file": used[-1] if used else None,
                    "basis_response_file": previous,
                    "provider_fixture_file": "nearby-provider-fixture.json",
                    "fault_file": fault_file,
                }
                row["http_files"] = [item["file"] for item in http[start:]]
                assert observed["session"]["draft"] == []
                row["settled_screenshot"] = f"{row['phase']}_settled.png"
                page.screenshot(path=str(evidence / row["settled_screenshot"]), full_page=True)
                flush_general_journeys()
                return row

            interest(
                "interest_regions_open",
                "#map-interest-button",
                {
                    "selector": "#map-interest-button",
                    "attribute": "aria-pressed",
                    "value": "true",
                },
                fetch=True,
            )
            interest(
                "interest_regions_close",
                "#close-interest-regions",
                {
                    "selector": ".interest-region-panel",
                    "visible": False,
                },
            )
            expect(page.locator("#explore-interest-regions")).to_be_enabled()
            interest(
                "interest_regions_explore",
                "#explore-interest-regions",
                {
                    "selector": ".interest-region-panel",
                    "visible": True,
                },
                fetch=True,
            )
            for binding, selector, value in (
                ("interest_preference_change", "#interest-preference", "1"),
                ("interest_search_radius", "#interest-radius", "10"),
                ("interest_search_area", "#interest-search-area", "itinerary_pin"),
                ("interest_search_area", "#interest-search-area", "visitor_area"),
            ):
                interest(binding, selector, {"selector": selector, "value_text": value}, fetch=True, select_value=value)
            interest(
                "interest_regions_refresh",
                "#refresh-interest-regions",
                {
                    "selector": ".interest-region-panel",
                    "visible": True,
                },
                fetch=True,
            )
            interest(
                "interest_mass_change",
                "#interest-mass-level",
                {
                    "selector": "#interest-mass-level",
                    "value_text": "0.95",
                },
                select_value="0.95",
            )
            interest(
                "interest_places_browse",
                "#browse-interest-places",
                {
                    "selector": "#interest-place-search",
                    "focused": True,
                },
            )
            scope_before = page.locator("#interest-place-scope").input_value()
            assert scope_before in {"all", "region"}
            scope_targets = ("region", "all") if scope_before == "all" else ("all",)
            for scope_value in scope_targets:
                assert page.locator("#interest-place-scope").input_value() != scope_value
                interest(
                    "interest_place_scope",
                    "#interest-place-scope",
                    {
                        "selector": "#interest-place-scope",
                        "value_text": scope_value,
                    },
                    select_value=scope_value,
                )
            points = observed["interest"]["poi_predictions"]
            assert points, "Real bundled fallback must contain places around the Yosemite visitor area"
            place_id = points[0]["place_id"]
            interest(
                "interest_place_select",
                "[data-interest-place]",
                {
                    "selector": "#interest-place-selector",
                    "value_text": place_id,
                },
                target=f'[data-interest-place="{place_id}"]',
            )
            selector_place_id = points[-1]["place_id"]
            interest(
                "interest_place_selector",
                "#interest-place-selector",
                {
                    "selector": "#interest-place-selector",
                    "value_text": selector_place_id,
                },
                select_value=selector_place_id,
            )
            if page.locator("#map-edit-button").get_attribute("aria-pressed") != "true":
                general_action(
                    "map_edit",
                    "#map-edit-button",
                    {
                        "selector": "#map-edit-button",
                        "attribute": "aria-pressed",
                        "value": "true",
                    },
                )
            interest(
                "interest_place_explore",
                "#explore-interest-place",
                {
                    "selector": "#check-road-access",
                    "visible": True,
                },
            )
            page.locator("#cancel-exploratory").click()
            expect(page.locator("#cancel-exploratory")).not_to_be_visible()
            expect(page.locator("#show-whole-interest-region")).to_be_visible()
            page.screenshot(path=str(evidence / "interest_cancel_recovered.png"), full_page=True)
            interest(
                "interest_region_whole",
                "#show-whole-interest-region",
                {
                    "selector": "#interest-place-selector",
                    "value_text": "",
                },
            )
            interest(
                "interest_places_refresh",
                "#refresh-interest-place-data",
                {
                    "selector": ".interest-region-panel .interest-place-source",
                    "text": "saved places remain available",
                },
                fetch=True,
            )
            assert observed["interest"]["place_data"]["status"] == "bundled_fallback"
            assert observed["interest"]["place_data"]["error_code"] == "nearby_refresh_cooldown"
            phase = "fault_interest_retry"
            fault_start = len(http)
            arm_fault("GET", "/map/interest-regions", "before_body")
            page.locator("#refresh-interest-regions").click()
            expect(page.locator("#retry-interest-regions")).to_be_enabled()
            fault_file = save_fault("interest_retry", http_start=fault_start)
            interest(
                "interest_regions_retry",
                "#retry-interest-regions",
                {
                    "selector": ".interest-region-panel",
                    "visible": True,
                },
                fetch=True,
                fault_file=fault_file,
            )
            interest(
                "interest_regions_close",
                "#close-interest-regions",
                {
                    "selector": ".interest-region-panel",
                    "visible": False,
                },
            )

        def evidence_download():
            general_action("navigate_global", '.nav-item[data-route="/app/compare"]', {"path": "/app/compare"})
            alternatives = page.locator("[data-compare-option]").evaluate_all(
                "elements=>elements.map(e=>e.dataset.compareOption)"
            )
            selected_id = next(value for value in alternatives if value != parent["active_plan_id"])
            selector = f'[data-compare-option="{selected_id}"]'
            general_action(
                "compare_select",
                "[data-compare-option]",
                {
                    "selector": selector,
                    "attribute": "aria-pressed",
                    "value": "true",
                },
                target_selector=selector,
            )
            general_action("compare_evidence", "#compare-evidence", {"path": "/app/evidence"})
            row = general_action(
                "evidence_download",
                "#evidence-download",
                {
                    "selector": "[data-evidence-plan-id]",
                    "attribute": "data-evidence-plan-id",
                    "value": selected_id,
                },
            )
            with ZipFile(evidence / observed["download"]["download_file"]) as bundle:
                contents = {name: json.loads(bundle.read(name)) for name in bundle.namelist() if name.endswith(".json")}
            assert contents and any(
                isinstance(value, dict) and value.get("plan_id") == selected_id for value in contents.values()
            )
            _write_json(
                evidence / "download_members.json",
                {
                    "names": list(contents),
                    "selected_plan_id": selected_id,
                    "json_hashes": {
                        name: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
                        for name, value in contents.items()
                    },
                },
            )
            row["semantic"] = {
                "schema_version": "control-evidence-download-v1",
                **observed["download"],
                "workspace_after": observed["workspace"],
            }
            flush_general_journeys()
            general_action("navigate_global", '.nav-item[data-route="/app/map"]', {"path": "/app/map"})

        def availability_receipt():
            actual = page.evaluate("""() => ({
              config_own_property:Object.hasOwn(window,'PRODUCT_DEPLOYMENT'),config_value:window.PRODUCT_DEPLOYMENT,
              sign_out:[...document.querySelectorAll('#hosted-sign-out')].map(e=>({
                hidden:e.hidden,disabled:e.disabled,visible:!!e.getClientRects().length})),
              sign_in_count:document.querySelectorAll('form.hosted-login').length,
              guide_open_count:document.querySelectorAll('#open-yosemite-guide').length,
              guide_day_count:document.querySelectorAll('[data-yosemite-day]').length,
            })""")
            actual.update(
                {
                    "session": client_session(),
                    "map": _map_ack(page),
                    "auth_requests": list(auth_requests),
                }
            )
            return actual

        def record_availability(before):
            after = availability_receipt()
            for actual in (before, after):
                assert actual["config_own_property"] and actual["config_value"] is None
                assert actual["sign_in_count"] == 0 and len(actual["sign_out"]) == 1
                assert actual["sign_out"][0]["hidden"] and not actual["sign_out"][0]["visible"]
                assert actual["sign_out"][0]["disabled"] is False and actual["auth_requests"] == []
                assert actual["guide_open_count"] == actual["guide_day_count"] == 0
            for binding in ("hosted_sign_in", "hosted_sign_out", "yosemite_guide_open", "yosemite_guide_day"):
                hosted = binding.startswith("hosted_")
                availability.append(
                    {
                        "binding_id": binding,
                        "status": "unavailable_by_verified_local_mode"
                        if hosted
                        else "unavailable_in_current_planning_context",
                        "source_files": list(source_http.values()),
                        "http_files": [] if hosted else [item["file"] for item in http],
                        "before": before,
                        "after": after,
                        "required_external_gate": "hosted_auth_controls_runtime_acceptance_pending"
                        if hosted
                        else "official_live_yosemite_positive_guide_controls_required",
                    }
                )
            _write_json(
                evidence / "control_availability.json",
                {
                    "schema_version": "control-availability-v1",
                    "context": plan_context,
                    "observations": availability,
                },
            )

        def recovery_journeys():
            nonlocal phase
            _hide_interest_layer(page)

            def recover(binding, selector, fault_file, http_start, before_journal, before_dom, *, impact=False):
                row = general_action(
                    binding,
                    selector,
                    {
                        "selector": "[data-retry-draft-impact]" if impact else "#mutation-recovery-banner",
                        "visible": False,
                    },
                    allow_draft=impact,
                )
                row["semantic"] = {
                    "schema_version": "control-draft-impact-recovery-v1" if impact else "control-journal-recovery-v1",
                    "fault_file": fault_file,
                    "journal_before": before_journal,
                    "journal_after": journal(),
                    "workspace_after": observed["workspace"],
                    "dom_before": before_dom,
                    "dom_after": read_only_surface(),
                    "request_files": [item["file"] for item in http[http_start:] if item["url"].endswith("/selection")],
                    "resolution_files": [
                        item["file"]
                        for item in http[http_start:]
                        if "/mutations/" in item["url"]
                        or urlsplit(item["url"]).path == f"/api/sessions/{observed['session']['session_id']}"
                    ],
                    "release_files": [],
                }
                if impact:
                    captures = [
                        item["file"] for item in http[http_start:] if item["url"].endswith("/draft/impact-preview")
                    ]
                    assert len(captures) == 2
                    row["semantic"].update({"failed_response_file": captures[0], "recovery_response_file": captures[1]})
                    expect(page.locator("#typed-edit-surface .typed-impact")).not_to_contain_text("unavailable")
                else:
                    assert journal()["raw"] is None
                row["http_files"] = [item["file"] for item in http if item["phase"] == row["phase"]]
                fault = json.loads((evidence / fault_file).read_text(encoding="utf-8"))
                fault["recovery_observed_at"] = datetime.now(UTC).isoformat()
                fault["journal_writes"] = page.evaluate("window.__conditionalJournalWrites")
                fault["recovery_http_files"] = row["http_files"]
                _write_json(evidence / fault_file, fault)
                flush_general_journeys()
                return row

            for binding, selector, boundary in (
                ("check_saved_action", "[data-check-pending-mutation]", "before_body"),
                ("retry_saved_action", "[data-retry-pending-mutation]", "before_send"),
                ("cancel_pending_action", "[data-cancel-pending-mutation]", "before_send"),
            ):
                phase = f"fault_{binding}"
                start = len(http)
                client_session = json.loads(json.dumps(observed["session"]))
                target_day = 2 if client_session["selected_day"] != 2 else 3
                arm_fault("POST", "/selection", boundary)
                page.locator(f'.day-card[data-day="{target_day}"]').click()
                expect(page.locator(selector)).to_be_enabled()
                pending = journal()
                assert pending["parsed"]["action"] == "selection"
                fault = save_fault(
                    binding,
                    client_session_before=client_session,
                    journal=pending,
                    http_start=start,
                    target_day=target_day,
                )
                page.screenshot(path=str(evidence / f"{phase}.png"), full_page=True)
                if binding == "retry_saved_action":
                    status_url = (
                        f"{BASE_URL}/api/sessions/{client_session['session_id']}/mutations/"
                        + pending["parsed"]["mutation_id"]
                    )
                    check_start = len(http)
                    with page.expect_response(
                        lambda response, expected=status_url: (
                            response.request.method == "GET" and response.url == expected
                        )
                    ) as checked:
                        page.locator("[data-check-pending-mutation]").click()
                    assert checked.value.status == 200
                    expect(page.locator("[data-retry-pending-mutation]")).to_be_enabled()
                    expect(page.locator("#mutation-recovery-banner")).to_contain_text(
                        "This action is not confirmed yet"
                    )
                    deadline = time.monotonic() + 5
                    status_files = [item for item in http[check_start:] if item["url"] == status_url]
                    while len(status_files) < 2 and time.monotonic() < deadline:
                        page.wait_for_timeout(25)
                        status_files = [item for item in http[check_start:] if item["url"] == status_url]
                    assert len(status_files) == 2
                    for item in status_files:
                        captured = json.loads((evidence / item["file"]).read_text(encoding="utf-8"))
                        status = json.loads(captured["response_body_utf8"])
                        assert captured["method"] == "GET" and captured["response_status_code"] == 200
                        assert status == {
                            "schema_version": "product-mutation-status-v1",
                            "state": "unseen",
                            "mutation_id": pending["parsed"]["mutation_id"],
                            "mutation_receipt": None,
                            "result": None,
                        }
                    snapshots = [
                        item
                        for item in http[check_start:]
                        if item["method"] == "GET"
                        and item["url"] == f"{BASE_URL}/api/sessions/{client_session['session_id']}"
                    ]
                    assert len(snapshots) == 1
                    snapshot = json.loads((evidence / snapshots[0]["file"]).read_text(encoding="utf-8"))
                    assert snapshot["response_status_code"] == 200
                    assert json.loads(snapshot["response_body_utf8"])["session"] == client_session
                    assert journal() == pending
                    page.screenshot(path=str(evidence / f"{phase}_checked_unseen.png"), full_page=True)
                recover(binding, selector, fault, start, pending, read_only_surface())
                assert observed["session"]["selected_day"] == (
                    client_session["selected_day"] if binding == "cancel_pending_action" else target_day
                )

            phase = "fault_protected_journal"
            start = len(http)
            raw_corrupt = '{"schema_version":"deliberately incomplete task-private journal"'
            page.evaluate(
                "raw=>{const key='itinerary-repair-copilot.pending-mutation.v1';"
                "const session=JSON.parse(sessionStorage.getItem('itinerary-repair-copilot.session.v1'));"
                "sessionStorage.setItem(key,raw);localStorage.setItem(key+':'+session.session_id,raw);}",
                raw_corrupt,
            )
            corrupt = journal()
            retain_events_before_reload()
            page.reload(wait_until="domcontentloaded")
            expect(page.locator("[data-repair-pending-mutation]")).to_be_enabled()
            fault = "fault_protected_journal.json"
            _write_json(
                evidence / fault,
                {
                    "schema_version": "native-corrupt-journal-fault-v1",
                    "context": plan_context,
                    "recorded_at": datetime.now(UTC).isoformat(),
                    "journal": corrupt,
                    "scope": "Only this disposable browser's two existing journal keys; no server reply substitution.",
                },
            )
            page.screenshot(path=str(evidence / "fault_protected_journal.png"), full_page=True)
            recover(
                "refresh_protected_workspace",
                "[data-repair-pending-mutation]",
                fault,
                start,
                corrupt,
                read_only_surface(),
            )

            # A real second tab resumes the same stored session. Its trusted day
            # selection generates the production BroadcastChannel invalidation.
            phase = "fault_stale_workspace_read"
            secondary = context.new_page()
            secondary.on("request", record_request)
            secondary.on("response", lambda response: record(response, "secondary"))
            secondary.on("pageerror", lambda error: errors.append(str(error)))
            secondary.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
            secondary.on("requestfailed", lambda request: failures.append(browser_network_record(request, phase)))
            try:
                secondary.goto(f"{BASE_URL}/app/itinerary", wait_until="domcontentloaded")
                assert map_identity(_map_ack(secondary)) == map_identity(parent)
                client_session = json.loads(json.dumps(observed["session"]))
                start = len(http)
                arm_fault("GET", "", "before_body")
                target_day = 2 if client_session["selected_day"] != 2 else 3
                with secondary.expect_response(lambda response: response.url.endswith("/selection")) as selected:
                    secondary.locator(f'.day-card[data-day="{target_day}"]').click()
                assert selected.value.status == 200
                expect(secondary.locator(f'.day-card[data-day="{target_day}"]')).to_have_attribute(
                    "aria-pressed", "true"
                )
                assert map_identity(_map_ack(secondary)) == map_identity(parent)
                expect(page.locator("[data-refresh-current-workspace]")).to_be_enabled(timeout=30_000)
                fault = save_fault(
                    "stale_workspace",
                    client_session_before=client_session,
                    secondary_selection=selected.value.json(),
                    http_start=start,
                )
                page.screenshot(path=str(evidence / "fault_stale_workspace.png"), full_page=True)
                recover(
                    "refresh_current_workspace",
                    "[data-refresh-current-workspace]",
                    fault,
                    start,
                    journal(),
                    read_only_surface(),
                )
                assert observed["session"]["revision"] == selected.value.json()["session"]["revision"]
                assert observed["session"]["selected_day"] == target_day
                prior_general_events.extend(secondary.evaluate("window.__controlReceiptEvents || []"))
            finally:
                secondary.close()

            phase = "setup_draft_impact"
            open_stop()
            selected_form = form("set_stop_role")
            select_native_option(selected_form.locator('[name="role"]'), "scenic_stop")
            phase = "fault_draft_impact"
            start = len(http)
            arm_fault("POST", "/draft/impact-preview", "before_body")
            expected, recovery_stage = stage(
                "set_stop_role", TARGET, {"role": "scenic_stop"}, selected_form.locator('button[type="submit"]')
            )
            expect(page.locator("[data-retry-draft-impact]")).to_be_enabled()
            fault = save_fault("draft_impact", http_start=start, journal=journal())
            page.screenshot(path=str(evidence / "fault_draft_impact.png"), full_page=True)
            impact_retry = recover(
                "retry_draft_impact",
                "[data-retry-draft-impact]",
                fault,
                start,
                journal(),
                read_only_surface(),
                impact=True,
            )
            assert observed["impact"]["session_revision"] == observed["session"]["revision"]
            assert observed["impact"]["summary"]["operation_count"] == 1
            phase = "cleanup_draft_impact"
            page.locator("#close-map-edit").click()
            recovery_undo = undo(expected)
            _write_json(
                evidence / "draft_impact_recovery_operation.json",
                {
                    "context": plan_context,
                    "phase": "fault_draft_impact",
                    "expected": expected,
                    "stage": recovery_stage,
                    "retry_phase": impact_retry["phase"],
                    "undo_phase": phase,
                    "undo": recovery_undo,
                    "parent": parent,
                    "map_after_undo": _map_ack(page),
                    "assertions_passed": True,
                },
            )

        def general_navigation():
            # Inspect Evidence before Compare can choose its default. Original
            # state has no selected option; accepted state has exact fallback evidence.
            general_action("navigate_global", '.nav-item[data-route="/app/evidence"]', {"path": "/app/evidence"})
            initial_back = (
                "/app/compare" if "Compare" in page.locator("#evidence-back").inner_text() else "/app/itinerary"
            )
            general_action(
                "evidence_back_unavailable" if initial_back.endswith("compare") else "evidence_back_exact",
                "#evidence-back",
                {"path": initial_back},
            )
            if initial_back.endswith("compare"):
                general_action("compare_back", "#compare-back", {"path": "/app/itinerary"})
            assert page.locator(".textual-map-alternative").get_attribute("open") is None
            general_action(
                "text_route_details",
                ".textual-map-alternative > summary",
                {"selector": ".text-route-summary", "open": True},
                variant="open",
            )
            general_action(
                "text_route_details",
                ".textual-map-alternative > summary",
                {"selector": ".text-route-summary", "open": False},
                variant="closed",
            )
            general_action(
                "select_day",
                ".day-card",
                {"selector": '.day-card[data-day="6"]', "attribute": "aria-pressed", "value": "true"},
                target_selector='.day-card[data-day="6"]',
            )
            expand(page.locator(".textual-map-alternative"))
            general_action(
                "text_select_stop",
                "[data-geo-stop]",
                {"selector": '[data-geo-stop="stearns_wharf"]', "attribute": "aria-pressed", "value": "true"},
                target_selector='[data-geo-stop="stearns_wharf"]',
            )
            general_action(
                "map_edit",
                "#map-edit-button",
                {"selector": "#map-edit-button", "attribute": "aria-pressed", "value": "true"},
            )
            _open_visit_details(page)
            general_action(
                "inspect_stop", "#inspect-edit-stop", {"selector": '[data-editor-kind="stop"]', "visible": True}
            )
            legacy()
            general_action(
                "candidate_select",
                "#registered-candidate",
                {"selector": "#registered-candidate", "value_text": "point_lobos_state_natural_reserve"},
                select_value="point_lobos_state_natural_reserve",
            )
            if plan_context == "accepted_child":
                general_action(
                    "destination_day_select",
                    "#destination-day",
                    {"selector": "#destination-day", "value_text": "7"},
                    select_value="7",
                )
            else:
                expect(page.locator("#destination-day")).to_be_disabled()
            general_action("close_map_editor", "#close-map-edit", {"selector": "#map-edit-dialog", "visible": False})
            _hide_interest_layer(page)
            expand(page.locator(".textual-map-alternative"))
            general_action(
                "text_select_leg",
                "[data-geo-route-leg]",
                {"selector": f'[data-geo-route-leg="{ROUTE_LEG}"]', "attribute": "aria-pressed", "value": "true"},
                target_selector=f'[data-geo-route-leg="{ROUTE_LEG}"]',
            )
            general_action(
                "inspect_route", "#inspect-route-edit", {"selector": '[data-editor-kind="route"]', "visible": True}
            )
            general_action("close_map_editor", "#close-map-edit", {"selector": "#map-edit-dialog", "visible": False})
            general_action("help", "#help-button", {"selector": "#info-dialog", "visible": True})
            general_action(
                "about_close",
                '#info-dialog button[value="close"]',
                {"selector": "#info-dialog", "visible": False},
                target_selector='#info-dialog button[aria-label="Close"]',
            )
            general_action(
                "layers",
                "#layers-button",
                {"selector": "#toast-region", "text": "original route"},
                variant="empty_candidates",
            )
            general_action(
                "map_edit",
                "#map-edit-button",
                {"selector": "#map-edit-button", "attribute": "aria-pressed", "value": "true"},
            )
            general_action(
                "map_select",
                "#map-select-button",
                {"selector": "#map-select-button", "attribute": "aria-pressed", "value": "true"},
            )
            general_action("open_copilot", "#open-copilot", {"selector": "#copilot-dock", "visible": True})
            general_action(
                "transcript_open",
                "#transcript-settings-button",
                {"selector": "#transcript-settings-dialog", "visible": True},
            )
            general_action(
                "transcript_close",
                "#close-transcript-settings",
                {"selector": "#transcript-settings-dialog", "visible": False},
            )
            # The actual visible prompt becomes the exact composer expectation;
            # no message is sent, so this never dispatches a provider.
            for selector in (".quick-prompts button:first-child", ".quick-prompts button:last-child"):
                quick = page.locator(selector)
                expect(quick).to_be_visible()
                general_action(
                    "quick_prompt",
                    selector,
                    {"selector": "#copilot-input", "value_text": quick.get_attribute("data-prompt")},
                )
            general_action("close_copilot", "#close-copilot", {"selector": "#copilot-dock", "visible": False})
            for route in ("/app/map", "/app/repairs", "/app/compare", "/app/evidence", "/app/itinerary"):
                general_action("navigate_global", f'.nav-item[data-route="{route}"]', {"path": route})
                if route == "/app/map":
                    general_action(
                        "context_edit",
                        "#context-edit-mode",
                        {"selector": "#map-edit-button", "attribute": "aria-pressed", "value": "true"},
                    )
                    general_action(
                        "context_select",
                        "#context-select-mode",
                        {"selector": "#map-select-button", "attribute": "aria-pressed", "value": "true"},
                    )
                if route == "/app/repairs":
                    general_action("repairs_back", "#repairs-back", {"path": "/app/itinerary"})
                if route == "/app/compare":
                    # Change the actual selected option, not just click the default.
                    alternatives = page.locator('[data-compare-option][aria-pressed="false"]')
                    expect(alternatives.first).to_be_visible()
                    alternative_id = alternatives.first.get_attribute("data-compare-option")
                    selected_selector = f'[data-compare-option="{alternative_id}"]'
                    general_action(
                        "compare_select",
                        "[data-compare-option]",
                        {"selector": selected_selector, "attribute": "aria-pressed", "value": "true"},
                        target_selector=selected_selector,
                    )
                    responsive_compare()
                    general_action("context_evidence", "#context-evidence", {"path": "/app/evidence"})
                    general_action("context_back_compare", "#context-back-compare", {"path": "/app/compare"})
                    general_action("compare_evidence", "#compare-evidence", {"path": "/app/evidence"})
                    general_action("context_back_compare", "#context-back-compare", {"path": "/app/compare"})
                    general_action("compare_back", "#compare-back", {"path": "/app/itinerary"})
                if route == "/app/evidence":
                    target = (
                        "/app/compare" if "Compare" in page.locator("#evidence-back").inner_text() else "/app/itinerary"
                    )
                    general_action(
                        "evidence_back_unavailable" if target.endswith("compare") else "evidence_back_exact",
                        "#evidence-back",
                        {"path": target},
                    )
            general_action("open_compare", "#compare-repair", {"path": "/app/compare"})
            general_action("compare_back", "#compare-back", {"path": "/app/itinerary"})
            general_action("open_evidence", "#review-evidence", {"path": "/app/evidence"})
            general_action("context_back_compare", "#context-back-compare", {"path": "/app/compare"})
            general_action("compare_back", "#compare-back", {"path": "/app/itinerary"})
            page.set_viewport_size({"width": 390, "height": 844})
            _map_ack(page)
            general_action(
                "open_copilot", "#open-copilot", {"selector": "#copilot-dock", "visible": True}, variant="mobile"
            )
            general_action("close_copilot", "#close-copilot", {"selector": "#copilot-dock", "visible": False})
            for route in ("/app/map", "/app/repairs", "/app/compare", "/app/evidence", "/app/itinerary"):
                general_action("navigate_global", f'.mobile-nav button[data-route="{route}"]', {"path": route})
                if route == "/app/compare":
                    for pane in ("baseline", "option"):
                        general_action(
                            "compare_mobile_tab",
                            f'[data-compare-mobile-view="{pane}"]',
                            {
                                "selector": f'[data-compare-mobile-view="{pane}"]',
                                "attribute": "aria-pressed",
                                "value": "true",
                            },
                        )
            page.set_viewport_size({"width": 1440, "height": 900})
            assert map_identity(_map_ack(page)) == map_identity(parent)
            for selector, binding in (("#compare-choose", "compare_choose"), ("#context-choose", "context_choose")):
                general_action("open_compare", "#compare-repair", {"path": "/app/compare"})
                general_action(binding, selector, {"path": "/app/itinerary"})
                # Choose is transient. Reload must restore the unchanged accepted plan.
                prior_general_events.extend(page.evaluate("window.__controlReceiptEvents"))
                page.reload(wait_until="domcontentloaded")
                assert map_identity(_map_ack(page)) == map_identity(parent)

        def responsive_compare():
            nonlocal phase
            phase = "general_compare_responsive"
            request_start = len(http)
            views = []
            for width, height in ((1440, 900), (390, 844), (1440, 900)):
                page.set_viewport_size({"width": width, "height": height})
                settled_surface()
                expected = ["option"] if width == 390 else ["baseline", "option"]
                page.wait_for_function(
                    "expected => JSON.stringify([...document.querySelectorAll('[data-compare-map-pane]')].filter(e=>e.getClientRects().length).map(e=>e.dataset.compareMapPane))===JSON.stringify(expected)",
                    arg=expected,
                )
                page.wait_for_function("""() => [...document.querySelectorAll('[data-compare-map-pane]')]
                  .filter(p => p.getClientRects().length)
                  .every(p => {
                    const data = p.querySelector('[data-compare-map-canvas]').dataset;
                    return data.mapReady === 'true'
                      && Number(data.mapTileCoverage) >= .95
                      && !!data.renderedMapPlanId
                      && !!data.renderedPlanContentHash
                      && !!data.renderedGeometryHash;
                  })""")
                views.append(
                    page.locator("[data-compare-workspace]").evaluate("""e=>({
                  width:innerWidth,height:innerHeight,mobile_toggle_visible:!!e.querySelector('[data-compare-mobile-toggle]').getClientRects().length,
                  maps:[...e.querySelectorAll('[data-compare-map-pane]')].map(p=>({pane:p.dataset.compareMapPane,
                    visible:!!p.getClientRects().length,dataset:{...p.querySelector('[data-compare-map-canvas]').dataset}}))})""")
                )
            responsive_journeys.append(
                {
                    "context": plan_context,
                    "views": views,
                    "accepted_plan_id": parent["active_plan_id"],
                    "accepted_plan_content_hash": parent["active_plan_content_hash"],
                    "http_files": [row["file"] for row in http[request_start:]],
                    "assertions_passed": True,
                }
            )
            _write_json(evidence / "compare_responsive_journeys.json", responsive_journeys)

        def capture(label):
            _capture_ready(page, evidence / f"{label}.png")
            ack = _map_ack(page)
            assert map_identity(ack) == map_identity(parent)
            take_general_inventory(label)
            return ack

        def undo(expected):
            if page.locator("#map-edit-dialog").is_visible():
                page.locator("#close-map-edit").click()
            with page.expect_response(lambda response: response.url.endswith("/draft/undo")) as undone:
                page.locator("#inline-undo").click()
            assert undone.value.status == 200
            payload = undone.value.json()
            assert payload["session"]["draft"] == []
            assert {key: payload["undone"][key] for key in ("type", "target", "parameters")} == expected
            expect(page.locator(".draft-bar strong")).to_have_text("0 draft changes")
            assert map_identity(_map_ack(page)) == map_identity(parent)
            return payload

        def stage(kind, target, parameters, control):
            expect(control).to_be_enabled(timeout=30_000)
            input_receipt = before_action(page, control)
            with page.expect_response(lambda response: response.url.endswith("/draft/operations")) as staged:
                control.click()
            assert staged.value.status == 200, staged.value.text()
            expected = {"type": kind, "target": target, "parameters": parameters}
            request = staged.value.request.post_data_json
            payload = staged.value.json()
            assert {key: request[key] for key in expected} == expected
            assert request["source"] == "map"
            assert {key: payload["operation"][key] for key in expected} == expected
            assert payload["session"]["draft"] == [payload["operation"]]
            assert payload["session"]["accepted_plan_id"] == parent["active_plan_id"]
            expect(page.locator(".draft-bar strong")).to_have_text("1 draft change", timeout=15_000)
            control_actions.append(
                after_action(
                    page,
                    input_receipt,
                    context="original" if phase == "baseline_replace_accept" else plan_context,
                    phase=phase,
                    request=request,
                    response=payload,
                )
            )
            _write_json(evidence / "control_action_receipts.json", control_actions)
            return expected, payload

        def draft_only(kind, variant, parameters, selected_form, target=TARGET):
            nonlocal phase
            phase = kind + "_" + variant.replace(":", "_")
            before_preview = count_mutations("/preview")
            take_inventory(phase + "_before")
            expect(selected_form.locator('button[type="submit"]')).to_be_enabled()
            expected, payload = stage(kind, target, parameters, selected_form.locator('button[type="submit"]'))
            expect(page.locator("#typed-edit-surface .typed-impact")).to_contain_text("1 draft only", timeout=15_000)
            for _ in range(300):
                if observed.get("impact", {}).get("session_revision") == payload["session"]["revision"]:
                    break
                page.wait_for_timeout(50)
            impact = observed["impact"]
            assert impact["session_revision"] == payload["session"]["revision"]
            assert impact["parent_plan_id"] == parent["active_plan_id"]
            assert impact["parent_plan_content_hash"] == parent["active_plan_content_hash"]
            assert impact["is_certified"] is False and impact["certification_status"] == "not_certified"
            assert impact["summary"]["operation_count"] == impact["summary"]["draft_only_count"] == 1
            assert impact["summary"]["evaluated_executable_count"] == 0
            assert impact["summary"]["can_run_evaluated_preview"] is False
            assert (
                len(impact["operations"]) == 1
                and impact["operations"][0]["operation_id"] == payload["operation"]["operation_id"]
            )
            assert impact["operations"][0]["feedback_tier"] == "draft_only"
            assert impact["operations"][0]["preview_executable"] is False
            assert impact["operations"][0]["evaluated_repair"] is False
            expect(page.locator("#draft-preview")).to_be_disabled()
            page.locator("#close-map-edit").click()
            expect(page.locator("#inline-preview")).to_be_disabled()
            expect(page.locator("#accept-repair")).to_be_disabled()
            rendered = capture(phase + "_staged")
            restored = undo(expected)
            assert count_mutations("/preview") == before_preview
            operations.append(
                {
                    "operation": kind,
                    "variant": variant,
                    "feedback_tier": "draft_only",
                    "context": plan_context,
                    "input": expected,
                    "staged": payload,
                    "impact": impact,
                    "rendered": rendered,
                    "undo": restored,
                    "preview_request_delta": 0,
                    "assertions_passed": True,
                }
            )
            _write_json(evidence / "operation_assertions.json", operations)

        with _preserve_browser_evidence(
            context, page, evidence, {"console_errors": errors, "request_failures": failures}
        ):
            try:
                provider_gate.parent.mkdir(parents=True, exist_ok=True)
                isolation = json.loads((evidence.parents[1] / "provider_isolation.json").read_text(encoding="utf-8"))
                assert isolation["app_initialized"] is True and isolation["finalized"] is False
                assert (
                    isolation["actual_adapter"] == "DeterministicCopilotAdapter"
                    and isolation["api_key_disabled"] is True
                )
                provider_fixture["server_pid"] = isolation["process_id"]
                provider_fixture["server_state_root"] = str(state_root)
                provider_gate.write_bytes(fault_gate)
                provider_fixture["installed_at"] = datetime.now(UTC).isoformat()
                _write_json(evidence / "nearby-provider-fixture.json", provider_fixture)
                page.goto(f"{BASE_URL}/app/itinerary", wait_until="domcontentloaded")
                initial = _map_ack(page)
                assert "bixby_creek_bridge_viewpoint" in initial["rendered_marker_ids"], (
                    "Case requires the unchanged fresh baseline"
                )
                parent = initial
                if plan_context == "accepted_child":
                    phase = "baseline_replace_accept"
                    open_stop(5)
                    legacy()
                    page.locator("#registered-candidate").select_option("pfeiffer_big_sur_state_park")
                    stage(
                        "replace_nearby",
                        "bixby_creek_bridge_viewpoint",
                        {"candidate_id": "pfeiffer_big_sur_state_park"},
                        page.locator("#draft-replace"),
                    )
                    page.locator("#close-map-edit").click()
                    expect(page.locator("#inline-preview")).to_be_enabled()
                    with page.expect_response(
                        lambda response: response.url.endswith("/preview"), timeout=90_000
                    ) as preview:
                        page.locator("#inline-preview").click()
                    assert preview.value.status == 200
                    proposal = preview.value.json()["proposal"]
                    assert proposal["state"] == "eligible"
                    expect(page.locator(".map-stage")).to_have_attribute(
                        "data-preview-state", "PREVIEW_RENDERED", timeout=40_000
                    )
                    assert _map_ack(page)["rendered_map_plan_id"] == proposal["child_plan_id"]
                    _capture_ready(page, evidence / "baseline_preview.png")
                    with page.expect_response(
                        lambda response: response.url.endswith("/accept"), timeout=60_000
                    ) as accepted:
                        page.locator("#accept-repair").click()
                        expect(page.get_by_role("dialog", name="Confirm trip decision", exact=True)).to_be_visible()
                        expect(page.locator("#acceptance-message")).to_have_text(
                            "Accept this independently evaluated repair as the durable trip plan?"
                        )
                        page.get_by_role("dialog", name="Confirm trip decision", exact=True).get_by_role(
                            "button", name="Accept repair", exact=True
                        ).click()
                    assert accepted.value.status == 200
                    assert accepted.value.json()["result"]["decision"]["selected_plan_id"] == proposal["child_plan_id"]
                    _write_json(evidence / "baseline_preview_response.json", preview.value.json())
                    _write_json(evidence / "baseline_acceptance_response.json", accepted.value.json())
                    page.reload(wait_until="domcontentloaded")
                    parent = _map_ack(page)
                    assert parent["rendered_map_plan_id"] == proposal["child_plan_id"]
                    assert parent["active_plan_content_hash"] == proposal["child_plan_content_hash"]
                    assert "pfeiffer_big_sur_state_park" in parent["rendered_marker_ids"]
                    assert "bixby_creek_bridge_viewpoint" not in parent["rendered_marker_ids"]
                phase = "capability_inventory"
                capture("baseline")
                asset_sources = page.evaluate(
                    """() => {
                  const map = """
                    + CURRENT_MAP
                    + """;
                  const style=map.getStyle();
                  return {container_id:map.getContainer().id,map_dataset:{...map.getContainer().dataset},
                    sprite:style.sprite??null,
                    vector_sources:Object.fromEntries(Object.entries(style.sources)
                      .filter(([,source])=>source.type==='vector'))};
                }"""
                )
                assert asset_sources["container_id"] == "geographic-map"
                assert asset_sources["map_dataset"]["mapReady"] == "true"
                assert float(asset_sources["map_dataset"]["mapTileCoverage"]) >= 0.95
                assert asset_sources["map_dataset"]["renderedMapPlanId"] == parent["active_plan_id"]
                assert asset_sources["map_dataset"]["renderedPlanContentHash"] == parent["active_plan_content_hash"]
                assert asset_sources["map_dataset"]["renderedGeometryHash"] == parent["rendered_geometry_hash"]
                network_policy = map_cancellation_policy(
                    map_configuration, {"sources": asset_sources["vector_sources"], "sprite": asset_sources["sprite"]}
                )
                _write_json(
                    evidence / "map_asset_sources.json",
                    {
                        "schema_version": "real-map-asset-sources-v1",
                        "scope": "Read-only public getStyle() vector sources and actual ready container dataset; no map-disposal cause inferred",
                        "phase": phase,
                        "context": plan_context,
                        "map_configuration_http_file": map_configuration_http_file,
                        **asset_sources,
                    },
                )
                workspace = observed["workspace"]
                capabilities = {
                    key: workspace[key]
                    for key in ("draft_capabilities", "typed_edit_capabilities", "map_edit_capabilities")
                }
                required = {
                    group: {
                        operation: required_variants(operation, capability, contract)
                        for operation, capability in contract["operations"].items()
                    }
                    for group, contract in capabilities.items()
                }
                snapshot = {
                    "schema_version": "runtime-capability-snapshot-v1",
                    "context": plan_context,
                    "session_id": observed["session"]["session_id"],
                    "plan_id": parent["active_plan_id"],
                    "plan_content_hash": parent["active_plan_content_hash"],
                    "capabilities": capabilities,
                    "required_variants": required,
                }
                _write_json(evidence / "capability_snapshot.json", snapshot)
                baseline_availability = availability_receipt()
                typed = capabilities["typed_edit_capabilities"]
                general_navigation()
                conditional_read_only()
                evidence_download()
                recovery_journeys()
                general_action("navigate_global", '.nav-item[data-route="/app/itinerary"]', {"path": "/app/itinerary"})
                expect(page.locator("#accept-repair")).to_be_disabled()
                open_stop()
                for details in page.locator("#typed-edit-surface details").all():
                    expand(details)
                legacy()
                take_inventory("stop_controls_empty_draft")
                before_disabled = count_mutations("/draft/operations")
                for selector, operation, group in [
                    ("#draft-lock", "lock_stop", "draft_capabilities"),
                    ("#draft-flexible", "mark_flexible", "draft_capabilities"),
                    ("#draft-move", "move_day", "draft_capabilities"),
                    ("#draft-feedback", "route_feedback", "draft_capabilities"),
                    (
                        '[data-typed-operation="set_stop_day"] button[type="submit"]',
                        "set_stop_day",
                        "typed_edit_capabilities",
                    ),
                    (
                        "#draft-add" if plan_context == "original" else "#draft-replace",
                        "add_candidate" if plan_context == "original" else "replace_nearby",
                        "draft_capabilities",
                    ),
                ]:
                    assert capabilities[group]["operations"][operation]["enabled"] is False
                    control = page.locator(selector)
                    expect(control).to_be_visible()
                    expect(control).to_be_disabled()
                    disabled.append(
                        {
                            "operation": operation,
                            "variant": "disabled",
                            "selector": selector,
                            "context": plan_context,
                            "visible": True,
                            "disabled": True,
                            "label": control.inner_text(),
                            "title": control.get_attribute("title"),
                            "forced_interaction": False,
                            "draft_request_delta": 0,
                        }
                    )
                day = form("set_stop_day")
                expect(day).to_contain_text("Unavailable")
                day_before = before_action(page, day.locator('button[type="submit"]'))
                day_select = day.locator('[name="day"]')
                expect(day_select).to_have_value("7")
                day_select.press("ArrowUp")
                expect(day_select).to_have_value("6")
                expect(day.locator('button[type="submit"]')).to_be_disabled()
                _write_json(
                    evidence / "disabled_day_control.json",
                    {
                        "context": plan_context,
                        "before": day_before,
                        "after": before_action(page, day.locator('button[type="submit"]')),
                        "events": page.evaluate("window.__draftControlInputs"),
                        "capability": typed["operations"]["set_stop_day"],
                        "map": _map_ack(page),
                        "parent": parent,
                        "phase": phase,
                        "assertions_passed": True,
                    },
                )
                for operation in ("set_stop_commitment", "set_attribute_constraint"):
                    selected = form(operation)
                    for strength in typed["operations"][operation]["protected_strengths"]:
                        option = selected.locator(f'[name="strength"] option[value="{strength}"]')
                        # Playwright's actionability disabled check does not classify
                        # native option elements; inspect the browser's real state.
                        expect(option).to_have_js_property("disabled", True)
                        assert option.evaluate("element => element.matches(':disabled')")
                        expect(option).to_contain_text("permission required")
                        disabled.append(
                            {
                                "operation": operation,
                                "variant": strength if operation == "set_stop_commitment" else "strength:" + strength,
                                "context": plan_context,
                                "selector": f'[data-typed-operation="{operation}"] [name="strength"] option[value="{strength}"]',
                                "disabled": True,
                                "label": option.inner_text(),
                                "forced_interaction": False,
                                "draft_request_delta": 0,
                            }
                        )
                assert count_mutations("/draft/operations") == before_disabled
                page.locator("#close-map-edit").click()
                capture("disabled_and_protected_controls")

                phase = "legacy_keep_control"
                open_stop()
                legacy()
                expected, kept = stage("keep_stop", TARGET, {}, page.locator("#draft-keep"))
                kept_map = _map_ack(page)
                assert map_identity(kept_map) == map_identity(parent)
                reverted = undo(expected)
                _write_json(
                    evidence / "legacy_keep_control.json",
                    {
                        "context": plan_context,
                        "phase": phase,
                        "parent": parent,
                        "stage": kept,
                        "staged_map": kept_map,
                        "undo": reverted,
                        "undone_map": _map_ack(page),
                        "evaluated_claimed": False,
                        "assertions_passed": True,
                    },
                )

                for mode in typed["operations"]["set_stop_duration"]["draft_only_modes"]:
                    open_stop()
                    selected = form("set_stop_duration")
                    select_native_option(selected.locator('[name="duration_mode"]'), mode)
                    values = {"mode": mode, "preferred_minutes": None, "minimum_minutes": None, "maximum_minutes": None}
                    for field, value in (("preferred", 60), ("minimum", 45), ("maximum", 90)):
                        if (
                            (field == "preferred" and mode == "preferred")
                            or (field == "minimum" and mode in {"minimum", "range"})
                            or (field == "maximum" and mode in {"maximum", "range"})
                        ):
                            selected.locator(f'[name="duration-{field}"]').fill(str(value))
                            values[field + "_minutes"] = value
                    expect(selected.locator("[data-duration-capability-note]")).to_contain_text("draft only")
                    draft_only("set_stop_duration", mode, {"duration": values}, selected)
                for role in typed["operations"]["set_stop_role"]["draft_only_roles"]:
                    open_stop()
                    selected = form("set_stop_role")
                    select_native_option(selected.locator('[name="role"]'), role)
                    expect(selected.locator("[data-role-capability-note]")).to_contain_text("draft only")
                    draft_only("set_stop_role", role, {"role": role}, selected)
                protected = typed["operations"]["set_stop_commitment"]["protected_strengths"]
                for strength in typed["vocabularies"]["commitment_strengths"]:
                    if strength in protected:
                        continue
                    open_stop()
                    selected = form("set_stop_commitment")
                    select_native_option(selected.locator('[name="strength"]'), strength)
                    select_native_option(selected.locator('[name="scope_lifetime"]'), "current_repair_session")
                    draft_only(
                        "set_stop_commitment",
                        strength,
                        {"strength": strength, "scope_lifetime": "current_repair_session"},
                        selected,
                    )
                for attribute in typed["vocabularies"]["attributes"]:
                    open_stop()
                    selected = form("set_attribute_constraint")
                    select_native_option(selected.locator('[name="attribute"]'), attribute)
                    if attribute == "existence":
                        selected.locator('[name="attribute_existence"]').check()
                        value = True
                    elif attribute == "day":
                        select_native_option(selected.locator('[name="attribute_day"]'), "6")
                        value = 6
                    elif attribute == "duration":
                        # Exercise the second duration-mode listener alias, then restore the exact request.
                        select_native_option(selected.locator('[name="attribute_duration_mode"]'), "range")
                        select_native_option(selected.locator('[name="attribute_duration_mode"]'), "exact")
                        selected.locator('[name="attribute-duration-preferred"]').fill("60")
                        value = {"mode": "exact", "preferred_minutes": 60, "minimum_minutes": 60, "maximum_minutes": 60}
                    elif attribute == "sequence_order":
                        select_native_option(selected.locator('[name="attribute_order_day"]'), "7")
                        selected.locator('[name="attribute_sequence_index"]').fill("0")
                        value = {"day": 7, "sequence_index": 0}
                    elif attribute == "role":
                        select_native_option(selected.locator('[name="attribute_role"]'), "meal")
                        value = "meal"
                    else:
                        raise AssertionError(f"New attribute requires a real browser input definition: {attribute}")
                    draft_only(
                        "set_attribute_constraint",
                        "attribute:" + attribute,
                        {
                            "attribute": attribute,
                            "value": value,
                            "strength": "prefer_keep",
                            "scope_lifetime": "current_repair_session",
                        },
                        selected,
                    )

                for issue in typed["vocabularies"]["route_issue_types"]:
                    phase = "route_controls"
                    with page.expect_response(
                        lambda response: (
                            response.url.endswith("/selection")
                            and response.request.post_data_json.get("selected_day") == 6
                        )
                    ) as day_selection:
                        page.locator('.day-card[data-day="6"]').click()
                    wait_selected(day_selection.value)
                    expand(page.locator(".textual-map-alternative"))
                    with page.expect_response(
                        lambda response: (
                            response.url.endswith("/selection")
                            and response.request.post_data_json.get("selected_segment_id") == ROUTE_LEG
                        )
                    ) as selection:
                        page.locator(f'[data-geo-route-leg="{ROUTE_LEG}"]').click()
                    wait_selected(selection.value)
                    assert selection.value.json()["session"]["selected_segment_id"] == ROUTE_LEG
                    _hide_interest_layer(page)
                    page.locator("#map-edit-button").click()
                    _map_ack(page)
                    page.locator("#inspect-route-edit").click()
                    expect(page.locator('[data-editor-kind="route"]')).to_be_visible()
                    take_inventory("route_controls_" + issue)
                    preference = page.get_by_role("region", name="Unavailable route preference editing")
                    expect(preference.get_by_role("button", name="Change route preference")).to_be_disabled()
                    expect(preference).to_contain_text("No simulated")
                    if issue == typed["vocabularies"]["route_issue_types"][0]:
                        disabled.append(
                            {
                                "operation": "change_route_preference",
                                "variant": "disabled",
                                "context": plan_context,
                                "selector": ".disabled-capability button",
                                "disabled": True,
                                "visible": True,
                                "label": preference.get_by_role("button", name="Change route preference").inner_text(),
                                "explanation": preference.inner_text(),
                                "forced_interaction": False,
                                "draft_request_delta": 0,
                            }
                        )
                    selected = form("report_route_issue")
                    select_native_option(selected.locator('[name="issue_type"]'), issue)
                    note = "Browser capability test: user observation only, not a verified closure."
                    selected.locator('[name="note"]').fill(note)
                    draft_only(
                        "report_route_issue",
                        issue,
                        {"route_leg_id": ROUTE_LEG, "issue_type": issue, "note": note},
                        selected,
                        target=ROUTE_LEG,
                    )

                if plan_context == "original":
                    duration_parameters = {
                        "duration": {
                            "mode": "range",
                            "preferred_minutes": None,
                            "minimum_minutes": 45,
                            "maximum_minutes": 90,
                        }
                    }
                    replacement_parameters = {"candidate_id": "pfeiffer_big_sur_state_park"}
                    for first in ("duration", "replacement"):
                        phase = "cross_family_" + first + "_first"
                        # First prove replacement is individually selectable with an empty draft.
                        open_stop(5)
                        legacy()
                        page.locator("#registered-candidate").select_option("pfeiffer_big_sur_state_park")
                        expect(page.locator("#draft-replace")).to_be_enabled()
                        if first == "duration":
                            open_stop()
                            selected = form("set_stop_duration")
                            select_native_option(selected.locator('[name="duration_mode"]'), "range")
                            selected.locator('[name="duration-minimum"]').fill("45")
                            selected.locator('[name="duration-maximum"]').fill("90")
                            initial_op, payload = stage(
                                "set_stop_duration",
                                TARGET,
                                duration_parameters,
                                selected.locator('button[type="submit"]'),
                            )
                            open_stop(5)
                            legacy()
                            page.locator("#registered-candidate").select_option("pfeiffer_big_sur_state_park")
                            blocked_control = page.locator("#draft-replace")
                            second_op = {
                                "type": "replace_nearby",
                                "target": "bixby_creek_bridge_viewpoint",
                                "parameters": replacement_parameters,
                            }
                        else:
                            initial_op, payload = stage(
                                "replace_nearby",
                                "bixby_creek_bridge_viewpoint",
                                replacement_parameters,
                                page.locator("#draft-replace"),
                            )
                            open_stop()
                            selected = form("set_stop_duration")
                            select_native_option(selected.locator('[name="duration_mode"]'), "range")
                            selected.locator('[name="duration-minimum"]').fill("45")
                            selected.locator('[name="duration-maximum"]').fill("90")
                            blocked_control = selected.locator('button[type="submit"]')
                            second_op = {
                                "type": "set_stop_duration",
                                "target": TARGET,
                                "parameters": duration_parameters,
                            }
                        before = count_mutations("/draft/operations")
                        expect(blocked_control).to_be_visible()
                        expect(blocked_control).to_be_disabled()
                        assert "combin" in (blocked_control.get_attribute("title") or "").lower()
                        second_control = before_action(page, blocked_control)
                        selected_candidate = (
                            page.locator("#registered-candidate").input_value() if first == "duration" else None
                        )
                        take_inventory(phase)
                        page.locator("#close-map-edit").click()
                        capture(phase)
                        assert count_mutations("/draft/operations") == before
                        assert observed["session"]["draft"] == [payload["operation"]]
                        undo(initial_op)
                        combinations.append(
                            {
                                "first": first,
                                "context": plan_context,
                                "first_operation": initial_op,
                                "second_operation": second_op,
                                "second_control": second_control,
                                "selected_candidate_id": selected_candidate,
                                "second_operation_disabled": True,
                                "second_stage_request_delta": 0,
                                "assertions_passed": True,
                            }
                        )

                capture("final_unchanged")
                record_availability(baseline_availability)
                assert not errors
                assert browser_blocked == []
                assert classify_browser_network(failures, network_policy)["blocking_failure_indexes"] == []
                assert not [row for row in http if row["status"] >= 400]
                assert len({row["file"] for row in http}) == len(http)
                assert count_mutations("/preview") == (1 if plan_context == "accepted_child" else 0)
                assert count_mutations("/accept") == (1 if plan_context == "accepted_child" else 0)
                _write_json(
                    evidence / "browser_assertions.json",
                    {
                        "schema_version": "capability-controls-browser-v1",
                        "context": plan_context,
                        "parent": parent,
                        "final": _map_ack(page),
                        "draft_only_variant_count": len(operations),
                        "disabled_variants": disabled,
                        "cross_family_cases": combinations,
                        "assertions_passed": True,
                        "evaluated_variant_coverage_claimed": False,
                        "remaining_evaluated_variants": {
                            operation: [row["id"] for row in variants if row["feedback_tier"] == "evaluated"]
                            for operation, variants in required["typed_edit_capabilities"].items()
                        },
                    },
                )
            finally:
                if provider_fixture["installed_at"] is not None:
                    current = provider_gate.read_bytes() if provider_gate.exists() else None
                    provider_fixture["before_restore_utf8"] = current.decode() if current is not None else None
                    provider_fixture["before_restore_sha256"] = (
                        hashlib.sha256(current).hexdigest() if current is not None else None
                    )
                    if original_gate is None:
                        provider_gate.unlink(missing_ok=True)
                    else:
                        provider_gate.write_bytes(original_gate)
                    restored = provider_gate.read_bytes() if provider_gate.exists() else None
                    provider_fixture["restored_at"] = datetime.now(UTC).isoformat()
                    provider_fixture["restored_sha256"] = (
                        hashlib.sha256(restored).hexdigest() if restored is not None else None
                    )
                    provider_fixture["restore_matches_original"] = restored == original_gate
                    _write_json(evidence / "nearby-provider-fixture.json", provider_fixture)
                _write_json(
                    evidence / "general_control_inventory.json",
                    {
                        "schema_version": "general-control-inventory-v1",
                        "context": plan_context,
                        "observations": general_inventory,
                        "presence_is_not_execution": True,
                        "absent_is_not_unsupported": True,
                    },
                )
                _write_json(
                    evidence / "general_control_journeys.json",
                    {
                        "schema_version": "general-control-journeys-v1",
                        "context": plan_context,
                        "journeys": general_journeys,
                        "inventory_is_not_execution": True,
                    },
                )
                _write_json(
                    evidence / "general_control_events.json",
                    {
                        "schema_version": "general-control-events-v1",
                        "context": plan_context,
                        "events": prior_general_events + page.evaluate("window.__controlReceiptEvents || []"),
                        "trusted_event_is_not_semantic_completion": True,
                    },
                )
                _write_json(evidence / "http_index.json", http)
                _write_json(evidence / "binary_http_index.json", binary_http)
                _write_json(
                    evidence / "browser_egress_guard.json",
                    {
                        "schema_version": "native-context-loopback-guard-v1",
                        "scope": "Playwright context HTTP requests; not an OS-wide firewall claim",
                        "allowed_hosts": ["localhost", "127.0.0.1", "::1"],
                        "blocked": browser_blocked,
                    },
                )
                _write_json(
                    evidence / "session_wire_index.json",
                    {
                        role: [
                            {
                                "file": item["file"],
                                "session_id": item["session"]["session_id"],
                                "revision": item["session"]["revision"],
                            }
                            for item in rows
                        ]
                        for role, rows in wire_sessions.items()
                    },
                )
                _write_json(
                    evidence / "source_http_index.json", {"latest": source_http, "records": source_http_records}
                )
                _write_json(evidence / "auth_request_observations.json", auth_requests)
                _write_json(evidence / "operation_assertions.json", operations)
                _write_json(evidence / "disabled_control_assertions.json", disabled)
                _write_json(evidence / "cross_family_assertions.json", combinations)
                _write_json(evidence / "console_errors.json", errors)
                _write_json(evidence / "network_failures.json", failures)
                if network_policy is not None:
                    _write_json(
                        evidence / "network_classification.json",
                        {
                            "map_configuration_http_file": map_configuration_http_file,
                            "rendered_map_asset_sources_file": "map_asset_sources.json",
                            **classify_browser_network(failures, network_policy),
                        },
                    )
                _write_json(
                    evidence / "llm_io.json",
                    {
                        "provider_call_count": 0,
                        "llm_input": None,
                        "llm_output": None,
                        "reason": "Only actual direct-edit website controls are exercised; no chat or provider call.",
                    },
                )
        browser.close()
