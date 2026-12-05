from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

import pytest

playwright = pytest.importorskip("playwright.sync_api")
expect = playwright.expect
sync_playwright = playwright.sync_playwright

BASE_URL = os.environ.get("PRODUCT_E2E_BASE_URL")
EVIDENCE_DIR = os.environ.get("PRODUCT_E2E_LIVE_COPILOT_EVIDENCE_DIR")
APPROVED_PROMPT = os.environ.get("PRODUCT_E2E_LIVE_COPILOT_PROMPT")
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
TARGET_STOP_ID = "bixby_creek_bridge_viewpoint"
CANDIDATE_ID = "pfeiffer_big_sur_state_park"
COMBINED_PROMPT = (
    "Replace Bixby Creek Bridge with Pfeiffer Big Sur State Park; set Griffith Observatory duration to 90 minutes."
)


def _hide_interest_layer(page) -> None:
    """Use the real Hide control before route inspection replaces exploration."""
    if page.locator("#close-interest-regions").is_visible():
        page.locator("#close-interest-regions").click()
    expect(page.locator("#map-interest-button")).to_have_attribute("aria-pressed", "false")
    expect(page.locator("#close-interest-regions")).not_to_be_visible()


def _open_visit_details(page) -> None:
    """Use the visible tab before interacting with stop editing controls."""
    page.locator("#destination-tab-visit").click()
    expect(page.locator("#destination-tab-visit")).to_have_attribute("aria-selected", "true")
    expect(page.locator("#destination-panel-visit")).to_be_visible()


def _wait_evidence_route(page) -> str:
    """Wait for a recognized read-only route, without certifying an artifact."""
    heading = page.locator("#workspace-content .route-heading h2")
    expect(heading).to_be_visible()
    expect(heading).to_have_text(re.compile(r"^(Evidence and lineage|Evidence unavailable)$"))
    expect(page.locator("#workspace-content #evidence-back")).to_be_visible()
    title = heading.inner_text().strip()
    if title == "Evidence and lineage":
        expect(
            page.locator("#workspace-content .route-view[data-evidence-plan-id][data-plan-content-hash]")
        ).to_be_visible()
        expect(page.get_by_role("heading", name="5 · Technical lineage", exact=True)).to_be_visible()
    elif title == "Evidence unavailable":
        expect(page.get_by_role("heading", name="Select an artifact-backed option", exact=True)).to_be_visible()
        expect(page.locator("#workspace-content .evidence-card code")).to_have_text(re.compile(r"\S"))
    else:
        raise AssertionError("Unrecognized Evidence route view")
    return title


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _hash_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _runtime_receipt(page, directory: Path) -> dict:
    repository = Path(__file__).resolve().parents[3]
    if str(repository / "scripts") not in sys.path:
        sys.path.insert(0, str(repository / "scripts"))
    from e2e1_runtime_environment import browser_identity, capture_runtime_environment, validate_runtime_environment

    run_id = os.environ["PRODUCT_E2E_RUN_ID"]
    node_id = os.environ["PYTEST_CURRENT_TEST"].removesuffix(" (call)")
    filename = f"runtime_environment_{_hash_text(node_id)[:16]}.json"
    path = directory / filename
    browser = browser_identity(
        page.context.browser, launch_choice="installed_chrome" if CHROME.is_file() else "playwright_chromium"
    )
    if path.is_file():
        record = json.loads(path.read_text(encoding="utf-8"))
        validate_runtime_environment(record, run_id=run_id, root=repository)
        assert record["browser"] == browser, "Actual browser differs from the recorded journey browser"
    else:
        registered = json.loads((repository / "configs/product_route_delta.json").read_text(encoding="utf-8"))
        descriptor = (repository / registered["descriptor_path"]).resolve()
        assert descriptor.is_relative_to((repository / "results/route_deltas").resolve())
        candidates = subprocess.run(
            ["docker", "ps", "--filter", "publish=5000", "--filter", "status=running", "--format", "{{.ID}}"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.splitlines()
        assert len(candidates) == 1 and re.fullmatch(r"[0-9a-f]{12,64}", candidates[0]), (
            "Expected one observed loopback OSRM container"
        )
        scripts = page.locator('script[src*="maplibre-gl.js"]').evaluate_all(
            "elements => elements.map(element => element.src)"
        )
        assert len(scripts) == 1, "Expected the actual page's one MapLibre script"
        map_url = urlsplit(scripts[0])
        record = capture_runtime_environment(
            root=repository,
            run_id=run_id,
            actual_browser=browser,
            osrm_container_id=candidates[0],
            osrm_provenance_path=descriptor.parent / "source-provenance.json",
            app_origin=os.environ["PRODUCT_E2E_BASE_URL"],
            map_origin=f"{map_url.scheme}://{map_url.netloc}",
        )
        _write_json(path, record)
    return {
        "artifact": filename,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "test_nodeid": node_id,
        "browser": browser,
    }


def _capture_ready(page, path: Path) -> None:
    snapshot = """expected => {
      const elements = [...document.querySelectorAll('#geographic-map, [data-compare-map-canvas]')]
        .filter(element => {const rect = element.getBoundingClientRect(); return rect.width > 0 && rect.height > 0;});
      const element = elements[0];
      const canvas = element?.querySelector('canvas');
      if (!canvas || element.dataset.mapReady !== 'true') return false;
      const bounds = element.getBoundingClientRect();
      const surface = canvas.getBoundingClientRect();
      const coverage = Number(element.dataset.mapTileCoverage);
      if (!Number.isFinite(coverage) || coverage < 0.95 || coverage > 1
          || element.dataset.mapCoverageMethod !== 'loaded_tile_projected_union_area_v1'
          || innerWidth !== expected.width || innerHeight !== expected.height
          || bounds.width <= 0 || bounds.height <= 0
          || Math.abs(surface.width - bounds.width) > 1
          || Math.abs(surface.height - bounds.height) > 1
          || !element.dataset.mapReadyAt) return false;
      const visibleMaps = elements.map(item => {
        const rect = item.getBoundingClientRect();
        const canvasRect = item.querySelector('canvas')?.getBoundingClientRect();
        const ratio = Number(item.dataset.mapTileCoverage);
        if (item.dataset.mapReady !== 'true' || !item.dataset.mapReadyAt
            || item.dataset.mapCoverageMethod !== 'loaded_tile_projected_union_area_v1'
            || !Number.isFinite(ratio) || ratio < .95 || ratio > 1
            || !canvasRect || Math.abs(canvasRect.width-rect.width)>1
            || Math.abs(canvasRect.height-rect.height)>1) return null;
        return {plan_id:item.dataset.renderedMapPlanId, plan_content_hash:item.dataset.renderedPlanContentHash,
          geometry_hash:item.dataset.renderedGeometryHash, marker_ids:JSON.parse(item.dataset.renderedMarkerIds || '[]'),
          map_ready_at:item.dataset.mapReadyAt, visible_tile_area_coverage_ratio:ratio,
          container:{width:rect.width,height:rect.height},
          pane:item.closest('[data-compare-map-pane]')?.dataset.compareMapPane || 'trip'};
      });
      if (!visibleMaps.length || visibleMaps.some(item => !item)) return false;
      return {
        map_ready_at: element.dataset.mapReadyAt,
        visible_tile_area_coverage_ratio: coverage,
        coverage_method: element.dataset.mapCoverageMethod,
        container: {width: bounds.width, height: bounds.height},
        canvas: {width: surface.width, height: surface.height},
        rendered_plan_id: element.dataset.renderedMapPlanId,
        rendered_geometry_hash: element.dataset.renderedGeometryHash,
        visible_maps: visibleMaps,
        viewport: {width: innerWidth, height: innerHeight},
      };
    }"""
    expected_viewport = page.viewport_size
    deadline = time.monotonic() + 30
    for attempt in range(4):
        remaining_ms = max(1, int((deadline - time.monotonic()) * 1000))
        ready_handle = page.wait_for_function(snapshot, arg=expected_viewport, timeout=remaining_ms)
        before = ready_handle.json_value()
        ready_handle.dispose()
        runtime_receipt = _runtime_receipt(page, path.parent)
        before = page.evaluate(snapshot, expected_viewport)
        if not before:
            continue
        started_at = page.evaluate("new Date().toISOString()")
        screenshot = page.screenshot(full_page=True)
        after = page.evaluate(snapshot, expected_viewport)
        if after == before:
            readiness = {
                **before,
                "screenshot_started_at": started_at,
                "screenshot_completed_at": page.evaluate("new Date().toISOString()"),
                "stable_readiness_before_and_after": True,
                "capture_attempt": attempt + 1,
                "runtime_environment": runtime_receipt,
            }
            assert readiness["map_ready_at"] <= started_at
            path.write_bytes(screenshot)
            _write_json(path.with_suffix(".readiness.json"), readiness)
            return
        if time.monotonic() >= deadline:
            break
    raise AssertionError("Map readiness changed during screenshot capture; no unstable screenshot was saved.")


def _map_ack(page) -> dict[str, object]:
    handle = page.wait_for_function(
        """() => {
      const stage = document.querySelector('.map-stage');
      const map = document.querySelector('#geographic-map');
      if (!stage || !map || map.dataset.mapReady !== 'true'
          || !/^plan_/.test(stage.dataset.activePlanId || '')
          || !/^[0-9a-f]{16}$/.test(stage.dataset.activePlanContentHash || '')
          || !/^plan_/.test(stage.dataset.renderedMapPlanId || '')
          || !/^[0-9a-f]{64}$/.test(stage.dataset.renderedGeometryHash || '')
          || !(stage.dataset.renderedMarkerIds || '').startsWith('[')) return false;
      try {
        const markerIds = JSON.parse(stage.dataset.renderedMarkerIds);
        if (!Array.isArray(markerIds)) return false;
        return {
          preview_state: stage.dataset.previewState,
          active_plan_id: stage.dataset.activePlanId,
          active_plan_content_hash: stage.dataset.activePlanContentHash,
          rendered_map_plan_id: stage.dataset.renderedMapPlanId,
          rendered_geometry_hash: stage.dataset.renderedGeometryHash,
          rendered_marker_ids: markerIds,
        };
      } catch (_) {
        return false;
      }
    }""",
        timeout=30_000,
    )
    return handle.json_value()


def _credential_safe_body(raw: str) -> tuple[str, list[str]]:
    """Keep exact bytes unless JSON contains credentials; disclose any redaction."""
    try:
        value = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return raw, []
    removed: list[str] = []
    sensitive = {
        "mutation_token",
        "session_token",
        "token_verifier",
        "x-session-token",
        "authorization",
        "api_key",
        "openai_api_key",
    }

    def redact(item, path: str) -> None:
        if isinstance(item, dict):
            for key, child in item.items():
                field = f"{path}/{key}"
                if key.lower() in sensitive:
                    item[key] = "OMITTED_SECRET"
                    removed.append(field)
                else:
                    redact(child, field)
        elif isinstance(item, list):
            for index, child in enumerate(item):
                redact(child, f"{path}/{index}")

    redact(value, "")
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":")) if removed else raw), removed


def _http_record(response, *, response_body: str | None = None) -> dict[str, object]:
    request_body = response.request.post_data or ""
    if response_body is None:
        response_body = response.body().decode("utf-8")
    original_request_hash = _hash_text(request_body)
    original_response_hash = _hash_text(response_body)
    request_body, request_redactions = _credential_safe_body(request_body)
    response_body, response_redactions = _credential_safe_body(response_body)
    return {
        "schema_version": "e2e1-product-http-io-v1",
        "method": response.request.method,
        "url": response.url,
        "request_body_utf8": request_body,
        "request_body_sha256": _hash_text(request_body),
        "response_status_code": response.status,
        "response_body_utf8": response_body,
        "response_body_sha256": _hash_text(response_body),
        "request_original_body_sha256": original_request_hash,
        "response_original_body_sha256": original_response_hash,
        "credential_redactions": {"request": request_redactions, "response": response_redactions},
        "body_capture": "credential_redacted" if request_redactions or response_redactions else "exact_utf8",
        "request_headers_persisted": False,
        "response_headers_persisted": False,
        "authorization_persisted": False,
        "session_token_persisted": False,
    }


def _action_name(label: str) -> re.Pattern[str]:
    """A proposal button's accessible name is its label, optionally followed by ": <the change>"."""
    return re.compile(rf"^{re.escape(label)}(?::\s.*)?$")


def _sse_events(raw: str) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    for frame in raw.replace("\r\n", "\n").split("\n\n"):
        if not frame.strip():
            continue
        data_lines = [line.removeprefix("data:").lstrip() for line in frame.splitlines() if line.startswith("data:")]
        event = json.loads("\n".join(data_lines))
        events.append(event)
    return events


@contextmanager
def _preserve_browser_evidence(context, page, evidence_dir, errors):
    """Always finalize the real recording and preserve the observed failure."""
    try:
        yield
    except Exception as error:
        try:
            runtime_state = page.evaluate("""() => ({
              map: {...document.querySelector('#geographic-map')?.dataset},
              stage: {...document.querySelector('.map-stage')?.dataset},
              status: document.querySelector('#map-render-status')?.textContent,
              status_attributes: {...document.querySelector('#map-render-status')?.dataset},
              compare_maps: [...document.querySelectorAll('[data-compare-map-pane]')].map(pane => {
                const map = pane.querySelector('[data-compare-map-canvas]');
                const rect = map?.getBoundingClientRect();
                const canvas = map?.querySelector('canvas')?.getBoundingClientRect();
                const status = pane.querySelector('[data-compare-map-status]');
                return {pane:pane.dataset.compareMapPane,hidden:pane.hidden,
                  map:{...map?.dataset},status:status?.textContent,status_attributes:{...status?.dataset},
                  container:rect ? {x:rect.x,y:rect.y,width:rect.width,height:rect.height} : null,
                  canvas:canvas ? {width:canvas.width,height:canvas.height} : null};
              }),
              viewport: {width:innerWidth,height:innerHeight}, url:location.href,
              inspector: {title:document.querySelector('#map-context-title')?.textContent,
                selected_tab:document.querySelector('[data-destination-tab][aria-selected=true]')?.dataset.destinationTab},
              recovery: (()=>{const e=document.querySelector('#mutation-recovery-banner');
                return e?{hidden:e.hidden,text:e.hidden?null:e.textContent}:null;})(),
              proposal_controls:[...document.querySelectorAll('.copilot-proposal-actions button')]
                .map(e=>({text:e.textContent,disabled:e.disabled})),
            })""")
        except Exception as state_error:
            runtime_state = {"read_failure": type(state_error).__name__}
        failure_frame = {
            "file": "browser_failure.png",
            "captured": False,
            "readiness_bound": False,
            "scope": "Raw failure-time UI; not a verified map-readiness checkpoint",
            "started_at": datetime.now(UTC).isoformat(),
        }
        try:
            page.screenshot(path=str(evidence_dir / failure_frame["file"]), full_page=True, timeout=5_000)
            failure_frame["captured"] = True
        except Exception as capture_error:
            failure_frame["capture_error"] = type(capture_error).__name__
        failure_frame["completed_at"] = datetime.now(UTC).isoformat()
        _write_json(
            evidence_dir / "browser_failure.json",
            {
                "schema_version": "e2e1-browser-failure-v1",
                "assertions_passed": False,
                "error_type": type(error).__name__,
                "message": str(error),
                "observed_at": datetime.now(UTC).isoformat(),
                "runtime_state": runtime_state,
                "failure_frame": failure_frame,
                **errors,
            },
        )
        raise
    finally:
        video = page.video
        context.close()
        if video is not None:
            video.save_as(str(evidence_dir / "website_journey.webm"))
            video.delete()


# Same read-only constructor observation as waypoint_ui_fixture, colocated here
# so every consumer already pins this helper in deterministic_source_inputs.
OVERLAY_MAP_OBSERVER = """(() => {
  const maps=[];
  Object.defineProperty(window,'__e2eObservedMaps',{value:maps});
  let library;
  Object.defineProperty(window,'maplibregl',{configurable:true,get(){return library;},set(value){
    library=value;
    const OriginalMap=value.Map;
    value.Map=new Proxy(OriginalMap,{construct(target,args,newTarget){
      const map=Reflect.construct(target,args,newTarget);maps.push(map);return map;
    }});
  }});
})();"""


def _mobile_map_page_flow(page, root: Path, *, expected_selected_id, mobile_notices) -> None:
    root.mkdir(parents=True, exist_ok=True)
    record = {
        "schema_version": "mobile-map-page-flow-v1",
        "scope": "single_owner_mobile_page_flow",
        "assertions_passed": False,
        "targets": [],
        "commands": [],
    }
    state = r"""expected => {
      const w=document.querySelector('#workspace-content'),s=document.querySelector('.map-stage'),doc=document.scrollingElement;
      const scroller=['auto','scroll'].includes(getComputedStyle(w).overflowY)&&w.scrollHeight>w.clientHeight?w:doc;
      const kind=scroller===doc?'document':'workspace',offset=doc.scrollTop+(scroller===w?w.scrollTop:0);
      const maps=window.__e2eObservedMaps,m=[...maps].reverse().find(x=>x.getContainer().id==='geographic-map'&&x.getContainer().isConnected);
      const plan=s.dataset.renderedMapPlanId,features=m.getStyle().sources['v2-stops'].data.features;
      const witness=f=>({stop_id:f.properties.stop_id,plan_id:f.properties.plan_id}),center=m.getCenter();
      const drawn=[...new Map(m.queryRenderedFeatures({layers:['v2-stops-selected-day']}).map(f=>[JSON.stringify(witness(f)),witness(f)])).values()].sort((a,b)=>JSON.stringify(a).localeCompare(JSON.stringify(b)));
      const f=features.find(x=>x.properties.stop_id===expected&&x.properties.plan_id===plan),p=f?m.project(f.geometry.coordinates):null,r=m.getContainer().getBoundingClientRect();
      const marker=expected===null?null:{feature:f?{...witness(f),coordinates:f.geometry.coordinates}:null,
        drawn:p?m.queryRenderedFeatures(p,{layers:['v2-stops-selected-day']}).map(witness):[],
        unoccluded:p&&[[0,0],[-10,0],[10,0],[0,-10],[0,10]].every(([x,y])=>document.elementFromPoint(r.left+p.x+x,r.top+p.y+y)===m.getCanvas())};
      const panelSelector='.geographic-canvas,.map-preview-summary,.map-note,.map-accessibility-panel,.map-legend,.map-attribution,.map-context-card,.poi-candidate-drawer,.interest-map-summary,.draft-bar';
      const panels=[...s.children].filter(e=>e.matches(panelSelector)&&e.getClientRects().length&&getComputedStyle(e).display!=='none').map(e=>{
        const b=e.getBoundingClientRect();return {classes:e.className,position:getComputedStyle(e).position,top:b.top+offset,bottom:b.bottom+offset};});
      const owner=e=>{for(let p=e;p;p=p.parentElement)if((p===doc||['auto','scroll'].includes(getComputedStyle(p).overflowY))&&p.scrollHeight>p.clientHeight)return p;return null;};
      const wr=w.getBoundingClientRect(),top=Math.max(0,wr.top),bottom=Math.min(innerHeight,wr.bottom),left=Math.max(0,wr.left),right=Math.min(innerWidth,wr.right);
      const point=[[left+2,(top+bottom)/2],[right-2,(top+bottom)/2],[left+2,top+(bottom-top)/4],[right-2,bottom-(bottom-top)/4]]
        .map(([x,y])=>({x,y,hit:document.elementFromPoint(x,y)})).find(p=>p.hit&&w.contains(p.hit)&&!p.hit.closest('.geographic-canvas')&&owner(p.hit)===scroller);
      return {owner:{kind,top:scroller.scrollTop,left:scroller.scrollLeft,range:scroller.scrollHeight-scroller.clientHeight},
        document_scroll:{top:doc.scrollTop,left:doc.scrollLeft},workspace_scroll:{top:w.scrollTop,left:w.scrollLeft},stage_top:s.scrollTop,stage_overflow:getComputedStyle(s).overflowY,
        others:[...document.querySelectorAll('*')].map((e,i)=>({e,i})).filter(({e})=>e!==scroller&&(e===w||e===s||e===doc||e.scrollHeight>e.clientHeight||e.scrollWidth>e.clientWidth)).map(({e,i})=>[i,e.id,e.scrollTop,e.scrollLeft]),
        panels,point:point?{x:point.x,y:point.y}:null,identity:{instance:maps.indexOf(m),plan,camera:[center.lng,center.lat,m.getZoom(),m.getBearing(),m.getPitch()],
          selected:[...new Set([...document.querySelectorAll('[data-geo-stop][aria-pressed=true]')].map(e=>e.dataset.geoStop))].sort(),drawn,marker,
          draft:document.querySelector('.draft-bar').innerText,buttons:[...document.querySelectorAll('.draft-bar button')].map(e=>[e.id,e.disabled,e.textContent])}};
    }"""
    probe = r"""selector => {
      const e=document.querySelector(selector);if(!e)return {selector,readable:false};const r=e.getBoundingClientRect();
      let l=Math.max(0,r.left),t=Math.max(0,r.top),b=Math.min(innerHeight,r.bottom),right=Math.min(innerWidth,r.right),painted=true;
      for(let p=e;p;p=p.parentElement){const s=getComputedStyle(p),v=p.getBoundingClientRect();painted=painted&&s.display!=='none'&&s.visibility==='visible'&&Number(s.opacity)>0;
        const x=p===document.scrollingElement?0:v.left+p.clientLeft,y=p===document.scrollingElement?0:v.top+p.clientTop;
        if(p!==e&&s.overflowX!=='visible'){l=Math.max(l,x);right=Math.min(right,x+p.clientWidth);}
        if(p!==e&&s.overflowY!=='visible'){t=Math.max(t,y);b=Math.min(b,y+p.clientHeight);}}
      const points=[[.5,.5],[.1,.1],[.9,.1],[.1,.9],[.9,.9]].map(([x,y])=>{const hit=document.elementFromPoint(r.left+r.width*x,r.top+r.height*y);return {unoccluded:!!hit&&(hit===e||e.contains(hit))};});
      const toolbar=document.querySelector('.workspace-toolbar')?.getBoundingClientRect(),nav=document.querySelector('.mobile-nav')?.getBoundingClientRect();
      t=Math.max(t,toolbar?.bottom||0);b=Math.min(b,nav?.top??innerHeight);
      const ratio=r.width*r.height>0?Math.max(0,right-l)*Math.max(0,b-t)/(r.width*r.height):0;
      return {selector,text:e.innerText,rect:{x:r.x,y:r.y,width:r.width,height:r.height},points,visible_ratio:ratio,
        band:{top:Math.max(0,toolbar?.bottom||0),bottom:Math.min(innerHeight,nav?.top??innerHeight)},
        readable:painted&&ratio>=.98&&points.every(p=>p.unoccluded)};
    }"""
    selectors = [".textual-map-alternative > summary", ".map-legend", ".map-attribution a"]
    if mobile_notices:
        selectors += ["#map-render-status", ".interest-map-summary"]
    selectors += ["#inline-undo", "#inline-preview"]
    errors, before = [], None

    def wheel_to(delta, deadline):
        current = page.evaluate(state, expected_selected_id)
        assert current["point"] and current["owner"]["range"] > 0, current
        assert current["owner"]["kind"] == before["owner"]["kind"], current
        target = max(0, min(current["owner"]["range"], current["owner"]["top"] + delta))
        assert target != current["owner"]["top"], current
        command = {"delta_y": delta, "before": current}
        record["commands"].append(command)
        page.mouse.move(**current["point"])
        page.mouse.wheel(0, delta)
        remaining = (deadline - time.monotonic()) * 1000
        assert remaining > 0, "mobile_page_flow_scroll_budget_exhausted"
        page.wait_for_function(
            "v=>(v.kind==='document'?document.scrollingElement:document.querySelector('#workspace-content')).scrollTop===v.top",
            arg={"kind": current["owner"]["kind"], "top": target},
            timeout=remaining,
        )
        command["after"] = page.evaluate(state, expected_selected_id)
        assert command["after"]["others"] == before["others"], command
        assert (command["after"]["owner"]["top"] - current["owner"]["top"]) * delta > 0, command

    try:
        page.evaluate("""() => {window.__mobileFlowWheels=[];window.__mobileFlowWheel=e=>{
          const w=document.querySelector('#workspace-content'),doc=document.scrollingElement;
          let owner=null;for(let p=e.target;p instanceof Element;p=p.parentElement){if((p===doc||['auto','scroll'].includes(getComputedStyle(p).overflowY))&&p.scrollHeight>p.clientHeight){owner=p;break;}}
          window.__mobileFlowWheels.push({trusted:e.isTrusted,delta_y:e.deltaY,owner:owner===doc?'document':owner===w?'workspace':'other',
            workspace:w.contains(e.target),canvas:!!e.target.closest('.geographic-canvas')});};
          document.addEventListener('wheel',window.__mobileFlowWheel,{capture:true,passive:true});}""")
        record["map_before"] = _map_ack(page)
        before = record["before"] = page.evaluate(state, expected_selected_id)
        assert before["stage_top"] == 0 and before["stage_overflow"] == "visible", before
        tags = [
            "canvas"
            if "geographic-canvas" in p["classes"].split()
            else "summary"
            if "map-preview-summary" in p["classes"].split()
            else "panel"
            for p in before["panels"]
        ]
        assert tags.count("canvas") == 1 and tags.count("summary") <= 1, before
        assert tags[:2] == ["summary", "canvas"] if "summary" in tags else tags[0] == "canvas", before
        assert all(
            p["position"] == "static" for p, tag in zip(before["panels"], tags, strict=True) if tag != "canvas"
        ), before
        assert all(a["bottom"] <= b["top"] + 1 for a, b in zip(before["panels"], before["panels"][1:], strict=False)), (
            before
        )
        identity = before["identity"]
        assert identity["plan"] == record["map_before"]["rendered_map_plan_id"] and identity["drawn"], identity
        assert identity["selected"] == ([] if expected_selected_id is None else [expected_selected_id]), identity
        assert all(f["plan_id"] == identity["plan"] for f in identity["drawn"]), identity
        if expected_selected_id is not None:
            marker = identity["marker"]
            assert marker["feature"] and marker["unoccluded"], marker
            assert {"stop_id": expected_selected_id, "plan_id": identity["plan"]} in marker["drawn"], marker
        if mobile_notices:
            expect(page.locator("#map-render-status")).to_have_class("map-render-status is-warning")
        _capture_ready(page, root / "initial.png")
        for selector in selectors:
            page.locator(selector).scroll_into_view_if_needed(timeout=30_000)
            deadline = time.monotonic() + 30
            for _ in range(4):
                target = page.evaluate(probe, selector)
                if target["readable"]:
                    break
                rect, band = target["rect"], target["band"]
                delta = round(rect["y"] + rect["height"] / 2 - (band["top"] + band["bottom"]) / 2)
                assert delta, target
                wheel_to(delta, deadline)
            item = {"probe": page.evaluate(probe, selector), "state": page.evaluate(state, expected_selected_id)}
            record["targets"].append(item)
            assert item["probe"]["readable"] and item["probe"]["text"].strip(), item
            assert item["state"]["stage_top"] == 0 and item["state"]["others"] == before["others"], item
            assert item["state"]["owner"]["kind"] == before["owner"]["kind"], item
            assert item["state"]["owner"]["left"] == before["owner"]["left"], item
    except BaseException as error:
        errors.append(error)
    try:
        assert before is not None
        deadline = time.monotonic() + 30
        for _ in range(4):
            current = page.evaluate(state, expected_selected_id)
            assert current["stage_top"] == 0 and current["others"] == before["others"], current
            assert current["owner"]["kind"] == before["owner"]["kind"], current
            distance = before["owner"]["top"] - current["owner"]["top"]
            if distance == 0 and record["commands"]:
                break
            delta = distance or (80 if current["owner"]["top"] < current["owner"]["range"] else -80)
            wheel_to(delta, deadline)
        _capture_ready(page, root / "restored.png")
        after = record["after"] = page.evaluate(state, expected_selected_id)
        assert after["owner"] == before["owner"] and after["others"] == before["others"], record
        assert (
            after["stage_top"] == 0 and after["identity"] == before["identity"] and after["panels"] == before["panels"]
        ), record
        assert _map_ack(page) == record["map_before"], record
    except BaseException as error:
        errors.append(error)
    try:
        record["events"] = page.evaluate("""() => {
          document.removeEventListener('wheel',window.__mobileFlowWheel,true);return window.__mobileFlowWheels;
        }""")
        assert before is not None and any(
            e["trusted"] and e["workspace"] and not e["canvas"] and e["owner"] == before["owner"]["kind"]
            for e in record["events"]
        ), record
    except BaseException as error:
        errors.append(error)
    record["assertions_passed"] = not errors
    record["errors"] = [{"type": type(e).__name__, "message": str(e)} for e in errors]
    try:
        _write_json(root / "reachability.json", record)
    except BaseException as error:
        errors.append(error)
    if errors:
        for additional in errors[1:]:
            errors[0].add_note(f"Mobile page-flow finalization: {type(additional).__name__}: {additional}")
        raise errors[0]


def _map_overlay_reachability(page, root: Path, *, expected_selected_id, mobile_notices=False) -> None:
    """Prove this stage-owned scenario, without attempting other scroll owners."""
    if page.evaluate(
        "innerWidth<=820 && !!document.querySelector('.geographic-map-stage:not(.compare-map-stage) > .geographic-canvas')"
    ):
        return _mobile_map_page_flow(
            page, root, expected_selected_id=expected_selected_id, mobile_notices=mobile_notices
        )
    root.mkdir(parents=True, exist_ok=True)
    probe = r"""selector => {
      const e=document.querySelector(selector);
      if(!e)return {selector,present:false,readable:false};
      const r=e.getBoundingClientRect(),style=getComputedStyle(e);
      let left=Math.max(0,r.left),top=Math.max(0,r.top),right=Math.min(innerWidth,r.right),bottom=Math.min(innerHeight,r.bottom);
      let painted=style.display!=='none'&&style.visibility==='visible'&&Number(style.opacity)>0;
      for(let p=e.parentElement;p;p=p.parentElement){
        const s=getComputedStyle(p),b=p.getBoundingClientRect();
        const x=p===document.scrollingElement?0:b.left+p.clientLeft;
        const y=p===document.scrollingElement?0:b.top+p.clientTop;
        painted=painted&&s.display!=='none'&&s.visibility==='visible'&&Number(s.opacity)>0;
        if(s.overflowX!=='visible'){left=Math.max(left,x);right=Math.min(right,x+p.clientWidth);}
        if(s.overflowY!=='visible'){top=Math.max(top,y);bottom=Math.min(bottom,y+p.clientHeight);}
      }
      const ratio=r.width*r.height>0?Math.max(0,right-left)*Math.max(0,bottom-top)/(r.width*r.height):0;
      const points=[[.5,.5],[.1,.1],[.9,.1],[.1,.9],[.9,.9]].map(([dx,dy])=>{
        const x=r.left+r.width*dx,y=r.top+r.height*dy,hit=document.elementFromPoint(x,y);
        return {x,y,unoccluded:!!hit&&(hit===e||e.contains(hit)),
          hit:hit?{tag:hit.tagName,id:hit.id,class_name:String(hit.className)}:null};
      });
      return {selector,present:true,rect:{left:r.left,top:r.top,right:r.right,bottom:r.bottom,width:r.width,height:r.height},
        clip:{left,top,right,bottom},visible_ratio:ratio,points,
        readable:painted&&ratio>=.98&&points.every(point=>point.unoccluded)};
    }"""
    snapshot = """expected => {
      const map=[...window.__e2eObservedMaps].reverse().find(m=>m.getContainer().id==='geographic-map'&&m.getContainer().isConnected);
      const center=map.getCenter(),stage=document.querySelector('.map-stage'),workspace=document.querySelector('#workspace-content');
      const selected=[...new Set([...document.querySelectorAll('[data-geo-stop][aria-pressed=true]')].map(e=>e.dataset.geoStop))].sort();
      const plan=stage.dataset.renderedMapPlanId,features=map.getStyle().sources['v2-stops'].data.features;
      const feature=features.find(f=>f.properties.stop_id===expected&&f.properties.plan_id===plan);
      const witness=f=>({stop_id:f.properties.stop_id,plan_id:f.properties.plan_id});
      const drawn=[...new Map(map.queryRenderedFeatures({layers:['v2-stops-selected-day']})
        .map(f=>[JSON.stringify(witness(f)),witness(f)])).values()].sort((a,b)=>JSON.stringify(a).localeCompare(JSON.stringify(b)));
      let marker=null;
      if(expected!==null){
        marker={id:expected,source_feature:feature?{...witness(feature),coordinates:feature.geometry.coordinates}:null};
        if(feature){
          const p=map.project(feature.geometry.coordinates),r=map.getContainer().getBoundingClientRect();
          const atPoint=map.queryRenderedFeatures(p,{layers:['v2-stops-selected-day']});
          Object.assign(marker,{point:{x:p.x,y:p.y},coordinates:feature.geometry.coordinates,
            drawn_ids:atPoint.map(f=>f.properties.stop_id),drawn_features:atPoint.map(witness),
            probes:[[0,0],[-10,0],[10,0],[0,-10],[0,10]].map(([dx,dy])=>{
              const x=r.left+p.x+dx,y=r.top+p.y+dy,hit=document.elementFromPoint(x,y);
              return {x,y,unoccluded:hit===map.getCanvas()};
            })});
        }
      }
      return {camera:{center:[center.lng,center.lat],zoom:map.getZoom(),bearing:map.getBearing(),pitch:map.getPitch()},
        selected_ids:selected,rendered_plan_id:plan,drawn_marker_ids:[...new Set(drawn.map(f=>f.stop_id))].sort(),
        drawn_marker_features:drawn,marker,
        stage:{top:stage.scrollTop,left:stage.scrollLeft,height:stage.scrollHeight,client_height:stage.clientHeight},
        document_scroll:{top:document.scrollingElement.scrollTop,left:document.scrollingElement.scrollLeft},
        workspace_scroll:{top:workspace.scrollTop,left:workspace.scrollLeft},
        dock_open:!document.querySelector('#copilot-dock').hidden,inspector_count:document.querySelectorAll('.destination-details').length,
        draft:{text:document.querySelector('.draft-bar').innerText,
          buttons:[...document.querySelectorAll('.draft-bar button')].map(e=>({id:e.id,disabled:e.disabled,text:e.textContent}))}};
    }"""
    scroll_state = """() => {
      const stage=document.querySelector('.map-stage'),workspace=document.querySelector('#workspace-content'),doc=document.scrollingElement;
      const r=stage.getBoundingClientRect(),style=getComputedStyle(stage);
      const anchor=document.querySelector('.draft-bar strong'),ar=anchor.getBoundingClientRect();
      const point={x:ar.left+ar.width/2,y:ar.top+ar.height/2},hit=document.elementFromPoint(point.x,point.y);
      let owner=null,unexpectedOwner=null;
      for(let p=hit;p;p=p.parentElement){
        if(['auto','scroll'].includes(getComputedStyle(p).overflowY)&&p.scrollHeight>p.clientHeight){
          if(!owner)owner=p;
          if(p!==stage&&p!==workspace&&p!==doc)unexpectedOwner={tag:p.tagName,id:p.id,class_name:String(p.className)};
        }
      }
      const clip={left:Math.max(0,r.left+stage.clientLeft),right:Math.min(innerWidth,r.left+stage.clientLeft+stage.clientWidth),
        top:Math.max(0,r.top+stage.clientTop),bottom:Math.min(innerHeight,r.top+stage.clientTop+stage.clientHeight)};
      for(let p=stage.parentElement;p;p=p.parentElement){
        const s=getComputedStyle(p),b=p.getBoundingClientRect(),x=p===document.scrollingElement?0:b.left+p.clientLeft,
          y=p===document.scrollingElement?0:b.top+p.clientTop;
        if(s.overflowX!=='visible'){clip.left=Math.max(clip.left,x);clip.right=Math.min(clip.right,x+p.clientWidth);}
        if(s.overflowY!=='visible'){clip.top=Math.max(clip.top,y);clip.bottom=Math.min(clip.bottom,y+p.clientHeight);}
      }
      const bar=document.querySelector('.draft-bar'),br=bar.getBoundingClientRect(),usable={...clip};
      if(getComputedStyle(bar).position==='sticky'&&br.bottom>clip.top&&br.top<clip.bottom)usable.bottom=Math.min(usable.bottom,br.top);
      const owners=[{key:'stage',element:stage},{key:'workspace',element:workspace},{key:'document',element:doc}]
        .map(({key,element})=>({key,stage:key==='stage',top:element.scrollTop,left:element.scrollLeft}));
      return {stage:{top:stage.scrollTop,left:stage.scrollLeft,range:stage.scrollHeight-stage.clientHeight,overflow_y:style.overflowY},
        owners,clip,usable,unexpected_owner:unexpectedOwner,anchor:{point,contained:stage.contains(anchor),hit_inside:!!hit&&(anchor===hit||anchor.contains(hit)),
          nearest_owner_is_stage:owner===stage,hit:hit?{tag:hit.tagName,id:hit.id,class_name:String(hit.className)}:null,
          nearest_owner:owner?{tag:owner.tagName,id:owner.id,class_name:String(owner.className)}:null}};
    }"""
    selectors = (
        ["#map-render-status", ".textual-map-alternative > summary", ".interest-map-summary"]
        if mobile_notices
        else [".map-legend", ".map-attribution a"]
    ) + ["#inline-undo", "#inline-preview"]
    record = {
        "schema_version": "map-overlay-reachability-v2",
        "commands": [],
        "targets": [],
        "mobile_notices": mobile_notices,
        "expected_selected_id": expected_selected_id,
        "assertions_passed": False,
        "classification": "pending_native_measurement",
    }

    def guard(condition, reason, observation):
        if not condition:
            record["classification"] = "guard_mismatch"
            record["guard_mismatch"] = {"reason": reason, "observation": observation}
            raise AssertionError(f"overlay_stage_scroll_guard_mismatch:{reason}")

    def stage_wheel(delta, selector, deadline):
        current = page.evaluate(scroll_state)
        anchor = page.evaluate(probe, ".draft-bar strong")
        facts = {"selector": selector, "state": current, "anchor": anchor, "delta_y": delta}
        guard(
            current["stage"]["overflow_y"] in {"auto", "scroll"} and current["stage"]["range"] > 0,
            "stage_has_no_supported_scroll_range",
            facts,
        )
        guard(current["unexpected_owner"] is None, "unexpected_scroll_owner_in_anchor_chain", facts)
        guard(
            anchor["readable"]
            and current["anchor"]["contained"]
            and current["anchor"]["hit_inside"]
            and current["anchor"]["nearest_owner_is_stage"],
            "anchor_not_owned_by_scrollable_stage",
            facts,
        )
        guard(
            [o for o in current["owners"] if not o["stage"]] == record["other_owners_before"],
            "nonstage_scroll_drift_before_wheel",
            facts,
        )
        remaining = (deadline - time.monotonic()) * 1000
        guard(remaining > 0, "existing_30s_scroll_budget_exhausted", facts)
        guard(
            delta != 0
            and (
                (delta > 0 and current["stage"]["top"] < current["stage"]["range"])
                or (delta < 0 and current["stage"]["top"] > 0)
            ),
            "stage_cannot_move_toward_target",
            facts,
        )
        command = {**facts, "event_start": page.evaluate("window.__overlayWheelEvents.length")}
        record["commands"].append(command)
        point = current["anchor"]["point"]
        page.mouse.move(point["x"], point["y"])
        page.mouse.wheel(0, delta)
        try:
            page.wait_for_function(
                """before => {
              const stage=document.querySelector('.map-stage'),workspace=document.querySelector('#workspace-content'),doc=document.scrollingElement;
              const owners={stage,workspace,document:doc};
              return before.owners.some(old=>owners[old.key].scrollTop!==old.top||owners[old.key].scrollLeft!==old.left);
            }""",
                arg=current,
                timeout=remaining,
            )
        except playwright.TimeoutError as error:
            command["after"] = page.evaluate(scroll_state)
            record["classification"] = "guard_mismatch"
            record["guard_mismatch"] = {"reason": "wheel_produced_no_observed_stage_motion", "command": command}
            raise AssertionError("overlay_stage_scroll_guard_mismatch:no_observed_stage_motion") from error
        command["after"] = page.evaluate(scroll_state)
        command["stage_delta"] = command["after"]["stage"]["top"] - current["stage"]["top"]
        command["events"] = page.evaluate("start=>window.__overlayWheelEvents.slice(start)", command["event_start"])
        guard(
            [o for o in command["after"]["owners"] if not o["stage"]] == record["other_owners_before"],
            "root_workspace_or_other_owner_drift",
            command,
        )
        guard(command["stage_delta"] * delta > 0, "wheel_did_not_move_stage_in_requested_direction", command)
        guard(
            any(
                e["type"] == "wheel" and e["trusted"] and e["stage_contains_target"] and e["anchor_contains_target"]
                for e in command["events"]
            ),
            "missing_trusted_stage_anchor_wheel",
            command,
        )

    def restore_stage():
        record["restoration_attempted"] = True
        deadline = time.monotonic() + 30
        for _ in range(8):
            current = page.evaluate(scroll_state)
            distance = record["scroll_before"]["stage"]["top"] - current["stage"]["top"]
            if distance == 0:
                break
            band = current["usable"]["bottom"] - current["usable"]["top"]
            guard(band > 0, "no_stage_visible_band_for_restoration", current)
            delta = max(-band / 2, min(band / 2, distance))
            stage_wheel(delta, "restore_stage", deadline)
        record["scroll_after"] = page.evaluate(scroll_state)
        guard(
            record["scroll_after"]["owners"] == record["scroll_before"]["owners"],
            "scroll_owners_not_restored",
            record["scroll_after"],
        )

    primary_failure = None
    try:
        page.evaluate("""() => {
          window.__overlayWheelEvents=[];
          window.__overlayWheelListener=event=>{
            const stage=document.querySelector('.map-stage'),anchor=document.querySelector('.draft-bar strong'),target=event.target;
            window.__overlayWheelEvents.push({type:event.type,trusted:event.isTrusted,delta_y:event.deltaY??null,
              stage_contains_target:target instanceof Node&&stage.contains(target),target_is_stage:target===stage,
              anchor_contains_target:target instanceof Node&&(target===anchor||anchor.contains(target)),
              target:{tag:target.tagName??null,id:target.id??null,class_name:String(target.className??'')},
              scroll_top:stage.scrollTop,at:new Date().toISOString()});
          };
          for(const type of ['wheel','scroll'])document.addEventListener(type,window.__overlayWheelListener,{capture:true,passive:true});
        }""")
        record["map_before"] = _map_ack(page)
        record["before"] = page.evaluate(snapshot, expected_selected_id)
        record["scroll_before"] = page.evaluate(scroll_state)
        record["other_owners_before"] = [o for o in record["scroll_before"]["owners"] if not o["stage"]]
        guard(record["before"]["stage"]["top"] == 0, "initial_stage_scroll_not_zero", record["scroll_before"])
        _capture_ready(page, root / "initial.png")
        assert record["before"]["drawn_marker_ids"], record["before"]
        expected_dom = [] if expected_selected_id is None else [expected_selected_id]
        assert record["before"]["selected_ids"] == expected_dom, record["before"]
        expected_plan = record["map_before"]["rendered_map_plan_id"]
        assert record["before"]["rendered_plan_id"] == expected_plan, record["before"]
        assert all(f["plan_id"] == expected_plan for f in record["before"]["drawn_marker_features"]), record["before"]
        initial_marker = record["before"]["marker"]
        if expected_selected_id is not None:
            assert initial_marker is not None and initial_marker["id"] == expected_selected_id, record["before"]
            assert initial_marker["source_feature"] is not None, initial_marker
            assert initial_marker["source_feature"]["plan_id"] == expected_plan, initial_marker
            assert initial_marker["id"] in initial_marker["drawn_ids"], initial_marker
            assert {"stop_id": expected_selected_id, "plan_id": expected_plan} in initial_marker["drawn_features"], (
                initial_marker
            )
            assert all(point["unoccluded"] for point in initial_marker["probes"]), initial_marker
        else:
            assert initial_marker is None, record["before"]
        if mobile_notices:
            expect(page.locator("#map-render-status")).to_have_class("map-render-status is-warning")
            panel = page.locator(".map-accessibility-panel").bounding_box()
            notice = page.locator(".interest-map-summary").bounding_box()
            record["notice_boxes"] = {"accessibility": panel, "interest": notice}
            assert panel and notice and notice["y"] >= panel["y"] + panel["height"] + 6, record["notice_boxes"]
            simultaneous = [page.evaluate(probe, selector) for selector in selectors[:3]]
            record["simultaneous_notices"] = simultaneous
            assert all(item["readable"] for item in simultaneous), simultaneous
        for index, selector in enumerate(selectors):
            item = {"selector": selector, "before": page.evaluate(probe, selector), "steps": []}
            record["targets"].append(item)
            deadline = time.monotonic() + 30
            for _ in range(8):
                current = page.evaluate(probe, selector)
                if current["readable"]:
                    break
                owner = page.evaluate(scroll_state)
                band, rect = owner["usable"], current.get("rect")
                guard(rect is not None and band["bottom"] > band["top"], "target_or_visible_band_missing", owner)
                guard(
                    rect["left"] >= band["left"] and rect["right"] <= band["right"],
                    "target_requires_unsupported_horizontal_or_outer_scroll",
                    {"target": current, "owner": owner},
                )
                distance = (
                    (rect["bottom"] - band["bottom"])
                    if rect["bottom"] > band["bottom"]
                    else (rect["top"] - band["top"])
                )
                guard(
                    rect["bottom"] > band["bottom"] or rect["top"] < band["top"],
                    "target_inside_visible_band_but_hit_probes_blocked",
                    {"target": current, "owner": owner},
                )
                limit = max(1, (band["bottom"] - band["top"]) / 2)
                delta = min(distance + 8, limit) if distance > 0 else max(distance - 8, -limit)
                item["steps"].append({"target": current, "owner": owner, "delta_y": delta})
                stage_wheel(delta, selector, deadline)
                _capture_ready(page, root / f"target_{index}_step_{len(item['steps'])}.png")
            item["after"] = page.evaluate(probe, selector)
            _capture_ready(page, root / f"target_{index}.png")
            if not item["after"]["readable"]:
                record["classification"] = "bounded_reachability_not_established"
            assert item["after"]["readable"], item
        restore_stage()
        _capture_ready(page, root / "restored.png")
        record["after"] = page.evaluate(snapshot, expected_selected_id)
        record["map_after"] = _map_ack(page)
        assert record["map_after"] == record["map_before"], record
        assert record["after"] == record["before"], record
        assert record["after"]["drawn_marker_ids"], record
        assert record["after"]["selected_ids"] == expected_dom, record["after"]
        assert record["after"]["drawn_marker_features"] == record["before"]["drawn_marker_features"], record
        marker = record["after"]["marker"]
        if expected_selected_id is not None:
            assert marker is not None and marker["id"] == expected_selected_id, record["after"]
            assert marker["source_feature"]["plan_id"] == expected_plan, marker
            assert {"stop_id": expected_selected_id, "plan_id": expected_plan} in marker["drawn_features"], marker
            assert marker["id"] in marker["drawn_ids"] and all(p["unoccluded"] for p in marker["probes"]), marker
        else:
            assert marker is None, record["after"]
        record["events"] = page.evaluate("window.__overlayWheelEvents")
        if record["commands"]:
            assert any(event["type"] == "wheel" and event["trusted"] for event in record["events"]), record
        record["classification"] = "all_targets_readable_and_state_restored"
        record["assertions_passed"] = True
    except BaseException as error:
        primary_failure = error
        record["assertions_passed"] = False
        record["failure"] = {
            "type": type(error).__name__,
            "message": str(error),
            "classification": record["classification"],
        }
        if record["classification"] == "pending_native_measurement":
            record["classification"] = "native_assertion_failed"
        if "scroll_before" in record and not record.get("restoration_attempted", False):
            try:
                current = page.evaluate(scroll_state)
                if [o for o in current["owners"] if not o["stage"]] == record["other_owners_before"]:
                    restore_stage()
                else:
                    record["restoration_skipped"] = "guard_mismatch_unsupported_nonstage_owner_drift"
            except BaseException as restoration_error:
                record["restoration_error"] = {
                    "type": type(restoration_error).__name__,
                    "message": str(restoration_error),
                }
        raise
    finally:
        final_observation_error = None
        try:
            record["events"] = page.evaluate("window.__overlayWheelEvents")
            record["scroll_at_exit"] = page.evaluate(scroll_state)
            page.evaluate("""() => {
              for(const type of ['wheel','scroll'])document.removeEventListener(type,window.__overlayWheelListener,true);
            }""")
        except BaseException as error:
            final_observation_error = error
            record["assertions_passed"] = False
            record["final_observation_error"] = {"type": type(error).__name__, "message": str(error)}
            if primary_failure is None:
                record["classification"] = "final_observation_failed"
                raise
        finally:
            try:
                _write_json(root / "reachability.json", record)
            except BaseException as write_error:
                pending_error = primary_failure or final_observation_error
                if pending_error is None:
                    raise
                pending_error.add_note(f"Overlay receipt write failed: {type(write_error).__name__}: {write_error}")


def _independent_geometry_hash(page, geography):
    # Work from the actual response, independently of the renderer's helper.
    return page.evaluate(
        """async geography => {
      const legs = structuredClone(geography.validated_legs);
      for (const feature of legs.features) delete feature.properties.role;
      const encode = value => Array.isArray(value)
        ? '[' + value.map(encode).join(',') + ']'
        : value !== null && typeof value === 'object'
          ? '{' + Object.keys(value).sort().map(key => JSON.stringify(key) + ':' + encode(value[key])).join(',') + '}'
          : JSON.stringify(value);
      const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(encode(legs)));
      return [...new Uint8Array(digest)].map(byte => byte.toString(16).padStart(2, '0')).join('');
    }""",
        geography,
    )


@pytest.mark.skipif(
    not BASE_URL or not EVIDENCE_DIR or not APPROVED_PROMPT,
    reason="Set the live E2E-1 Copilot environment",
)
def test_live_website_copilot_stages_and_renders_exact_evaluated_child() -> None:
    combined = APPROVED_PROMPT == COMBINED_PROMPT
    evidence_dir = Path(EVIDENCE_DIR)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    console_errors: list[str] = []
    request_failures: list[str] = []
    http_errors: list[str] = []
    mutation_ledger: list[dict[str, object]] = []
    mutation_requests = {}

    def observe_mutation(request):
        if request.method not in {"POST", "PUT", "PATCH", "DELETE"} or not request.url.startswith(f"{BASE_URL}/api/"):
            return
        raw = request.post_data or ""
        body, redactions = _credential_safe_body(raw)
        row = {
            "sequence": len(mutation_ledger) + 1,
            "method": request.method,
            "url": request.url,
            "observed_at": datetime.now(UTC).isoformat(),
            "request_body_utf8": body,
            "request_body_sha256": _hash_text(body),
            "request_original_body_sha256": _hash_text(raw),
            "credential_redactions": redactions,
            "response_status_code": None,
            "response_observed_at": None,
        }
        mutation_ledger.append(row)
        mutation_requests[request] = row
        _write_json(evidence_dir / "product_mutation_ledger.json", mutation_ledger)

    def observe_mutation_response(response):
        row = mutation_requests.get(response.request)
        if row is not None:
            row.update(response_status_code=response.status, response_observed_at=datetime.now(UTC).isoformat())
            _write_json(evidence_dir / "product_mutation_ledger.json", mutation_ledger)

    _write_json(evidence_dir / "product_mutation_ledger.json", mutation_ledger)

    with sync_playwright() as runtime:
        launch: dict[str, object] = {
            "headless": os.environ.get("PRODUCT_E2E_HEADED") != "1",
            "slow_mo": int(os.environ.get("PRODUCT_E2E_SLOW_MO_MS", "0")),
        }
        if CHROME.is_file():
            launch["executable_path"] = str(CHROME)
        browser = runtime.chromium.launch(**launch)
        context_options: dict[str, object] = {"viewport": {"width": 1440, "height": 900}}
        if os.environ.get("PRODUCT_E2E_RECORD_VIDEO") == "1":
            context_options.update(
                record_video_dir=str(evidence_dir),
                record_video_size={"width": 1440, "height": 900},
            )
        context = browser.new_context(**context_options)
        # The app stages and previews a chat proposal on its own by default.
        # This evidence records each step as a trusted click with its exact
        # HTTP exchange, so it uses the app's own switch for the manual path.
        context.add_init_script("try { localStorage.setItem('copilot.autoPreview', 'off'); } catch {}")
        page = context.new_page()
        page.on("console", lambda message: console_errors.append(message.text) if message.type == "error" else None)
        page.on("pageerror", lambda error: console_errors.append(str(error)))
        page.on(
            "requestfailed",
            lambda request: request_failures.append(f"{request.method} {request.url}: {request.failure}"),
        )
        page.on(
            "response",
            lambda response: (
                http_errors.append(f"{response.status} {response.url}") if response.status >= 400 else None
            ),
        )
        page.on("dialog", lambda dialog: dialog.accept())
        page.on("request", observe_mutation)
        page.on("response", observe_mutation_response)

        with _preserve_browser_evidence(
            context,
            page,
            evidence_dir,
            {
                "console_errors": console_errors,
                "request_failures": request_failures,
                "http_errors": http_errors,
            },
        ):
            page.goto(f"{BASE_URL}/app/itinerary", wait_until="domcontentloaded")
            expect(page.locator("#app-shell")).to_be_visible(timeout=15_000)
            stage = page.locator(".map-stage")
            expect(stage).to_have_attribute("data-preview-state", "PARENT_RENDERED", timeout=30_000)
            initial = _map_ack(page)
            day_five = page.locator('.day-card[data-day="5"]')
            expect(day_five).to_contain_text("Bixby Creek Bridge")
            with page.expect_response(
                lambda response: response.url.endswith("/selection") and response.request.method == "POST",
                timeout=15_000,
            ) as selection_info:
                day_five.click()
            selection_http = _http_record(selection_info.value)
            _write_json(evidence_dir / "product_initial_selection_http_io.json", selection_http)
            assert selection_info.value.status == 200
            initial_session = json.loads(selection_http["response_body_utf8"])["session"]
            assert initial_session["accepted_plan_id"] == initial["active_plan_id"]
            expect(page.locator("#map-context-title")).to_contain_text("Bixby Creek Bridge", timeout=15_000)
            _capture_ready(page, evidence_dir / "screenshot_before_submission.png")

            page.locator("#open-copilot").click()
            expect(page.locator("#copilot-dock")).to_be_visible()
            context_chips = page.locator("#context-chips").all_text_contents()
            page.evaluate(
                """() => {
                  const originalFetch = window.fetch.bind(window);
                  window.__e2eCopilotStreamRaw = null;
                  window.__e2eCopilotStreamComplete = false;
                  window.fetch = async (input, init = {}) => {
                    const response = await originalFetch(input, init);
                    const url = typeof input === "string" ? input : input.url;
                    if (
                      url.endsWith("/copilot/messages")
                      && init.headers?.Accept === "text/event-stream"
                    ) {
                      const reader = response.clone().body.getReader();
                      const decoder = new TextDecoder();
                      window.__e2eCopilotStreamRaw = '';
                      (async () => {
                        while (true) {
                          const {value, done} = await reader.read();
                          if (done) break;
                          window.__e2eCopilotStreamRaw += decoder.decode(value, {stream:true});
                        }
                        window.__e2eCopilotStreamRaw += decoder.decode();
                        window.__e2eCopilotStreamComplete = true;
                      })().catch(() => {});
                    }
                    return response;
                  };
                }"""
            )
            page.locator("#copilot-input").fill(APPROVED_PROMPT)
            if combined:
                page.evaluate("""() => {
                  window.__e2eCombinedClicks = [];
                  document.addEventListener('click', event => {
                    const button = event.target.closest('button');
                    if (button && ['Add all to draft', 'Preview combined repair'].includes(button.textContent.trim()))
                      window.__e2eCombinedClicks.push({text:button.textContent.trim(), isTrusted:event.isTrusted});
                  });
                }""")
            with page.expect_response(
                lambda response: response.url.endswith("/copilot/messages") and response.request.method == "POST",
                timeout=90_000,
            ) as response_info:
                page.locator("#copilot-form button[type='submit']").click()
            response = response_info.value
            try:
                page.wait_for_function("() => window.__e2eCopilotStreamComplete === true", timeout=90_000)
            finally:
                capture = page.evaluate(
                    "() => ({raw:window.__e2eCopilotStreamRaw, complete:window.__e2eCopilotStreamComplete})"
                )
                copilot_stream_raw = capture["raw"] if isinstance(capture["raw"], str) else ""
                copilot_http = _http_record(response, response_body=copilot_stream_raw)
                if capture["complete"] is not True:
                    copilot_http["body_capture"] = "incomplete_utf8"
                _write_json(evidence_dir / "product_copilot_http_io.json", copilot_http)
            assert response.status == 200, copilot_stream_raw
            copilot_events = _sse_events(copilot_stream_raw)
            _write_json(evidence_dir / "copilot_stream_events.json", copilot_events)
            assert [event["type"] for event in copilot_events] == [
                "message.accepted",
                "assistant.status",
                "turn.completed",
            ]
            assert [event["sequence"] for event in copilot_events] == [1, 2, 3]
            assert len({event["request_id"] for event in copilot_events}) == 1
            copilot_request = json.loads(copilot_http["request_body_utf8"])
            copilot_payload = copilot_events[-1]["payload"]
            session_id = copilot_payload["session"]["session_id"]
            assert response.url.endswith(f"/api/sessions/{session_id}/copilot/messages")
            turn = copilot_payload["turn"]
            interpretation = turn["interpretation"]
            _write_json(evidence_dir / "copilot_turn.json", turn)
            _write_json(evidence_dir / "typed_interpretation.json", interpretation)
            assert copilot_request["message"] == turn["user_message"] == APPROVED_PROMPT
            assert interpretation["state"] == "proposal_ready"
            assert len(interpretation["intents"]) == (2 if combined else 1)
            intent = interpretation["intents"][0]
            assert interpretation["schema_version"] in {"copilot-interpretation-v1", "copilot-interpretation-v2"}
            expected_intent = {
                "type": "replace_nearby",
                "target_stop_id": TARGET_STOP_ID,
                "destination_day": None,
                "candidate_id": CANDIDATE_ID,
                "preference": None,
                "clarification_question": None,
            }
            if interpretation["schema_version"] == "copilot-interpretation-v2":
                expected_intent["parameters"] = None
            assert intent == expected_intent
            if combined:
                assert interpretation["intents"][1] == {
                    "type": "set_stop_duration",
                    "target_stop_id": "griffith_observatory",
                    "destination_day": None,
                    "candidate_id": None,
                    "preference": None,
                    "clarification_question": None,
                    "parameters": {
                        "duration": {
                            "mode": "exact",
                            "preferred_minutes": 90,
                            "minimum_minutes": 90,
                            "maximum_minutes": 90,
                        }
                    },
                }
            expect(page.locator("#copilot-lifecycle")).to_have_attribute("data-state", "proposal_ready")
            actions = page.locator(".copilot-proposal-actions").last
            add_label = "Add all to draft" if combined else "Add to draft"
            expect(actions.get_by_role("button", name=_action_name(add_label))).to_be_enabled()
            _write_json(
                evidence_dir / "browser_context.json",
                {
                    "approved_prompt": APPROVED_PROMPT,
                    "session_id": session_id,
                    "context_chips": context_chips,
                    "selected_day": 5,
                    "selected_stop_id": TARGET_STOP_ID,
                },
            )
            _write_json(evidence_dir / "product_copilot_http_io.json", copilot_http)
            _write_json(evidence_dir / "copilot_stream_events.json", copilot_events)
            _write_json(evidence_dir / "copilot_turn.json", turn)
            _write_json(evidence_dir / "typed_interpretation.json", interpretation)
            _capture_ready(page, evidence_dir / "screenshot_proposal_ready.png")

            with page.expect_response(
                lambda item: item.url.endswith("/draft/operations") and item.request.method == "POST"
            ) as draft_info:
                actions.get_by_role("button", name=_action_name(add_label)).click()
            draft_response = draft_info.value
            draft_http = _http_record(draft_response)
            _write_json(evidence_dir / "product_draft_http_io.json", draft_http)
            assert draft_response.status == 200, draft_http["response_body_utf8"]
            draft_request = json.loads(draft_http["request_body_utf8"])
            draft_payload = json.loads(draft_http["response_body_utf8"])
            assert draft_response.url.endswith(f"/api/sessions/{session_id}/draft/operations")
            assert draft_payload["session"]["session_id"] == session_id
            operations = draft_payload["operations"] if combined else [draft_payload["operation"]]
            operation = operations[0]
            requested_operations = draft_request["operations"] if combined else [draft_request]
            requested = requested_operations[0]
            assert requested["type"] == operation["type"] == "replace_nearby"
            assert requested["target"] == operation["target"] == TARGET_STOP_ID
            assert requested["parameters"] == operation["parameters"] == {"candidate_id": CANDIDATE_ID}
            assert requested["source"] == operation["source"] == "copilot"
            assert len(draft_payload["session"]["draft"]) == (2 if combined else 1)
            if combined:
                assert draft_payload["session"]["revision"] == draft_request["expected_revision"] + 1
                assert operations[1]["type"] == "set_stop_duration"
                assert operations[1]["target"] == "griffith_observatory"
                assert operations[1]["parameters"] == interpretation["intents"][1]["parameters"]
            expect(page.locator("#toast-region")).to_contain_text("Copilot suggestion staged", timeout=15_000)
            expect(page.locator("#copilot-lifecycle")).to_contain_text("Draft staged", timeout=15_000)
            staged = _map_ack(page)
            assert staged == initial
            _write_json(evidence_dir / "product_draft_http_io.json", draft_http)
            _write_json(evidence_dir / "draft_operation.json", operation)
            _capture_ready(page, evidence_dir / "screenshot_draft_staged.png")

            actions = page.locator(".copilot-proposal-actions").last
            preview_button = actions.get_by_role(
                "button", name=_action_name("Preview combined repair" if combined else "Preview this repair")
            )
            expect(preview_button).to_be_enabled(timeout=15_000)
            preview_started_at = datetime.now(UTC).isoformat()
            with page.expect_response(
                lambda item: item.url.endswith("/preview") and item.request.method == "POST",
                timeout=90_000,
            ) as preview_info:
                preview_button.click()
            preview_response = preview_info.value
            preview_received_at = datetime.now(UTC).isoformat()
            preview_http = _http_record(preview_response)
            _write_json(evidence_dir / "product_preview_http_io.json", preview_http)
            assert preview_response.status == 200, preview_http["response_body_utf8"]
            preview_payload = json.loads(preview_http["response_body_utf8"])
            _write_json(evidence_dir / "product_preview_http_io.json", preview_http)
            _write_json(evidence_dir / "preview_response.json", preview_payload)
            assert preview_response.url.endswith(f"/api/sessions/{session_id}/preview")
            assert preview_payload["session"]["session_id"] == session_id
            proposal = preview_payload["session"]["proposal"]
            runtime_execution = proposal.get("runtime_execution")
            _write_json(evidence_dir / "runtime_execution.json", runtime_execution)
            assert proposal["execution_mode"] == (
                "atomic_combined_independent_evaluation" if combined else "deterministic_repair_pipeline"
            )
            assert runtime_execution["schema_version"] == (
                "atomic-combined-repair-execution-v1" if combined else "runtime-repair-execution-v1"
            )
            assert runtime_execution["evaluation_executed"] is True
            assert runtime_execution["evaluator"] == "PlanEvaluator.evaluate_final_plan"
            assert (
                preview_started_at
                <= runtime_execution["started_at"]
                <= runtime_execution["completed_at"]
                <= preview_received_at
            )
            assert runtime_execution["request_id"] == proposal["compiled_request"]["source_request_id"]
            assert runtime_execution["child_plan_id"] == proposal["child_plan_id"]
            assert runtime_execution["evaluation_id"] == proposal["certificate_id"]
            optimizer_execution = runtime_execution["optimizer_execution"] if combined else runtime_execution
            constraints = optimizer_execution["repair_request"]["confirmed_constraints"]
            assert TARGET_STOP_ID in constraints["must_delete"]
            assert CANDIDATE_ID in constraints["must_include"]
            assert proposal["state"] == "eligible"
            canonical_operations = [
                {key: value for key, value in row.items() if key != "created_at"} for row in operations
            ]
            assert proposal["compiled_request"]["operations"] == canonical_operations
            if combined:
                griffith = next(
                    stop
                    for stop in runtime_execution["child_plan"]["selected_stops"]
                    if stop["stop_id"] == "griffith_observatory"
                )
                assert griffith["visit_duration_minutes"] == 90
                assert griffith["duration_constraint"] == operations[1]["parameters"]["duration"]
                controls = page.evaluate("window.__e2eCombinedClicks")
                assert controls == [
                    {"text": "Add all to draft", "isTrusted": True},
                    {"text": "Preview combined repair", "isTrusted": True},
                ]
                _write_json(
                    evidence_dir / "combined_staging_observation.json",
                    {
                        "initial_map": initial,
                        "staged_map": staged,
                        "control_clicks": controls,
                    },
                )
            expect(stage).to_have_attribute("data-preview-state", "PREVIEW_RENDERED", timeout=30_000)
            rendered = _map_ack(page)
            assert rendered["rendered_map_plan_id"] == rendered["active_plan_id"] == proposal["child_plan_id"]
            assert rendered["active_plan_content_hash"] == proposal["child_plan_content_hash"]
            assert CANDIDATE_ID in rendered["rendered_marker_ids"]
            assert TARGET_STOP_ID not in rendered["rendered_marker_ids"]
            assert rendered["rendered_geometry_hash"] != initial["rendered_geometry_hash"]
            expected_geometry_hash = _independent_geometry_hash(page, proposal["geography_plan"])
            assert rendered["rendered_geometry_hash"] == expected_geometry_hash
            assert proposal["geography_plan"]["plan_id"] == proposal["child_plan_id"]
            assert preview_payload["session"]["selected_stop_id"] == CANDIDATE_ID
            expect(day_five).to_contain_text("Pfeiffer Big Sur State Park")
            assert "Bixby Creek Bridge" not in day_five.inner_text()
            metric_strip = page.locator("#metric-strip")
            expect(metric_strip).to_have_attribute("data-plan-id", proposal["child_plan_id"])
            expect(metric_strip).to_have_attribute("data-plan-content-hash", proposal["child_plan_content_hash"])
            expect(metric_strip).to_have_attribute("data-evaluation-id", proposal["certificate_id"])
            visible_metrics = metric_strip.evaluate("""element => ({
              scope: {...element.dataset},
              metrics: [...element.querySelectorAll('.metric')].map(item => ({
                scope: {...item.dataset}, label: item.querySelector('span').textContent,
                value: item.querySelector('strong').textContent,
              })),
            })""")
            _write_json(evidence_dir / "visible_metrics.json", visible_metrics)
            from verify_e2e1_live_copilot_chat import _verify_visible_metrics

            _verify_visible_metrics(visible_metrics, proposal)
            _write_json(evidence_dir / "product_preview_http_io.json", preview_http)
            _write_json(evidence_dir / "preview_response.json", preview_payload)
            plan_diff = runtime_execution["plan_diff"]
            _write_json(evidence_dir / "plan_diff.json", plan_diff)
            _write_json(
                evidence_dir / "evaluation_summary.json",
                {
                    "plan_id": proposal["child_plan_id"],
                    "plan_content_hash": proposal["child_plan_content_hash"],
                    "diff_id": proposal["diff_id"],
                    "certificate_id": proposal["certificate_id"],
                    "evaluation_status": proposal["evaluation_status"],
                    "state": proposal["state"],
                    "route_validation": proposal["route_validation"],
                },
            )
            _write_json(evidence_dir / "map_render_ack.json", rendered)
            _write_json(
                evidence_dir / "runtime_browser_binding.json",
                {
                    "preview_started_at": preview_started_at,
                    "preview_received_at": preview_received_at,
                    "independent_geometry_hash": expected_geometry_hash,
                },
            )

            page.locator("#close-copilot").click()
            expect(page.locator("#map-context-title")).to_contain_text("Pfeiffer Big Sur State Park")
            page.locator("#open-copilot").click()
            expect(page.locator("#copilot-dock")).to_be_visible()
            checkpoints = {"after_copilot_restore": _map_ack(page)}
            page.locator("#close-copilot").click()

            page.locator('.nav-item[data-route="/app/compare"]').click()
            compare_card = page.locator(f'[data-option-card="{proposal["child_plan_id"]}"]')
            expect(compare_card).to_be_visible(timeout=30_000)
            expect(compare_card).to_contain_text("Evaluated draft repair")
            option_canvas = page.locator('[data-compare-map-pane="option"] [data-compare-map-canvas]')
            expect(option_canvas).to_have_attribute("data-map-ready", "true", timeout=30_000)
            expect(option_canvas).to_have_attribute("data-rendered-map-plan-id", proposal["child_plan_id"])
            expect(option_canvas).to_have_attribute(
                "data-rendered-plan-content-hash", proposal["child_plan_content_hash"]
            )
            expect(option_canvas).to_have_attribute("data-rendered-geometry-hash", expected_geometry_hash)
            compare_ack = option_canvas.evaluate("""element => ({
              rendered_map_plan_id: element.dataset.renderedMapPlanId,
              rendered_plan_content_hash: element.dataset.renderedPlanContentHash,
              rendered_geometry_hash: element.dataset.renderedGeometryHash,
              rendered_marker_ids: JSON.parse(element.dataset.renderedMarkerIds),
              map_ready_at: element.dataset.mapReadyAt,
            })""")
            assert sorted(compare_ack["rendered_marker_ids"]) == sorted(rendered["rendered_marker_ids"])
            _write_json(evidence_dir / "compare_map_render_ack.json", compare_ack)
            expect(page.locator('[data-compare-map-pane="option"] [data-compare-map-status]')).to_contain_text(
                "Map ready with road-validated route evidence."
            )
            page.locator('.nav-item[data-route="/app/evidence"]').click()
            expect(page.locator("#workspace-content")).to_contain_text("Evaluated draft repair", timeout=15_000)
            expect(page.locator("#workspace-content")).to_contain_text(proposal["child_plan_id"])
            expect(page.locator("#workspace-content")).to_contain_text(proposal["certificate_id"])
            page.locator('.nav-item[data-route="/app/itinerary"]').click()
            expect(stage).to_have_attribute("data-rendered-map-plan-id", proposal["child_plan_id"], timeout=30_000)
            _capture_ready(page, evidence_dir / "screenshot_preview_rendered.png")

            checkpoints["after_module_switching"] = _map_ack(page)
            expect(page.locator("#map-context-title")).to_contain_text("Pfeiffer Big Sur State Park")
            with page.expect_response(
                lambda response: (
                    response.url == f"{BASE_URL}/api/sessions/{session_id}" and response.request.method == "GET"
                ),
                timeout=30_000,
            ) as reload_info:
                page.reload(wait_until="domcontentloaded")
            restored_http = _http_record(reload_info.value)
            _write_json(evidence_dir / "product_reload_http_io.json", restored_http)
            restored_payload = json.loads(restored_http["response_body_utf8"])
            assert restored_payload["session"]["selected_stop_id"] == CANDIDATE_ID
            assert restored_payload["session"]["proposal"]["runtime_execution"] == runtime_execution
            expect(stage).to_have_attribute("data-preview-state", "PREVIEW_RENDERED", timeout=30_000)
            expect(page.locator("#map-context-title")).to_contain_text("Pfeiffer Big Sur State Park")
            checkpoints["after_reload"] = _map_ack(page)
            assert (
                _independent_geometry_hash(page, restored_payload["session"]["proposal"]["geography_plan"])
                == expected_geometry_hash
            )
            _capture_ready(page, evidence_dir / "screenshot_after_reload.png")
            if os.environ.get("PRODUCT_E2E_VIEWPORT_CHECKS") == "1":
                for width, height in ((1280, 800), (1024, 768), (390, 844), (1440, 900)):
                    page.set_viewport_size({"width": width, "height": height})
                    expect(stage).to_have_attribute(
                        "data-rendered-map-plan-id", proposal["child_plan_id"], timeout=30_000
                    )
                    _capture_ready(page, evidence_dir / f"screenshot_preview_{width}x{height}.png")
                    checkpoints[f"{width}x{height}"] = _map_ack(page)
            consistency_failures = {
                name: acknowledgement for name, acknowledgement in checkpoints.items() if acknowledgement != rendered
            }
            _write_json(
                evidence_dir / "navigation_and_viewport_assertions.json",
                {
                    "expected": rendered,
                    "independent_geometry_hash": expected_geometry_hash,
                    "checkpoints": checkpoints,
                    "failures": consistency_failures,
                    "assertions_passed": not consistency_failures,
                },
            )
            accepted_checkpoints = {
                "before_chat": initial_session["accepted_plan_id"],
                "after_chat": copilot_payload["session"]["accepted_plan_id"],
                "after_stage": draft_payload["session"]["accepted_plan_id"],
                "after_preview": preview_payload["session"]["accepted_plan_id"],
                "after_reload": restored_payload["session"]["accepted_plan_id"],
            }
            acceptance_mutations = [
                row
                for row in mutation_ledger
                if re.fullmatch(
                    r"/api/sessions/[^/]+/(accept|keep-original|acceptance-decisions/[^/]+/rollback)",
                    urlsplit(row["url"]).path,
                )
            ]
            acceptance = {
                "schema_version": "e2e1-live-acceptance-observation-v1",
                "session_id": session_id,
                "initial_plan_id": initial["active_plan_id"],
                "initial_content_hash": initial["active_plan_content_hash"],
                "preview_parent_id": proposal["parent_plan_id"],
                "preview_parent_content_hash": proposal["parent_plan_content_hash"],
                "accepted_plan_checkpoints": accepted_checkpoints,
                "acceptance_mutations": acceptance_mutations,
                "accept_or_keep_invoked": bool(acceptance_mutations),
            }
            _write_json(evidence_dir / "acceptance_observation.json", acceptance)
            assert not acceptance_mutations
            assert set(accepted_checkpoints.values()) == {initial["active_plan_id"]} == {proposal["parent_plan_id"]}
            assert proposal["parent_plan_content_hash"] == initial["active_plan_content_hash"]

            assertions = {
                "schema_version": "e2e1-live-copilot-browser-assertions-v1",
                "session_id": session_id,
                "client_message_id": copilot_request["client_message_id"],
                "copilot_stream_request_id": copilot_events[-1]["request_id"],
                "context_revision": turn["context_revision"],
                "conversation_turn_id": turn["turn_id"],
                "provider": turn["provider"],
                "model": turn["model"],
                "intent": intent,
                "draft_operation": operation,
                **({"intents": interpretation["intents"], "draft_operations": operations} if combined else {}),
                "parent_plan_id": proposal["parent_plan_id"],
                "child_plan_id": proposal["child_plan_id"],
                "child_plan_content_hash": proposal["child_plan_content_hash"],
                "diff_id": proposal["diff_id"],
                "certificate_id": proposal["certificate_id"],
                "rendered_map_plan_id": rendered["rendered_map_plan_id"],
                "rendered_geometry_hash": rendered["rendered_geometry_hash"],
                "rendered_marker_ids": rendered["rendered_marker_ids"],
                "console_errors": console_errors,
                "request_failures": request_failures,
                "http_errors": http_errors,
                "accept_or_keep_invoked": acceptance["accept_or_keep_invoked"],
                "assertions_passed": not consistency_failures,
            }
            assert console_errors == []
            assert request_failures == []
            assert http_errors == []
            _write_json(evidence_dir / "browser_assertions.json", assertions)
            assert not consistency_failures, consistency_failures
        browser.close()
