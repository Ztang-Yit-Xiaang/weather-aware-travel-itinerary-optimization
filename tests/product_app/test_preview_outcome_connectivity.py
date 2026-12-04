"""Real API -> compiler -> evaluator -> production JS outcome contracts."""

import json
import subprocess
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from itinerary_system.product_app.api import create_product_app
from itinerary_system.product_app.copilot import DeterministicCopilotAdapter
from itinerary_system.product_app.draft_compiler import FrozenDraftCompiler
from itinerary_system.product_app.openai_copilot import OpenAICopilotAdapter

ROOT = Path(__file__).resolve().parents[2]
RUN = "california_coast_coherent_demo_v1"
TARGET = "bixby_creek_bridge_viewpoint"
CANDIDATE = "pfeiffer_big_sur_state_park"
KINGS_CANYON = "kings_canyon_national_park"

NODE = r"""
const fs = require('node:fs'); const assert = require('node:assert/strict');
const row = JSON.parse(fs.readFileSync(process.argv[1], 'utf8'));
const source = fs.readFileSync('src/itinerary_system/product_app/static/js/app.js', 'utf8');
const part = source.slice(source.indexOf('const TYPED_EDIT_OPERATIONS'), source.indexOf('function safeExternalLink'));
const section = (start, end) => source.slice(source.indexOf(start), source.indexOf(end, source.indexOf(start)));
const bind = workspace => new Function('state', part + '\nreturn normalizeEvaluatedPreviewResponse;')({session:row.before,workspace});
const normalize = bind(row.workspace);
const expected = {...row.before, parent_plan_content_hash:row.response.proposal.parent_plan_content_hash};

function repeatPreview(payload = row.replay, changeWhileWaiting = () => {}) {
  const state = {
    session: structuredClone(row.response.session), workspace: row.workspace,
    typedImpact: {response: {parent_plan_content_hash: expected.parent_plan_content_hash}},
    previewRuntime: {epoch: 1, status: 'PREVIEW_RENDERED'},
    acknowledgedPreviewPlanId: row.response.proposal.child_plan_id, mapInteraction: {},
  };
  const calls = [];
  const api = async (path, {onResponse, ...options}) => {
    assert.equal(typeof onResponse, 'function');
    onResponse({headers: new Headers({'X-Preview-Id': 'a'.repeat(32), 'X-Preview-Stage': 'publish'})});
    calls.push({path, ...options});
    changeWhileWaiting(state);
    return structuredClone(payload);
  };
  const build = new Function('state', 'api', 'assert', `
    const pendingSelection = null;
    const toast = () => {}, renderAll = () => {}, resetInterestRegions = () => {};
    const copilot = {previewStateChanged() {}}, $ = () => ({close() {}});
    const hasRouteCheckedOnlyDraft = () => false, canRunEvaluatedPreview = () => true;
    const apiErrorMessage = code => code;
    const API_ERROR_COPY = {invalid_evaluated_preview: apiErrorMessage('invalid_evaluated_preview')};
    const loadDraftImpactPreview = () => assert.fail('same revision keeps the current draft impact');
    ${part}
    ${section('function previewExpectedContext(', 'async function submitDraftMutation(')}
    ${section('async function previewDraft(', 'function setupDockResize(')}
    ${section('function previewCanBeAccepted(', 'function updateAcceptanceControl(')}
    return {previewDraft, previewCanBeAccepted};
  `);
  return {state, calls, ...build(state, api, assert)};
}

async function checkReplay() {
  const replay = repeatPreview();
  assert.equal(await replay.previewDraft(), true, 'exact saved reply must complete Preview');
  assert.deepEqual(replay.calls, [{path: `/api/sessions/${row.before.session_id}/preview`,
    method: 'POST', body: {expected_revision: row.replay.session.revision}}]);
  assert.deepEqual(replay.state.session, row.response.session);
  assert.equal(replay.state.previewRuntime.requestId, row.response.proposal.compiled_request.source_request_id);
  assert.equal(replay.state.previewRuntime.status,
    row.expected_state === 'eligible' ? 'PREVIEW_DATA_READY' : 'PREVIEW_INELIGIBLE');
  assert.equal(replay.state.acknowledgedPreviewPlanId, null, 'map must acknowledge the preview again');
  assert.equal(replay.previewCanBeAccepted(), false);

  assert.equal(await normalize(row.replay, {...expected, revision: row.replay.session.revision}), null,
    'reconciliation without a captured proposal still requires a new revision');
  for (const [label, change] of [
    ['stale revision', body => { body.session.revision -= 1; }],
    ['different session', body => { body.session.session_id = 'session_foreign'; }],
    ['different selection', body => { body.session.selected_day += 1; }],
    ['different draft', body => { body.session.draft[0].operation_id += '_changed'; }],
    ['different geometry', body => { body.proposal.geography_plan.stops.features[0].geometry.coordinates[0] += 0.001; }],
    ['different certificate', body => { body.proposal.certificate_content_hash = '0123456789abcdef'; }],
    ['different acceptance flag', body => { body.proposal.acceptance_eligible = !body.proposal.acceptance_eligible; }],
  ]) {
    const forged = structuredClone(row.replay);
    change(forged);
    forged.session.proposal = structuredClone(forged.proposal);
    const trial = repeatPreview(forged);
    assert.equal(await trial.previewDraft(), false, label);
    assert.deepEqual(trial.state.session, row.response.session, label);
    assert.deepEqual(trial.state.previewRuntime.diagnostic,
      {code: 'invalid_evaluated_preview', id: 'a'.repeat(32), stage: 'browser_response'}, label);
  }
  for (const [label, change] of [
    ['superseded request', state => { state.previewRuntime.epoch += 1; }],
    ['draft changed in flight', state => { state.session.draft = []; }],
    ['proposal changed in flight', state => { state.session.proposal = null; }],
  ]) {
    const trial = repeatPreview(row.replay, change);
    assert.equal(await trial.previewDraft(), false, label);
    assert.equal(trial.state.acknowledgedPreviewPlanId, null, label);
  }
}

(async () => {
  const result = await normalize(structuredClone(row.response), expected);
  assert.ok(result, 'actual API response must pass production frontend contract');
  assert.equal(result.proposal.state, row.expected_state);
  if (row.expected_state !== 'blocked') {
    assert.equal(await bind({timeline:[]})(structuredClone(row.response), expected), null,
      'missing accepted-plan workspace must remain blocked, not bypass production provenance checks');
    await checkReplay();
  }
  if (row.expected_state === 'blocked') {
    const forged = structuredClone(row.response);
    forged.proposal.state = 'ineligible'; forged.proposal.eligibility = 'ineligible';
    forged.session.proposal = structuredClone(forged.proposal);
    assert.equal(await normalize(forged, expected), null, 'no evaluator means no evaluated-ineligible claim');
  }
  console.log(JSON.stringify({state:result.proposal.state,request_id:result.proposal.runtime_execution.request_id,
    child_plan_id:result.proposal.child_plan_id,production_normalizer_passed:true}));
})().catch(error => {console.error(error);process.exitCode=1;});
"""


@pytest.mark.parametrize(
    "case,expected_state",
    [
        ("missing_route", "blocked"),
        ("keep_only", "ineligible"),
        ("keep_replace", "eligible"),
        ("skip_kings_canyon", "ineligible"),
        ("skip_kings_after_repair", "eligible"),
    ],
)
def test_actual_api_outcome_passes_strict_website_contract(tmp_path, monkeypatch, case, expected_state):
    removal = case.startswith("skip_kings")
    app = create_product_app(
        repository_root=ROOT,
        registry_path=ROOT / "configs/product_app_registry.json",
        state_root=tmp_path / "state",
        additional_allowed_authorities=("testserver",),
        copilot=OpenAICopilotAdapter(model="test", api_key="", client=object())
        if removal
        else DeterministicCopilotAdapter(),
    )
    with TestClient(app) as client:
        created = client.post("/api/sessions", json={"run_id": RUN})
        assert created.status_code == 200, created.text
        data = created.json()
        session = data["session"]
        headers = {"X-Session-Token": data["mutation_token"]}
        url = f"/api/sessions/{session['session_id']}"
        if case == "skip_kings_after_repair":
            staged = client.post(
                f"{url}/draft/operations",
                headers=headers,
                json={
                    "expected_revision": session["revision"],
                    "type": "replace_nearby",
                    "target": TARGET,
                    "source": "map",
                    "parameters": {"candidate_id": CANDIDATE},
                },
            )
            assert staged.status_code == 200, staged.text
            proposed = client.post(
                f"{url}/preview",
                headers=headers,
                json={"expected_revision": staged.json()["session"]["revision"]},
            )
            assert proposed.status_code == 200 and proposed.json()["proposal"]["state"] == "eligible", proposed.text
            accepted = client.post(
                f"{url}/accept",
                headers=headers,
                json={
                    "expected_revision": proposed.json()["session"]["revision"],
                    "confirmation": "accept_evaluated_repair",
                    "idempotency_key": "test-before-kings-skip-0001",
                },
            )
            assert accepted.status_code == 200, accepted.text
            restored = client.get(url, headers=headers)
            assert restored.status_code == 200, restored.text
            data = restored.json()
            session = data["session"]
        parent = app.state.product_service._current_baseline(RUN)[1]
        if case == "missing_route":
            service = app.state.product_service
            compiler = service._draft_compilers[RUN]
            bundles = {}
            for key, bundle in service._evidence_bundles[RUN].items():
                matrix = deepcopy(bundle.route_matrix)
                matrix["cells"] = [cell for cell in matrix["cells"] if cell["destination_id"] != CANDIDATE]
                bundles[key] = replace(bundle, route_matrix=matrix)
            service._draft_compilers[RUN] = FrozenDraftCompiler(compiler.parent_plan, bundles, repository_root=ROOT)
        operations = []
        if removal:
            # A conditional skip is never staged as an unconditional removal. (A skip combined with
            # another edit is one evaluated draft in the merged product, so it is not guarded here.)
            for message in ("Skip Kings Canyon if the roads are closed",):
                guarded = client.post(
                    f"{url}/copilot/messages",
                    headers=headers,
                    json={
                        "expected_revision": session["revision"],
                        "client_message_id": f"client_message_{uuid4().hex}",
                        "message": message,
                    },
                )
                assert guarded.status_code == 200, guarded.text
                assert guarded.json()["turn"]["interpretation"]["state"] != "proposal_ready"
            chat = client.post(
                f"{url}/copilot/messages",
                headers=headers,
                json={
                    "expected_revision": session["revision"],
                    "client_message_id": f"client_message_{uuid4().hex}",
                    "message": "I do not want to go to king canyons"
                    if case == "skip_kings_canyon"
                    else "請跳過國王峽谷",
                },
            )
            assert chat.status_code == 200, chat.text
            assert chat.json()["turn"]["interpretation"]["state"] == "proposal_ready", chat.text
            (intent,) = chat.json()["turn"]["interpretation"]["intents"]
            assert (intent["type"], intent["target_stop_id"]) == ("remove_stop", KINGS_CANYON)
            assert chat.json()["session"]["revision"] == session["revision"]
            operations.append({"type": intent["type"], "target": intent["target_stop_id"], "parameters": {}})
        elif case != "missing_route":
            operations.append({"type": "keep_stop", "target": "golden_gate_bridge", "parameters": {}})
        if case != "keep_only" and not removal:
            operations.append({"type": "replace_nearby", "target": TARGET, "parameters": {"candidate_id": CANDIDATE}})
        exact_requests = []
        for operation in operations:
            source = "copilot" if removal else "map"
            request = {"expected_revision": session["revision"], **operation, "source": source}
            staged = client.post(f"{url}/draft/operations", headers=headers, json=request)
            assert staged.status_code == 200, staged.text
            exact_requests.append({"request": request, "response": staged.json()})
            session = staged.json()["session"]
        request = {"expected_revision": session["revision"]}
        preview = client.post(f"{url}/preview", headers=headers, json=request)
        assert preview.status_code == 200, preview.text
        response = preview.json()
        replay = None
        if expected_state != "blocked":

            def unexpected_compile(*args, **kwargs):
                pytest.fail("A cached Preview must not invoke the compiler again")

            with monkeypatch.context() as patch:
                patch.setattr(FrozenDraftCompiler, "compile", unexpected_compile)
                repeat_request = {"expected_revision": response["session"]["revision"]}
                denied = client.post(f"{url}/preview", headers={"X-Session-Token": "invalid"}, json=repeat_request)
                assert denied.status_code == 403, denied.text
                repeated = client.post(f"{url}/preview", headers=headers, json=repeat_request)
                assert repeated.status_code == 200, repeated.text
                replay = repeated.json()
                assert replay == response
        row = {
            "before": session,
            "workspace": data["workspace"],
            "draft_io": exact_requests,
            "preview_request": request,
            "response": response,
            "replay": replay,
            "expected_state": expected_state,
        }
        path = tmp_path / "exact_api_io.json"
        path.write_text(json.dumps(row, indent=2), encoding="utf-8")
        assert response["proposal"]["state"] == expected_state
        if removal:
            receipt = response["proposal"]["runtime_execution"]
            assert receipt["child_plan"]["sequence"] == [stop for stop in parent["sequence"] if stop != KINGS_CANYON]
            assert receipt["child_plan"]["lodging_assignments"] == parent["lodging_assignments"]
            assert receipt["child_plan"]["day_assignments"] == {
                stop: day for stop, day in parent["day_assignments"].items() if stop != KINGS_CANYON
            }
            assert receipt["evaluation_certificate"]["route_validation"]["fallback_leg_count"] == 0
            assert response["session"]["accepted_plan_id"] == session["accepted_plan_id"]
            if expected_state == "ineligible":
                assert [
                    (finding["code"], finding["evidence_refs"])
                    for finding in receipt["evaluation_certificate"]["failures"]
                ] == [("weather_infeasible", [TARGET])]
            else:
                accepted = client.post(
                    f"{url}/accept",
                    headers=headers,
                    json={
                        "expected_revision": response["session"]["revision"],
                        "confirmation": "accept_evaluated_repair",
                        "idempotency_key": "test-accept-kings-skip-0001",
                    },
                )
                assert accepted.status_code == 200, accepted.text
                assert accepted.json()["session"]["accepted_plan_id"] == receipt["child_plan_id"]
        if expected_state == "blocked":
            assert response["proposal"]["eligibility"] == "not_evaluated"
            assert response["proposal"]["runtime_execution"]["evaluation_executed"] is False
            assert response["proposal"]["blocking_findings"][0]["code"] == "missing_route_matrix_cell"
            assert response["session"]["accepted_plan_id"] == session["accepted_plan_id"]
        result = subprocess.run(["node", "-e", NODE, str(path)], cwd=ROOT, capture_output=True, text=True, check=False)
        (tmp_path / "frontend_assertions.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
        assert result.returncode == 0, result.stdout + result.stderr
