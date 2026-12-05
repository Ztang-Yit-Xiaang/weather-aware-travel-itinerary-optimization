import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const source = readFileSync(new URL("../../src/itinerary_system/product_app/static/js/app.js", import.meta.url), "utf8");
const functions = [
  "escapeHtml", "unavailable", "exactStringArray", "canonicalJson", "sameJson",
  "draftHashRecords", "proposalCertificate", "acceptedPlan", "stopNameForId",
  "operationDisplayName", "humanLabel", "formatMetric", "timeWindowLabel", "scheduleClockLabel",
  "ineligiblePreviewEvidence", "ineligiblePreviewResultHtml", "evaluatedEditEvidenceHtml",
  "renderEvidence", "renderEvidenceContextPanel",
].map(name => {
  const start = source.indexOf(`function ${name}(`);
  assert.ok(start >= 0, name);
  const end = source.indexOf("\n}", start);
  assert.ok(end > start, name);
  return source.slice(start, end + 2);
}).join("\n");

function setup() {
  const stop = "stearns_wharf";
  const failure = "stop_time_window_latest_departure_exceeded";
  const constraint = { earliest_arrival: null, latest_departure: "00:01" };
  const operation = { operation_id: "deadline", type: "set_stop_time_window",
    target: stop, parameters: constraint, source: "copilot", evidence_refs: [] };
  const child = { plan_id: "child", content_hash: "child-hash", role: "draft_preview" };
  const parent = { plan_id: "parent", content_hash: "parent-hash", stops: {
    features: [{ properties: { stop_id: stop, name: "Stearns Wharf" } }],
  } };
  const proposal = {
    schema_version: "draft-preview-v1", state: "ineligible", reason: "independent_evaluation_failed",
    session_revision: 4, acceptance_eligible: false, evaluation_status: "FAILED",
    draft_operation_ids: ["deadline"], compiled_request: { operations: [structuredClone(operation)] },
    parent_plan_id: parent.plan_id, parent_plan_content_hash: parent.content_hash,
    child_plan_id: child.plan_id, child_plan_content_hash: child.content_hash, geography_plan: child,
    diff_id: "diff", plan_diff: { schema_version: "plan-diff-v3", diff_id: "diff",
      parent_plan_id: parent.plan_id, child_plan_id: child.plan_id,
      time_window_changes: [{ stop_id: stop, from_constraint: null, to_constraint: constraint }] },
    certificate_id: "cert", certificate_content_hash: "cert-hash",
    certificate_schedule_evidence: { certificate_record: { certificate_id: "cert", content_hash: "cert-hash",
      plan_id: child.plan_id, plan_content_hash: child.content_hash, evaluation_status: "FAILED",
      comparison_eligibility: "ineligible",
      failures: [{ code: failure, message: "Departure exceeds the required deadline.", evidence_refs: [stop] }],
    } },
    schedule_impact: { affected_days: [6], configured_day_start_minute: 540, target_stop_ids: [stop], child: {
      plan_id: child.plan_id, plan_content_hash: child.content_hash, status: "failed",
      metrics: {}, missing_opening_window_stop_ids: [stop], stop_traces: [{
        stop_id: stop, time_window_constraint: constraint, failure_codes: [failure],
        incoming_origin_id: "portola_hotel_monterey", incoming_travel_minutes: 291.89,
        incoming_route_query_hash: "query", road_arrival_minute: 831.89, service_start_minute: 831.89,
        visit_minutes: 45, visit_duration_source: "visit_duration_minutes", departure_minute: 876.89,
        latest_departure_status: "violated", latest_departure_overrun_minutes: 875.89,
      }],
    } },
  };
  const state = {
    session: { revision: 4, accepted_plan_id: parent.plan_id, draft: [operation], proposal,
      selected_alternative_id: "unrelated-registered-option" },
    workspace: { geography: { plans: [parent] } },
  };
  const content = { innerHTML: "" }, panel = { innerHTML: "" };
  const navigations = [];
  const back = { addEventListener(_event, callback) { this.click = callback; } };
  const fallback = () => assert.fail("Ineligible Evidence must never resolve a different option");
  const render = new Function("state", "$", "navigate", "activeGeography", "officialVisitScheduleHtml",
    "evidencePresentationContext", "resolveCompareSelection",
    `${functions}\nreturn () => { renderEvidence(); renderEvidenceContextPanel(); };`)(
    state, selector => ({ "#workspace-content": content, "#repair-panel": panel, "#evidence-back": back })[selector],
    route => navigations.push(route), () => state.workspace.geography, () => "", fallback, fallback,
  );
  return { state, proposal, content, panel, render, back, navigations };
}

test("standalone Evidence shows the case 07 deadline and measured result above the technical trace", () => {
  const { state, content, panel, render, back, navigations } = setup();
  const before = structuredClone(state);
  render();
  assert.match(content.innerHTML, /data-evidence-scope="preview" data-evidence-plan-id="child" data-plan-content-hash="child-hash" data-evaluation-id="cert"/);
  assert.match(content.innerHTML, /Ineligible preview evidence/);
  const overview = content.innerHTML.split('<details class="evaluated-edit-evidence">')[0];
  assert.match(overview, /Stearns Wharf misses the requested departure deadline/);
  assert.match(overview, /Required latest departure 00:01\. Modeled road arrival 13:51:53/);
  assert.match(overview, /45-minute visit, modeled departure is 14:36:53, 875\.89 minutes late/);
  assert.match(content.innerHTML, /Required-window schedule trace/);
  assert.match(panel.innerHTML, /status-pill warning">Evaluated ineligible/);
  assert.doesNotMatch(content.innerHTML + panel.innerHTML, /unrelated-registered-option|id="(?:accept-repair|evidence-download|context-choose)"/);
  assert.deepEqual(state, before);
  back.click();
  assert.deepEqual(navigations, ["/app/itinerary"]);
});

test("Evidence opened during Preview shows progress, then the current result or the actual request error", () => {
  const { state, content, panel, render } = setup();
  state.previewRuntime = { status: "PREVIEW_RUNNING" };
  render();
  assert.match(content.innerHTML, /Evaluating your repair/);
  assert.match(panel.innerHTML, /Evaluation pending/);
  assert.doesNotMatch(content.innerHTML, /875\.89|data-evidence-plan-id/);
  state.previewRuntime = {
    status: "PREVIEW_FAILED", message: "Official checks could not finish.",
    diagnostic: { stage: "official_sources", code: "official_source_unavailable", id: "a".repeat(32) },
  };
  render();
  assert.match(content.innerHTML, /Preview could not be completed.*Official checks could not finish/s);
  assert.match(content.innerHTML, /Checking official sources.*official_source_unavailable.*a{32}/s);
  assert.match(panel.innerHTML, /Preview incomplete/);
  assert.doesNotMatch(content.innerHTML, /875\.89|data-evidence-plan-id/);
  state.previewRuntime = { status: "PREVIEW_INELIGIBLE" };
  render();
  assert.match(content.innerHTML, /875\.89 minutes late/);
  assert.match(content.innerHTML, /stop_time_window_latest_departure_exceeded/);
  assert.doesNotMatch(content.innerHTML, /Preview reference/);
});

test("Evidence links the Railway reference to the exact ineligible result", () => {
  const { state, proposal, content, render } = setup();
  state.previewRuntime = {
    status: "PREVIEW_INELIGIBLE",
    diagnostic: { stage: "evaluation", code: "independent_evaluation_failed", id: "b".repeat(32),
      certificateId: proposal.certificate_id, revision: state.session.revision },
  };
  render();
  assert.match(content.innerHTML, /Preview reference.*b{32}/s);
  assert.match(content.innerHTML, /stop_time_window_latest_departure_exceeded/);
  state.previewRuntime.diagnostic.certificateId = "foreign";
  render();
  assert.doesNotMatch(content.innerHTML, /Preview reference/);
  state.previewRuntime.diagnostic.certificateId = proposal.certificate_id;
  state.previewRuntime.diagnostic.revision -= 1;
  render();
  assert.doesNotMatch(content.innerHTML, /Preview reference/);
});

for (const [reason, change] of Object.entries({
  "workspace sync pending": ({ state }) => { state.workspaceSyncPending = true; },
  "workspace conflict": ({ state }) => { state.workspaceConflict = true; },
  "stale revision": ({ state }) => { state.session.revision += 1; },
  "different draft": ({ state }) => { state.session.draft[0].parameters.latest_departure = "00:02"; },
  "different parent": ({ state }) => { state.workspace.geography.plans[0].content_hash = "foreign"; },
  "different child": ({ proposal }) => { proposal.geography_plan.content_hash = "foreign"; },
  "different certificate": ({ proposal }) => { proposal.certificate_content_hash = "foreign"; },
  "different diff": ({ proposal }) => { proposal.plan_diff.child_plan_id = "foreign"; },
  "different schedule": ({ proposal }) => { proposal.schedule_impact.child.plan_content_hash = "foreign"; },
})) {
  test(`ineligible Evidence with ${reason} withholds the result and avoids fallback`, () => {
    const harness = setup();
    change(harness);
    harness.render();
    const html = harness.content.innerHTML + harness.panel.innerHTML;
    assert.match(html, /Evidence unavailable/);
    assert.doesNotMatch(html, /data-evidence-plan-id|Stearns Wharf|00:01|875\.89|unrelated-registered-option/);
  });
}
