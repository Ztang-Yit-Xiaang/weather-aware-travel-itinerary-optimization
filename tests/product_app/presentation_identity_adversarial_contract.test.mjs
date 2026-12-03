// Independent R09/R10 counterexamples. Captured artifacts are real; deliberately
// changed hashes, missing legs, and crossed certificates are labeled mutations.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { createHmac } from "node:crypto";
import { recordedJson } from "./recorded-runtime-fixture.mjs";

const read = (path) => readFileSync(new URL(`../../${path}`, import.meta.url), "utf8");
const appSource = read("src/itinerary_system/product_app/static/js/app.js");
const compareSource = read("src/itinerary_system/product_app/static/js/compare.js");
const evidenceRoot = "results/e2e/r01_provider_isolation_20260907_v2/accepted_reload";
const captured = recordedJson(`${evidenceRoot}/reload_response.json`);
const preview = recordedJson(`${evidenceRoot}/preview_response.json`).session.proposal;
const original = captured.workspace.geography.plans.find((plan) => plan.role === "original");
const accepted = captured.workspace.geography.plans.find((plan) => plan.plan_id === captured.session.accepted_plan_id);
const registered = captured.workspace.geography.plans.find((plan) => plan.role === "registered_repair");
assert.ok(original && accepted && registered);

function section(source, from, to) {
  const start = source.indexOf(from);
  const end = source.indexOf(to, start + from.length);
  assert.ok(start >= 0 && end > start);
  return source.slice(start, end);
}

function appHarness(workspace = structuredClone(captured.workspace), session = structuredClone(captured.session)) {
  const state = { workspace, session };
  const source = section(appSource, "function routeSummaryForPlan(", "function activeDisplayedPlan(");
  const functions = new Function("state", "formatMetric", "escapeHtml", "routeNamePair", `${source}
    return {planPresentationEvidence, boundPlanAssessment, textRoutePanelHtml, planRouteMinutes, textualRouteEvidence, routeSummaryForPlan};`)(
    state, String, String, (leg) => ({ origin: leg.origin_id, destination: leg.destination_id }),
  );
  return { ...functions, state };
}

const compare = new Function(`${section(compareSource, "function escapeHtml(", "function diffSummary(")
  .replaceAll("export function", "function")}
  return {exactBaseline, selectedMetricsTable, resolveCompareSelection};`)();

function tableRow(html, label) {
  const row = html.match(new RegExp(`<th scope="row">${label}<\\/th>([\\s\\S]*?)<\\/tr>`));
  assert.ok(row, `metric ${label} is present`);
  return [...row[1].matchAll(/<td[^>]*>([\s\S]*?)<\/td>/g)].map((match) => match[1]);
}

test("actual accepted reload uses the persisted child as Compare baseline", () => {
  const baseline = compare.exactBaseline(captured.workspace, captured.session);
  assert.equal(baseline?.plan_id, accepted.plan_id, "Compare must not lose the baseline after accepting a real child");
  assert.equal(baseline?.content_hash, captured.workspace.accepted_plan_pointer.accepted_plan_content_hash);
});

test("Compare names its accepted baseline truthfully after a child is accepted", () => {
  assert.ok(compareSource.includes('mapPane("baseline", "Current trip route", baseline, baselineUnavailable)'));
  assert.ok(compareSource.includes('<h3>Current accepted trip</h3>'));
  assert.ok(!compareSource.includes('mapPane("baseline", "Original route"'));
  assert.ok(!compareSource.includes('<h3>Keep original</h3>'));
  assert.ok(compareSource.includes('When no option is selected, an eligible recommended repair is selected automatically.'));
  assert.ok(compareSource.includes('Accepting a repair still requires an eligible evaluated preview and confirmation.'));
});

test("mutated accepted-pointer hash prevents Compare from presenting a mismatched baseline", () => {
  const workspace = structuredClone(captured.workspace);
  workspace.accepted_plan_pointer = {
    ...workspace.accepted_plan_pointer,
    accepted_plan_id: original.plan_id,
    accepted_plan_content_hash: "mismatched-content-hash",
  };
  assert.equal(compare.exactBaseline(workspace, { accepted_plan_id: original.plan_id })?.plan_id ?? null, null);
});

test("Compare baseline duration comes from the actual complete road legs", () => {
  const table = compare.selectedMetricsTable(original, { state: "unavailable" });
  const minutes = original.validated_legs.features.reduce((sum, leg) => sum + leg.properties.duration_s / 60, 0);
  const row = tableRow(table, "Strict route time");
  assert.equal(row[1], `${Number(minutes.toFixed(2))} minutes`);
  assert.equal(tableRow(table, "Road-validated route")[1], "Validated");
});

test("mutated route-coverage count cannot advertise a validated Compare baseline", () => {
  const missing = structuredClone(original);
  missing.validated_legs.features.pop();
  missing.coverage.complete = false;
  // A stale display status is deliberately retained to expose field disagreement.
  missing.coverage.status = "complete";
  const table = compare.selectedMetricsTable(missing, { state: "unavailable" });
  assert.equal(tableRow(table, "Road-validated route")[1], "Unavailable");
  assert.equal(tableRow(table, "Strict route time")[1], "Unavailable");
});

test("mutated certificate inner identity does not remain exact Compare evidence", () => {
  const workspace = structuredClone(captured.workspace);
  workspace.alternative_evidence[registered.plan_id].certificate.plan_id = accepted.plan_id;
  const selection = compare.resolveCompareSelection(workspace, { selected_alternative_id: registered.plan_id });
  assert.equal(selection.evidenceExact, false, "outer record identity cannot vouch for a crossed evaluator certificate");
  assert.equal(selection.evidence === null, true);
});

test("a persisted accepted certificate remains eligible with no active proposal", () => {
  const workspace = structuredClone(captured.workspace);
  workspace.alternative_evidence[accepted.plan_id] = {
    plan_id: accepted.plan_id, plan_content_hash: accepted.content_hash,
    certificate: structuredClone(preview.runtime_execution.evaluation_certificate),
    diff: structuredClone(preview.plan_diff),
  };
  const h = appHarness(workspace);
  assert.equal(h.state.session.proposal, null);
  const facts = h.planPresentationEvidence(accepted);
  assert.equal(facts.eligibility, "eligible");
  assert.equal(facts.certificateId, preview.certificate_id);
  assert.equal(facts.metrics.preservation_rate, preview.runtime_execution.evaluation_certificate.metrics.preservation_rate);
  const html = h.textRoutePanelHtml(accepted, original);
  assert.match(html, new RegExp(`data-plan-id="${accepted.plan_id}"`));
  assert.match(html, /Pfeiffer Big Sur State Park/);
});

test("a current unrelated preview cannot lend eligibility or booking metrics to the original", () => {
  const h = appHarness();
  h.state.session.proposal = structuredClone(preview);
  const facts = h.planPresentationEvidence(original);
  assert.equal(facts.eligibility, "Not evaluated");
  assert.equal(facts.certificateId, null);
  assert.equal(facts.permissions, null);
  const html = h.textRoutePanelHtml(original, original);
  assert.match(html, /<dt>Eligibility<\/dt><dd>Not evaluated<\/dd>/);
  assert.match(html, /<dt>Booking impact<\/dt><dd>Unavailable<\/dd>/);
});

test("mutated selected-day route gap does not present the remaining legs as a complete travel duration", () => {
  const incomplete = structuredClone(accepted);
  const missingIndex = incomplete.validated_legs.features.findIndex((leg) => leg.properties.day === 5);
  assert.ok(missingIndex >= 0);
  const [removed] = incomplete.validated_legs.features.splice(missingIndex, 1);
  incomplete.coverage.complete = false;
  incomplete.coverage.status = "incomplete";
  incomplete.coverage.gap_count = 1;
  incomplete.coverage.road_validated_leg_count -= 1;
  incomplete.gaps.features.push({
    type: "Feature", geometry: null,
    properties: { ...removed.properties, road_validated: false, validation_status: "missing_route" },
  });
  const h = appHarness();
  assert.equal(h.planRouteMinutes(incomplete), null);
  const html = h.textRoutePanelHtml(incomplete, original);
  const duration = html.match(/<dt>Travel duration<\/dt><dd>(.*?)<\/dd>/)?.[1];
  assert.match(duration || "", /Unavailable|partial|incomplete/i,
    "the duration must disclose the omitted required leg instead of summing only present legs");
});

function assessedChild() {
  const workspace = structuredClone(captured.workspace);
  const certificate = structuredClone(preview.runtime_execution.evaluation_certificate);
  const diff = structuredClone(preview.plan_diff || preview.runtime_execution.plan_diff);
  const assessment = {schema_version: "plan-assessment-v1", plan_id: accepted.plan_id,
    plan_content_hash: accepted.content_hash, parent_plan_id: diff.parent_plan_id,
    parent_plan_content_hash: original.content_hash,
    context_snapshot_id: certificate.route_validation.context_snapshot_id,
    reference_context_snapshot_id: certificate.route_validation.context_snapshot_id,
    certificate_id: certificate.certificate_id, certificate_content_hash: certificate.content_hash,
    diff_id: diff.diff_id, diff_content_hash: preview.diff_content_hash,
    source_scope: "saved_plan_context", certificate,
    weather: {state: "complete", mean: 0.1975, total: 1.58, known_stop_count: 8, stop_count: 8,
      missing_stop_ids: [], reference_mean: 0.2825, mean_change: -0.085, comparable: true},
    preservation: {preserved_stop_count: 7, reference_stop_count: 8, rate: 7 / 8,
      unchanged_day_count: 6, reference_day_count: 7},
    edit_cost: {weighted: 6, change_count: 3, components: [
      {kind: "added", count: 1, cost: 1}, {kind: "deleted", count: 1, cost: 2}, {kind: "road", count: 1, cost: 3},
    ]}, content_hash: "4444444444444444"};
  workspace.alternative_evidence[accepted.plan_id] = {plan_id: accepted.plan_id,
    plan_content_hash: accepted.content_hash, parent_plan_id: diff.parent_plan_id,
    certificate_id: certificate.certificate_id, diff_id: diff.diff_id,
    certificate, diff, source_hashes: {diff: assessment.diff_content_hash}};
  workspace.plan_assessments = {[accepted.plan_id]: assessment};
  return {workspace, assessment, diff, certificate};
}

test("saved child assessment retains parent comparison, signed exposure change, and edit cost after reload", () => {
  const {workspace, assessment} = assessedChild();
  const h = appHarness(workspace);
  assert.equal(h.state.session.proposal, null);
  const facts = h.planPresentationEvidence(accepted);
  assert.equal(facts.assessment, assessment);
  assert.equal(facts.assessment.weather.mean_change, -0.085);
  assert.equal(facts.assessment.preservation.rate, 7 / 8);
  assert.equal(facts.assessment.edit_cost.weighted, 6);
  const strip = {dataset: {}};
  const render = new Function("state", "$", "activeRenderPlan", "planPresentationEvidence", "planRouteMinutes", "formatMetric", "escapeHtml",
    `${section(appSource, "function renderMetrics()", "function evaluatedProposalCompareContext()")}; return renderMetrics;`)(
    h.state, () => strip, () => accepted, h.planPresentationEvidence, h.planRouteMinutes, String, String);
  render();
  assert.match(strip.innerHTML, /Mean change: -0\.085/);
  assert.match(strip.innerHTML, /7\/8 parent stops retained/);
  assert.match(strip.innerHTML, /6 points/);
  assert.match(strip.innerHTML, /added: 1 changes · 1 points/);
  assert.match(strip.innerHTML, /deleted: 1 changes · 2 points/);
  assert.match(strip.innerHTML, /road: 1 changes · 3 points/);
  assert.match(strip.innerHTML, /saved parent at evaluation, including after acceptance/);
  assert.doesNotMatch(strip.innerHTML, /own comparison baseline/);
});

test("crossed plan, certificate, diff, context, and accounting cannot lend assessment values", () => {
  for (const mutate of [
    ({assessment}) => {assessment.plan_id = original.plan_id;},
    ({assessment}) => {assessment.plan_content_hash = original.content_hash;},
    ({assessment}) => {assessment.certificate_id = "foreign";},
    ({assessment}) => {assessment.certificate_content_hash = "9999999999999999";},
    ({assessment}) => {assessment.certificate = {...assessment.certificate, plan_id: "foreign"};},
    ({assessment}) => {assessment.diff_id = "foreign";},
    ({assessment}) => {assessment.diff_content_hash = "9999999999999999";},
    ({assessment}) => {assessment.parent_plan_id = "foreign";},
    ({assessment}) => {assessment.parent_plan_content_hash = "9999999999999999";},
    ({assessment}) => {assessment.context_snapshot_id = "foreign";},
    ({assessment}) => {assessment.reference_context_snapshot_id = "foreign";},
    ({assessment}) => {delete assessment.reference_context_snapshot_id;},
    ({assessment}) => {assessment.source_scope = "live_forecast";},
    ({assessment}) => {assessment.weather.mean = NaN;},
    ({assessment}) => {assessment.weather.mean_change = 0;},
    ({assessment}) => {assessment.preservation.rate = 1;},
    ({assessment}) => {assessment.edit_cost.weighted = 0;},
    ({assessment}) => {assessment.edit_cost.components[0].cost = -1;},
    ({workspace}) => {workspace.alternative_evidence[accepted.plan_id].certificate_id = "foreign";},
  ]) {
    const input = assessedChild();
    mutate(input);
    assert.equal(appHarness(input.workspace).planPresentationEvidence(accepted).assessment, null, String(mutate));
  }
  const {workspace} = assessedChild();
  assert.equal(appHarness(workspace).planPresentationEvidence(original).assessment, null);
});

test("a numerically consistent exposure change requires the same saved reference context", () => {
  const {workspace, assessment} = assessedChild();
  const h = appHarness(workspace);
  assessment.reference_context_snapshot_id = "different-saved-context";
  assert.ok(Math.abs(assessment.weather.mean - assessment.weather.reference_mean - assessment.weather.mean_change) < 1e-8);
  assert.equal(h.planPresentationEvidence(accepted).assessment, null);
  Object.assign(assessment.weather, {comparable: false, mean_change: null});
  assert.equal(h.planPresentationEvidence(accepted).assessment, assessment,
    "different contexts still allow exposure, retention, and cost when no comparison is asserted");
});

test("preview assessments must match the current proposal certificate and diff, never a workspace fallback", () => {
  const input = assessedChild();
  const session = {...structuredClone(captured.session), proposal: structuredClone(preview)};
  session.proposal.repair.plan_assessment = structuredClone(input.assessment);
  const h = appHarness(input.workspace, session);
  assert.equal(h.planPresentationEvidence(accepted).assessment?.plan_id, accepted.plan_id);
  for (const key of ["certificate_content_hash", "diff_content_hash", "parent_plan_content_hash"]) {
    const saved = session.proposal.repair.plan_assessment[key];
    session.proposal.repair.plan_assessment[key] = "9999999999999999";
    assert.equal(h.planPresentationEvidence(accepted).assessment, null, key);
    session.proposal.repair.plan_assessment[key] = saved;
  }
  delete session.proposal.repair.plan_assessment;
  assert.equal(h.planPresentationEvidence(accepted).assessment, null, "workspace assessment cannot fill a missing preview assessment");
});

test("the real extracted preview normalizer preserves optional assessments without a presentation dependency", () => {
  const code = section(appSource, "const TYPED_EDIT_OPERATIONS", "function safeExternalLink");
  const normalize = new Function("state", `${code}; return normalizePreviewRepair;`)(
    {workspace: structuredClone(captured.workspace), session: structuredClone(captured.session)});
  const proposal = structuredClone(preview);
  proposal.repair.plan_assessment = assessedChild().assessment;
  const repair = normalize(proposal.repair, proposal);
  assert.ok(repair);
  assert.equal(repair.plan_assessment, proposal.repair.plan_assessment);
  const crossed = structuredClone(proposal);
  crossed.repair.plan_assessment.certificate_content_hash = "9999999999999999";
  assert.ok(normalize(crossed.repair, crossed), "core preview validation preserves this optional presentation payload");
  const h = appHarness(structuredClone(captured.workspace), {...captured.session, proposal: crossed});
  assert.equal(h.planPresentationEvidence(accepted).assessment, null, "presentation still withholds crossed metrics");
});

test("a preview without an exact certificate lends neither eligibility nor repair metrics", () => {
  for (const mutate of [
    certificate => {certificate.plan_id = "foreign";},
    certificate => {certificate.plan_content_hash = "9999999999999999";},
    certificate => {certificate.certificate_id = "foreign";},
    certificate => {certificate.content_hash = "9999999999999999";},
  ]) {
    const input = assessedChild();
    const proposal = structuredClone(preview);
    proposal.repair.plan_assessment = input.assessment;
    mutate(proposal.runtime_execution.evaluation_certificate);
    const h = appHarness(input.workspace, {...captured.session, proposal});
    const facts = h.planPresentationEvidence(accepted);
    assert.equal(facts.eligibility, "Not evaluated");
    assert.equal(facts.certificateId, null);
    assert.equal(facts.certificate, null);
    assert.equal(facts.repair, null);
    assert.equal(facts.permissions, null);
    assert.equal(facts.weightedEditCost, null);
    assert.equal(facts.assessment, null);
    assert.deepEqual(facts.metrics, {});
  }
});

test("a later accepted repair remains compared with its actual previous accepted parent", () => {
  const {workspace, assessment, diff, certificate} = assessedChild();
  const next = {...structuredClone(accepted), plan_id: "next_accepted", content_hash: "5555555555555555"};
  workspace.geography.plans.push(next);
  Object.assign(assessment, {plan_id: next.plan_id, plan_content_hash: next.content_hash,
    parent_plan_id: accepted.plan_id, parent_plan_content_hash: accepted.content_hash});
  Object.assign(certificate, {plan_id: next.plan_id, plan_content_hash: next.content_hash});
  Object.assign(diff, {parent_plan_id: accepted.plan_id, child_plan_id: next.plan_id});
  workspace.plan_assessments = {[next.plan_id]: assessment};
  workspace.alternative_evidence[next.plan_id] = {...workspace.alternative_evidence[accepted.plan_id],
    plan_id: next.plan_id, plan_content_hash: next.content_hash, parent_plan_id: accepted.plan_id};
  const h = appHarness(workspace, {...captured.session, accepted_plan_id: next.plan_id, proposal: null});
  const facts = h.planPresentationEvidence(next);
  assert.equal(facts.assessment.parent_plan_id, accepted.plan_id);
  assert.notEqual(facts.assessment.parent_plan_id, original.plan_id);
  assert.equal(facts.assessment.preservation.reference_stop_count, 8);
  assert.equal(facts.assessment.edit_cost.weighted, 6);
});

test("Compare receives only bound assessments, including exact preview evidence without a saved fallback", () => {
  const input = assessedChild();
  const h = appHarness(input.workspace);
  let context = null, options;
  const render = new Function("state", "evaluatedProposalCompareContext", "planPresentationEvidence", "boundPlanAssessment",
    "renderCompareWorkspace", "$", "navigate", "selectContext",
    `${section(appSource, "function renderCompare()", "async function downloadEvidenceBundle(")}; return renderCompare;`)(
    h.state, () => context, h.planPresentationEvidence, h.boundPlanAssessment, value => {options = value;},
    () => ({}), () => {}, () => {});
  render();
  assert.equal(options.assessments[accepted.plan_id], input.assessment);
  assert.equal(options.assessments[original.plan_id], undefined);
  input.assessment.context_snapshot_id = "crossed";
  render();
  assert.deepEqual(options.assessments, {});
  input.assessment.context_snapshot_id = input.certificate.route_validation.context_snapshot_id;

  h.state.session.proposal = structuredClone(preview);
  h.state.session.proposal.repair.plan_assessment = structuredClone(input.assessment);
  context = {scope: "preview", workspace: structuredClone(input.workspace), session: h.state.session};
  render();
  assert.equal(options.assessments[accepted.plan_id], h.state.session.proposal.repair.plan_assessment);
  context.workspace.alternative_evidence[accepted.plan_id].diff.parent_plan_id = "crossed";
  render();
  assert.deepEqual(options.assessments, {}, "Compare uses the context evidence diff, not a different workspace record");
  context.workspace.alternative_evidence[accepted.plan_id].diff.parent_plan_id = input.diff.parent_plan_id;
  delete h.state.session.proposal.repair.plan_assessment;
  render();
  assert.deepEqual(options.assessments, {}, "a current preview cannot borrow the saved assessment for its plan ID");
});

test("repair panel uses its bound child assessment, preserves zero, and retains the legacy fallback", () => {
  const input = assessedChild();
  const proposal = structuredClone(preview);
  proposal.repair.plan_assessment = input.assessment;
  const h = appHarness(input.workspace, {...captured.session, proposal});
  const panel = {innerHTML: "", addEventListener() {}};
  let displayed = proposal.geography_plan;
  const render = new Function("state", "acceptedPlan", "activeRenderPlan", "planPresentationEvidence",
    "previewCanBeAccepted", "escapeHtml", "formatMetric", "evaluatedEditEvidenceHtml", "$",
    `${section(appSource, "function renderRepair()", "function renderContextPanel()")}; return renderRepair;`)(
    h.state, () => original, () => displayed, h.planPresentationEvidence, () => false, String,
    value => value == null ? "Unavailable" : String(value), () => "", () => panel);
  render();
  assert.match(panel.innerHTML, /Saved weather mean change: -0\.085/);
  assert.doesNotMatch(panel.innerHTML, /Contextual risk delta: Unavailable/);
  Object.assign(input.assessment.weather, {mean: 0.2825, total: 2.26, mean_change: 0});
  render();
  assert.match(panel.innerHTML, /Saved weather mean change: 0/);
  Object.assign(input.assessment.weather, {state: "partial", mean: null, total: null, known_stop_count: 7,
    missing_stop_ids: ["unknown"], comparable: false, mean_change: null});
  proposal.repair.tradeoffs.weather_risk_delta = 0;
  render();
  assert.match(panel.innerHTML, /Saved weather mean change: Unavailable; saved coverage or reference context is not comparable/);
  assert.doesNotMatch(panel.innerHTML, /Contextual risk delta: 0/);
  delete proposal.repair.plan_assessment;
  render();
  assert.match(panel.innerHTML, /Contextual risk delta: 0/);
  assert.ok(appSource.includes('Contextual risk delta: ${formatMetric(repair.tradeoffs.weather_risk_delta)}'));
  proposal.runtime_execution.evaluation_certificate.content_hash = "9999999999999999";
  render();
  assert.match(panel.innerHTML, /Contextual risk delta: Unavailable/);
  assert.doesNotMatch(panel.innerHTML, /Contextual risk delta: 0/);
  proposal.geography_plan = structuredClone(original);
  displayed = original;
  input.workspace.plan_assessments[original.plan_id] = {...input.assessment, weather: {...input.assessment.weather, mean_change: 77}};
  render();
  assert.doesNotMatch(panel.innerHTML, /Saved weather mean change: 77/);
});

test("role HMAC preserves assessment float tokens and still covers every assessment field", async () => {
  const token = "controlled-role-integrity-regression";
  const code = section(appSource, "const TYPED_EDIT_OPERATIONS", "function safeExternalLink");
  const normalizers = new Function("state", `${code}; return {pythonStableJson, normalizeRoleProposalIntegrity};`)({token});
  const expected = '{"geography_plan":{"destination_places":[{"visit_duration_minutes":45}]},"repair":{"plan_assessment":{"edit_cost":{"change_count":1,"components":[{"cost":3.0,"count":1,"kind":"role_changes"}],"weighted":3.0},"preservation":{"preserved_stop_count":8,"rate":1.0,"reference_stop_count":8},"schema_version":"plan-assessment-v1","weather":{"known_stop_count":8,"mean":0.0,"mean_change":0.0,"reference_mean":0.0,"stop_count":8,"total":0.0}}}}';
  const proposal = JSON.parse(expected);
  assert.equal(normalizers.pythonStableJson(proposal), expected);
  const integrity = {schema_version: "evaluated-role-proposal-integrity-v1", algorithm: "hmac-sha256-session-token-v1",
    digest: createHmac("sha256", token).update(expected).digest("hex")};
  proposal.role_proposal_integrity = integrity;
  assert.equal(await normalizers.normalizeRoleProposalIntegrity(integrity, proposal), integrity);
  for (const mutate of [
    candidate => {candidate.repair.plan_assessment.weather.mean_change = -0.1;},
    candidate => {candidate.repair.plan_assessment.preservation.rate = 0.875;},
    candidate => {candidate.repair.plan_assessment.edit_cost.weighted = 0;},
    candidate => {candidate.repair.plan_assessment.weather.known_stop_count = 7;},
    candidate => {delete candidate.repair.plan_assessment;},
    candidate => {candidate.geography_plan.destination_places[0].visit_duration_minutes = 46;},
  ]) {
    const forged = structuredClone(proposal);
    mutate(forged);
    assert.equal(await normalizers.normalizeRoleProposalIntegrity(integrity, forged), null);
  }
  assert.equal(normalizers.pythonStableJson({weather: {mean_change: 0}, preservation: {rate: 1}, edit_cost: {weighted: 3}}),
    '{"edit_cost":{"weighted":3},"preservation":{"rate":1},"weather":{"mean_change":0}}',
    "assessment float rules do not change similarly named unrelated metadata");
});
