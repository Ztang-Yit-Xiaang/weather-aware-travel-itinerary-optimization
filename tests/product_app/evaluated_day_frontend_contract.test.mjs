import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";

const source = fs.readFileSync(new URL("../../src/itinerary_system/product_app/static/js/app.js", import.meta.url), "utf8");
const code = source.slice(source.indexOf("const TYPED_EDIT_OPERATIONS"), source.indexOf("function safeExternalLink"));
const normalizers = state => new Function("state", `${code}\nreturn {
  draftStopOrderByDay, normalizeDayMoves, normalizeTypedEditCapabilities,
  draftCombinationBlocker, normalizeDraftImpactPreview, normalizeEvaluatedPreviewResponse,
  computedStableContentHash, normalizeRouteValidation,
};`)(state);
const move = (target, day, type = "set_stop_day") => ({type, target, parameters: {day}});
const workspace = {
  timeline: [1, 2, 3].map(day => ({day})),
  geography: {plans: [{plan_id: "parent", stops: {features: [
    ["a", 1], ["b", 1], ["c", 2],
  ].map(([stop_id, day], index) => ({properties: {stop_id, day, sequence_index: index + 1}}))}}]},
  draft_capabilities: {executable_combinations: [{cardinality: 4,
    operations: ["set_stop_day", "move_day", "set_stop_order", "set_stop_duration"]}]},
};
const unit = normalizers({workspace, session: {accepted_plan_id: "parent"}});

test("simultaneous typed and legacy moves preserve empty days and append after remaining stops", () => {
  assert.deepEqual([...unit.draftStopOrderByDay([move("a", 2), move("c", 1, "move_day")])],
    [[1, ["b", "c"]], [2, ["a"]], [3, []]]);
  assert.deepEqual([...unit.draftStopOrderByDay([move("c", 3)])],
    [[1, ["a", "b"]], [2, []], [3, ["c"]]]);
  assert.deepEqual([...unit.draftStopOrderByDay([move("a", 2),
    {type: "set_stop_order", target: "a", parameters: {day: 2, sequence_index: 0}}])],
    [[1, ["b"]], [2, ["a", "c"]], [3, []]]);
  assert.equal(unit.draftCombinationBlocker([move("a", 2),
    {type: "set_stop_duration", target: "a", parameters: {duration: {mode: "exact"}}}]), null);
});

test("unknown targets/days, same-day and duplicate moves are rejected", () => {
  for (const draft of [[move("missing", 2)], [move("a", 4)], [move("a", 1)],
    [move("a", 2), move("a", 3, "move_day")], [move("a", "2")]]) {
    assert.equal(unit.draftStopOrderByDay(draft), null);
  }
  const days = unit.draftStopOrderByDay([move("a", 2)]);
  const diff = {day_moves: [{stop_id: "a", from_day: 1, to_day: 2, owner_strength: "", cost: 2}]};
  assert.ok(unit.normalizeDayMoves(diff, days));
  assert.equal(unit.normalizeDayMoves({day_moves: []}, days), null);
  assert.equal(unit.normalizeDayMoves({day_moves: [...diff.day_moves, ...diff.day_moves]}, days), null);
  assert.equal(unit.normalizeDayMoves({day_moves: [{...diff.day_moves[0], to_day: 3}]}, days), null);
});

test("additive edit matrices bind both IDs to the exact evidence digest and require complete roads", () => {
  const sha = "a".repeat(64);
  const route = {matrix_id: `route_matrix_edit_${sha.slice(0, 16)}`,
    source_bundle_id: `route_bundle_edit_${sha.slice(0, 16)}`, source_content_sha256: sha,
    context_snapshot_id: "same-context", required_leg_count: 1, present_leg_count: 1,
    road_validated_leg_count: 1, fallback_leg_count: 0, invalid_value_count: 0,
    missing_leg_count: 0, publication_ready: true, errors: [], warnings: []};
  assert.ok(unit.normalizeRouteValidation(route));
  for (const patch of [{matrix_id: "route_matrix_edit_bbbbbbbbbbbbbbbb"},
    {source_content_sha256: "b".repeat(64)}, {source_bundle_id: "route_bundle_edit_bbbbbbbbbbbbbbbb"},
    {fallback_leg_count: 1}, {missing_leg_count: 1}, {publication_ready: false}]) {
    assert.equal(unit.normalizeRouteValidation({...route, ...patch}), null);
  }
});

test("actual evidence renderer shows requested and evaluated days without promoting ineligibility", () => {
  const renderer = source.slice(source.indexOf("function evaluatedEditEvidenceHtml("), source.indexOf("function tripPlanningEvidenceHtml("));
  const textHelpers = source.slice(source.indexOf("function escapeHtml("), source.indexOf("const TYPED_EDIT_OPERATIONS"));
  const render = new Function("stopNameForId", "acceptedPlan", "activeGeography", "operationDisplayName", "humanLabel", "formatMetric",
    `${textHelpers}\n${renderer}\nreturn evaluatedEditEvidenceHtml;`)(
    () => "<untrusted stop>", () => ({}), () => ({}), type => type, value => value, String,
  );
  const html = render({schema_version: "draft-preview-v1", state: "ineligible", reason: "independent_evaluation_failed",
    compiled_request: {operations: [move("a", 2, "move_day")]},
    plan_diff: {day_moves: [{stop_id: "a", from_day: 1, to_day: 2, cost: 2}]},
    evidence: {hard_feasibility_status: "FAILED"}, route_validation: {required_leg_count: 2, road_validated_leg_count: 2},
  });
  assert.match(html, /Move to Day 2/);
  assert.match(html, /Day 1 → Day 2 · 2 edit points/);
  assert.match(html, /Evaluated ineligible/);
  assert.match(html, /has not been accepted/);
  assert.match(html, /&lt;untrusted stop&gt;/);
  assert.doesNotMatch(html, /Evaluated eligible|Hard feasibility passed|<untrusted stop>/);
});

const actualPath = process.env.ACTUAL_EVALUATED_DAY_CONTRACT_PATH;
if (actualPath) {
  const actual = JSON.parse(fs.readFileSync(actualPath, "utf8"));
  for (const [index, row] of (Array.isArray(actual) ? actual : actual.cases || [actual]).entries()) {
    const state = {workspace: row.workspace || actual.workspace, session: row.before_session};
    const api = normalizers(state);
    test(`actual day API case ${index}: capability, impact, complete preview and lineage`, async () => {
      const before = structuredClone(state.session);
      assert.ok(api.normalizeTypedEditCapabilities(state.workspace.typed_edit_capabilities));
      if (row.impact) assert.ok(api.normalizeDraftImpactPreview(row.impact));
      assert.ok(await api.normalizeEvaluatedPreviewResponse(row.preview, row.expected));
      assert.deepEqual(state.session, before, "normalization must not mutate the editing session");
    });
    if (row.preview.proposal.child_plan_id) test(`actual day API case ${index} rejects a foreign accepted-plan assessment or context`, async () => {
      for (const patch of [{plan_content_hash: "0".repeat(16)}, {context_snapshot_id: "foreign-context"}]) {
        const workspace = structuredClone(state.workspace);
        Object.assign(workspace.plan_assessments[row.expected.accepted_plan_id], patch);
        assert.equal(await normalizers({workspace, session: row.before_session})
          .normalizeEvaluatedPreviewResponse(row.preview, row.expected), null);
      }
    });
    const mutations = [
      ["foreign parent", p => { p.parent_plan_content_hash = "0".repeat(16); }],
      ["foreign certificate", p => { p.certificate_identity.plan_id = "plan_1111111111111111"; }],
      ["foreign diff", p => { p.diff_identity.parent_plan_id = "plan_1111111111111111"; }],
      ["wrong draft", p => { p.compiled_request.operations[0].parameters.day = 21; }],
    ];
    if (row.preview.proposal.child_plan_id) mutations.push(
      ["wrong map day", p => { p.geography_plan.stops.features[0].properties.day = 21; }],
      ["missing recalculated road", p => { p.geography_plan.validated_legs.features.pop(); }],
      ["fallback road", p => { p.geography_plan.validated_legs.features[0].properties.fallback_used = true; }],
      ["inconsistent geometry distance", p => { p.geography_plan.validated_legs.features[0].properties.distance_m *= 10; }],
      ["unknown route geometry source", p => { p.geography_plan.validated_legs.features[0].properties.geometry_source = "unverified_geometry"; }],
    );
    for (const [name, mutate] of mutations) test(`actual day API case ${index} rejects ${name}`, async () => {
      const forged = structuredClone(row.preview);
      mutate(forged.proposal);
      forged.session.proposal = structuredClone(forged.proposal);
      assert.equal(await api.normalizeEvaluatedPreviewResponse(forged, row.expected), null);
    });
    if (row.preview.proposal.evaluation_certificate) {
      test(`actual day API case ${index} binds the session certificate and exact requested day diff`, async () => {
        const mismatch = structuredClone(row.preview);
        mismatch.session.proposal.evaluation_certificate.plan_id = "plan_1111111111111111";
        assert.equal(await api.normalizeEvaluatedPreviewResponse(mismatch, row.expected), null);
        const forged = structuredClone(row.preview), p = forged.proposal, diff = p.plan_diff;
        diff.day_moves[0].to_day = 21;
        const seed = {parent_plan_id: diff.parent_plan_id, child_plan_id: diff.child_plan_id,
          added: diff.added_stops, deleted: diff.deleted_stops, day_moves: diff.day_moves,
          time_shifts: diff.time_shifts, reorder: diff.reorder_changes, lodging: diff.lodging_changes,
          road: diff.road_changes, unchanged_days: diff.unchanged_days, weighted_edit_cost: diff.weighted_edit_cost};
        if (diff.attribute_ownership_evidence) seed.attribute_ownership_evidence = diff.attribute_ownership_evidence;
        p.diff_id = p.diff_identity.diff_id = diff.diff_id = `diff_${await api.computedStableContentHash(seed)}`;
        p.diff_content_hash = p.diff_identity.content_hash = await api.computedStableContentHash(diff);
        forged.session.proposal = structuredClone(p);
        assert.equal(await api.normalizeEvaluatedPreviewResponse(forged, row.expected), null);
      });
    }
  }
}
