import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { recordedJson } from "./recorded-runtime-fixture.mjs";
import { invalidateMapReadiness } from "../../src/itinerary_system/product_app/static/js/map-controller-v2.js";
import { restoreInterestPreferences } from "../../src/itinerary_system/product_app/static/js/workspace-storage.js";

const appSource = readFileSync(process.argv[2] || new URL("../../src/itinerary_system/product_app/static/js/app.js", import.meta.url), "utf8");
const mapSource = readFileSync(new URL("../../src/itinerary_system/product_app/static/js/map-controller-v2.js", import.meta.url), "utf8");

function sourceSection(source, startMarker, endMarker) {
  const start = source.indexOf(startMarker);
  const end = source.indexOf(endMarker, start + startMarker.length);
  assert.ok(start >= 0 && end > start, `${startMarker} must be extractable`);
  return source.slice(start, end);
}

function loadFunction(source, name, dependencies) {
  return new Function(...Object.keys(dependencies), `${source}\nreturn ${name};`)(...Object.values(dependencies));
}

test("mobile preview summary uses the current evaluated diff and never a stale or ineligible child", () => {
  const summarize = loadFunction(sourceSection(appSource, "function mapPreviewSummaryHtml(", "function renderMap()"), "mapPreviewSummaryHtml", {
    diffChangedDays: () => [5],
    escapeHtml: value => String(value).replaceAll("<", "&lt;"),
    stopNameForId: (id, plan) => plan.names[id],
  });
  const parent = { plan_id: "parent", names: { old: "Old <stop>" } };
  const child = { plan_id: "child", content_hash: "child-hash", names: { next: "New stop" } };
  const proposal = { state: "eligible", child_plan_id: "child", child_plan_content_hash: "child-hash", plan_diff: {
    parent_plan_id: "parent", child_plan_id: "child",
    deleted_stops: [{ stop_id: "old", day: 5 }], added_stops: [{ stop_id: "next", day: 5 }],
  } };
  const summary = summarize(proposal, child, parent);
  assert.match(summary, /Evaluated preview · not accepted/);
  assert.match(summary, /Day 5/);
  assert.match(summary, /Old &lt;stop> → New stop/);
  assert.match(summary, /data-plan-id="child" data-plan-content-hash="child-hash"/);
  for (const invalid of [
    { ...proposal, state: "ineligible" },
    { ...proposal, child_plan_id: "stale" },
    { ...proposal, child_plan_content_hash: "stale" },
    { ...proposal, plan_diff: { ...proposal.plan_diff, parent_plan_id: "stale" } },
  ]) assert.equal(summarize(invalid, child, parent), "");
});

test("historical edit-disabled accepted-plan capabilities cannot enable a mutation", () => {
  const accepted = recordedJson("results/e2e/runtime_optimizer_repair_deterministic_20260905_v2/accepted_reload/accept_response.json");
  const capabilities = accepted.workspace.typed_edit_capabilities;
  const contractSource = sourceSection(appSource, "const TYPED_EDIT_OPERATIONS", "function safeExternalLink");
  const normalize = loadFunction(contractSource, "normalizeTypedEditCapabilities", { state: {} });
  assert.equal(normalize(capabilities), capabilities);
  for (const [name, capability] of Object.entries(capabilities.operations)) {
    assert.equal(capability.blocking_code, "accepted_plan_requires_new_repair_baseline");
    for (const flag of ["enabled", "preview_executable", "evaluated_repair"]) {
      assert.equal(capability[flag], false, `${name}.${flag} remains disabled`);
      const forged = structuredClone(capabilities);
      forged.operations[name][flag] = true;
      assert.equal(normalize(forged), null, `reject contradictory ${name}.${flag}`);
    }
  }
});

test("an accepted real child remains displayable without permitting unknown plan roles", {
  skip: !process.env.RUNTIME_PREVIEW_EVIDENCE_DIR,
}, () => {
  const directory = process.env.RUNTIME_PREVIEW_EVIDENCE_DIR;
  const capturedPayload = (name) => JSON.parse(JSON.parse(readFileSync(`${directory}/${name}`, "utf8")).response_body_utf8);
  const preview = capturedPayload("product_preview_http_io.json").proposal.geography_plan;
  const geography = capturedPayload("product_reload_http_io.json").workspace.geography;
  const accepted = structuredClone(preview);
  accepted.role = "accepted";
  accepted.label = "Accepted plan";
  for (const name of ["stops", "route_path", "validated_legs", "gaps"]) {
    for (const feature of accepted[name].features) feature.properties.role = "accepted";
  }
  const source = sourceSection(mapSource, "const EXPECTED_GEOGRAPHY_SCHEMA", "function localAssetUrl");
  const { validatePlan, selectVisiblePlans } = loadFunction(
    `${source}\nconst validators = { validatePlan, selectVisiblePlans };`, "validators", {},
  );
  assert.equal(validatePlan(accepted), accepted);
  const selected = selectVisiblePlans({
    ...geography,
    plans: [...geography.plans.filter((plan) => plan.plan_id !== accepted.plan_id), accepted],
  }, accepted.plan_id);
  assert.equal(selected.active, accepted);
  assert.equal(selected.original.role, "original");
  assert.notEqual(selected.original.plan_id, accepted.plan_id);
  assert.throws(() => validatePlan({ ...accepted, role: "unknown_accepted_role" }), /geography_plan_invalid/);
});

test("a stale geometry digest cannot publish over a newer map render", async () => {
  const pending = new Map();
  const fallbacks = [];
  const controllerSource = sourceSection(mapSource, "export function createGeographicMapController(", "/** Link two pane-owned controllers").replace("export function", "function");
  const empty = () => ({ type: "FeatureCollection", features: [] });
  const container = { dataset: {}, isConnected: true };
  const create = loadFunction(controllerSource, "createGeographicMapController", {
    invalidateMapReadiness,
    selectVisiblePlans: (_geography, planId) => ({ original: { plan_id: "parent" }, plans: [{ plan_id: planId }] }),
    collectFeatureCollection: empty,
    deriveRouteAnchors: empty,
    resolveGapMarkers: () => ({ descriptions: [] }),
    exploratoryPinFeature: () => null,
    draftRouteFeatureCollection: empty,
    poiCandidateFeatureCollections: empty,
    validateDraftWaypoint: () => {},
    textFallbackFor: (plans) => ({ planId: plans[0].plan_id }),
    diagnosticsFor: (_plans, _gaps, planId) => new Promise((resolve) => pending.set(planId, resolve)),
    loadMapRuntime: async () => { container.isConnected = false; return {}; },
  });
  // Unmount after digest publication to avoid a visual runtime; the real
  // generation guard and asynchronous publication order are exercised.
  const controller = create({ container, mapConfig: {}, onTextFallback: (value) => fallbacks.push(value.planId) });
  const older = controller.render({ geography: {}, activePlanId: "older" });
  const newer = controller.render({ geography: {}, activePlanId: "newer" });
  assert.deepEqual([...pending.keys()], ["older", "newer"]);
  pending.get("newer")({ activePlanId: "newer", activeGeometryHash: "newer-hash" });
  await newer;
  // Keep connectivity from masking the generation guard being tested.
  container.isConnected = true;
  pending.get("older")({ activePlanId: "older", activeGeometryHash: "older-hash" });
  await older;
  assert.equal(controller.diagnostics().activePlanId, "newer");
  assert.deepEqual(fallbacks, ["newer"], "old render must not publish textual state either");
});

function lifecycleHarness(parent = false) {
  const plan = { plan_id: parent ? "parent" : "child", content_hash: parent ? "parent-hash" : "child-hash", stops: { features: [{ properties: { stop_id: "pfeiffer" } }] } };
  const state = {
    session: { proposal: parent ? null : { state: "eligible", acceptance_eligible: true, child_plan_id: "child" } },
    previewRuntime: { status: parent ? "PARENT_RENDERED" : "PREVIEW_DATA_READY", epoch: 1, requestId: "request" },
    acknowledgedPreviewPlanId: null,
  };
  const textRoute = { open: false };
  const recovery = { hidden: true };
  const stage = { dataset: {}, querySelector(selector) {
    return selector === "#preview-map-recovery" ? recovery : textRoute;
  } };
  const element = { dataset: {}, classList: { add() {}, remove() {} }, closest: () => stage };
  const acceptControl = { disabled: true };
  const observed = { notifications: [], contexts: 0, toasts: [] };
  const source = "let pendingSelection = null;\n" + sourceSection(appSource, "function updateGeographicMapStatus(", "\nfunction timeWindowLabel(")
    + sourceSection(appSource, "function previewCanBeAccepted()", "\nasync function submitAcceptance(")
    + sourceSection(appSource, "function copilotPreviewState()", "\nfunction activeGeography()");
  const functions = loadFunction(source + "\nconst exports = { updateGeographicMapStatus, previewCanBeAccepted, copilotPreviewState, setSelectionPending(value) { pendingSelection = value; updateAcceptanceControl(); } };", "exports", {
    state,
    $: selector => selector === "#accept-repair" ? acceptControl : element,
    activeRenderPlan: () => plan,
    activeProposalPlan: () => state.session.proposal?.state === "eligible" ? plan : null,
    copilot: { previewStateChanged() { observed.notifications.push(functions.copilotPreviewState()); } },
    toast(message) { observed.toasts.push(message); },
    renderContextPanel() { observed.contexts += 1; },
  });
  const ready = () => functions.updateGeographicMapStatus({ state: "ready", activePlanId: plan.plan_id, activePlanContentHash: plan.content_hash, activeGeometryHash: "a".repeat(64), activeMarkerIds: ["pfeiffer"], visiblePlanCount: 2, gapCount: 0 });
  return { ...functions, state, stage, ready, element, observed, acceptControl, textRoute, recovery };
}

test("a child without a map acknowledgement can be reviewed and retried", () => {
  const h = lifecycleHarness();
  h.updateGeographicMapStatus({ state: "failed", code: "map_acknowledgement_timeout" });
  assert.equal(h.stage.dataset.previewState, "MAP_RENDER_FAILED");
  assert.equal(h.stage.dataset.renderedMapPlanId, undefined);
  assert.equal(h.textRoute.open, true);
  assert.equal(h.recovery.hidden, false);
  assert.equal(h.acceptControl.disabled, true);
  h.updateGeographicMapStatus({ state: "loading", code: "map_render_revalidation_pending" });
  assert.equal(h.textRoute.open, true);
  assert.equal(h.acceptControl.disabled, true);
  h.ready();
  assert.equal(h.stage.dataset.previewState, "PREVIEW_RENDERED");
  assert.equal(h.recovery.hidden, true);
  assert.equal(h.acceptControl.disabled, false);
});

test("an earlier map cannot advance a solver request that is still in flight", () => {
  const h = lifecycleHarness();
  h.state.previewRuntime.status = "PREVIEW_RUNNING";
  h.ready();
  assert.equal(h.stage.dataset.previewState, "PREVIEW_RUNNING");
  assert.equal(h.state.acknowledgedPreviewPlanId, null);
  assert.equal(h.acceptControl.disabled, true);
});

test("map-status notifications: update readiness without replacing decision controls", () => {
  const h = lifecycleHarness(true);
  h.ready();
  for (const code of ["map_camera_revalidation_pending", "map_resize_revalidation_pending"]) {
    const contexts = h.observed.contexts;
    h.updateGeographicMapStatus({ state: "loading", code });
    h.updateGeographicMapStatus({ state: "loading", code });
    assert.equal(h.observed.contexts, contexts);
    assert.equal(h.acceptControl.disabled, true);
    assert.equal(h.element.dataset.mapStatusCode, code);
    assert.equal(h.element.hidden, false);
    assert.match(h.element.textContent, /Loading/);
    assert.equal(h.stage.dataset.renderedMapPlanId, undefined);
    assert.equal(h.stage.dataset.renderedGeometryHash, undefined);
    assert.equal(h.stage.dataset.renderedMarkerIds, undefined);
    h.ready();
    h.ready();
    assert.equal(h.observed.contexts, contexts);
    assert.equal(h.element.hidden, true);
    assert.equal(h.stage.dataset.renderedMapPlanId, "parent");
    assert.equal(h.stage.dataset.renderedGeometryHash, "a".repeat(64));
    assert.deepEqual(JSON.parse(h.stage.dataset.renderedMarkerIds), ["pfeiffer"]);
    assert.equal(h.stage.dataset.previewState, "PARENT_RENDERED");
    assert.equal(h.observed.notifications.length, 0, "An unchanged parent has no card transition to announce");
    assert.equal(h.state.acknowledgedPreviewPlanId, null);
    assert.equal(h.previewCanBeAccepted(), false);
  }
  assert.equal(h.observed.toasts.length, 0);
  const child = lifecycleHarness();
  const originalControl = child.acceptControl;
  child.ready();
  assert.equal(originalControl.disabled, false);
  child.updateGeographicMapStatus({ state: "loading", code: "map_camera_revalidation_pending" });
  assert.equal(originalControl.disabled, true);
  child.ready();
  assert.equal(originalControl.disabled, false);
  assert.equal(child.acceptControl, originalControl);
  assert.equal(child.observed.contexts, 0);
  child.setSelectionPending(Promise.resolve(true));
  assert.equal(originalControl.disabled, true, "A map ACK cannot enable acceptance before selection and impact reads settle");
  child.setSelectionPending(null);
  assert.equal(originalControl.disabled, false);
});

test("map-status notifications: identity failure and parent recovery each notify once", () => {
  const h = lifecycleHarness(true);
  h.ready();
  const invalid = { state: "ready", activePlanId: "older", activePlanContentHash: "older-hash",
    activeGeometryHash: "b".repeat(64), activeMarkerIds: ["pfeiffer"] };
  h.updateGeographicMapStatus(invalid);
  h.updateGeographicMapStatus(invalid);
  assert.equal(h.observed.notifications.length, 1);
  assert.equal(h.observed.notifications[0].status, "MAP_IDENTITY_FAILED");
  assert.match(h.observed.notifications[0].message, /map.*identity/i);
  assert.equal(h.stage.dataset.renderedMapPlanId, undefined);
  assert.equal(h.previewCanBeAccepted(), false);
  h.ready();
  h.ready();
  assert.deepEqual(h.observed.notifications.map(preview => preview.status), ["MAP_IDENTITY_FAILED", "PARENT_RENDERED"]);
  assert.equal(h.observed.notifications[1].planId, null);
  assert.equal(h.observed.notifications[1].message, null);
  assert.equal(h.stage.dataset.renderedMapPlanId, "parent");
  assert.equal(h.element.hidden, true);
  assert.equal(h.previewCanBeAccepted(), false, "A recovered parent is not an eligible child preview");
  assert.equal(h.observed.contexts, 0);
  assert.equal(h.acceptControl.disabled, true);
  assert.equal(h.observed.toasts.length, 0);
});

test("map-status notifications: matched acknowledgement still announces a newly rendered child", () => {
  const h = lifecycleHarness();
  h.state.acknowledgedPreviewPlanId = "child";
  assert.equal(h.state.previewRuntime.status, "PREVIEW_DATA_READY");
  assert.equal(h.previewCanBeAccepted(), false);
  h.ready();
  assert.equal(h.observed.notifications.length, 1);
  const preview = h.observed.notifications[0];
  assert.equal(preview.status, "PREVIEW_RENDERED");
  assert.equal(preview.planId, "child");
  assert.equal(preview.mapPlanId, "child", "Notification observes the finalized acknowledgement");
  assert.equal(h.previewCanBeAccepted(), true);
  h.ready();
  assert.equal(h.observed.notifications.length, 1, "An identical ready callback does not rebuild the card");
  assert.equal(h.observed.toasts.length, 0, "The existing matched acknowledgement does not trigger the new-ack toast branch");
  assert.equal(h.observed.contexts, 0);
  assert.equal(h.acceptControl.disabled, false);
  assert.equal(h.stage.dataset.renderedMapPlanId, "child");
});

test("map-status notifications: child loading failure and recovery notify only on transitions", () => {
  const h = lifecycleHarness();
  h.ready();
  assert.equal(h.previewCanBeAccepted(), true);
  for (const [state, code, expected] of [
    ["loading", "map_resize_revalidation_pending", "PREVIEW_DATA_READY"],
    ["failed", "map_tile_coverage_incomplete", "MAP_RENDER_FAILED"],
  ]) {
    const notifications = h.observed.notifications.length, contexts = h.observed.contexts;
    h.updateGeographicMapStatus({ state, code });
    assert.equal(h.observed.notifications.length, notifications + 1);
    assert.equal(h.observed.notifications.at(-1).status, expected);
    assert.equal(h.observed.notifications.at(-1).mapPlanId, null);
    assert.equal(h.previewCanBeAccepted(), false);
    assert.equal(h.stage.dataset.renderedMapPlanId, undefined);
    assert.equal(h.stage.dataset.renderedGeometryHash, undefined);
    assert.equal(h.stage.dataset.renderedMarkerIds, undefined);
    h.updateGeographicMapStatus({ state, code });
    assert.equal(h.observed.notifications.length, notifications + 1, "Duplicate status keeps decision controls without another Copilot rebuild");
    assert.equal(h.observed.contexts, contexts);
    assert.equal(h.acceptControl.disabled, true);
    assert.equal(h.element.dataset.mapStatusCode, code);
  }
  assert.match(h.observed.notifications.at(-1).message, /map.*(?:rendered|verified)/i);
  h.ready();
  h.ready();
  assert.deepEqual(h.observed.notifications.map(preview => preview.status), [
    "PREVIEW_RENDERED", "PREVIEW_DATA_READY", "MAP_RENDER_FAILED", "PREVIEW_RENDERED",
  ]);
  assert.equal(h.observed.notifications.at(-1).mapPlanId, "child");
  assert.equal(h.previewCanBeAccepted(), true);
  assert.equal(h.stage.dataset.renderedMapPlanId, "child");
  assert.equal(h.stage.dataset.renderedGeometryHash, "a".repeat(64));
  assert.equal(h.observed.contexts, 0);
  assert.equal(h.acceptControl.disabled, false);
  assert.equal(h.observed.toasts.length, 2, "Only the initial acknowledgement and recovery announce preview readiness");
});

test("map loading and failure revoke ready state and acceptance until a new acknowledgement", () => {
  const h = lifecycleHarness();
  const evaluationMessage = "The typed draft produced an immutable in-memory child that passed independent evaluation.";
  h.state.session.proposal.message = evaluationMessage;
  assert.equal(h.previewCanBeAccepted(), false);
  h.ready();
  assert.equal(h.previewCanBeAccepted(), true);
  h.updateGeographicMapStatus({ state: "loading", code: "map_resize_revalidation_pending" });
  assert.equal(h.state.previewRuntime.status, "PREVIEW_DATA_READY");
  assert.equal(h.state.acknowledgedPreviewPlanId, null);
  assert.equal(h.stage.dataset.renderedMapPlanId, undefined);
  assert.equal(h.previewCanBeAccepted(), false);
  h.ready();
  assert.equal(h.previewCanBeAccepted(), true);
  h.updateGeographicMapStatus({ state: "failed", code: "map_tile_coverage_incomplete" });
  assert.equal(h.state.previewRuntime.status, "MAP_RENDER_FAILED");
  assert.equal(h.state.acknowledgedPreviewPlanId, null);
  assert.equal(h.previewCanBeAccepted(), false);
  assert.match(h.copilotPreviewState().message, /map.*(?:rendered|verified)/i);
  assert.match(h.copilotPreviewState().message, /disabled.*retry/i);
  assert.notEqual(h.copilotPreviewState().message, evaluationMessage,
    "A map failure must not reuse the evaluator's success message as its failure reason");
  h.ready();
  assert.equal(h.previewCanBeAccepted(), true);
  assert.equal(h.copilotPreviewState().message, evaluationMessage,
    "A fresh exact acknowledgement clears the map failure explanation");
  h.updateGeographicMapStatus({ state: "ready", activePlanId: "older", activePlanContentHash: "older-hash", activeGeometryHash: "b".repeat(64), activeMarkerIds: ["bixby"] });
  assert.equal(h.state.previewRuntime.status, "MAP_IDENTITY_FAILED");
  assert.equal(h.state.acknowledgedPreviewPlanId, null);
  assert.equal(h.previewCanBeAccepted(), false);
  assert.match(h.copilotPreviewState().message, /map.*identity/i);
  assert.match(h.copilotPreviewState().message, /disabled.*retry/i);
});

test("acceptance requires a rendered matching eligible child, including handler entry", async () => {
  const h = lifecycleHarness();
  for (const status of ["PREVIEW_DATA_READY", "PREVIEW_RUNNING", "PREVIEW_INELIGIBLE", "MAP_RENDER_FAILED", "MAP_IDENTITY_FAILED"]) {
    h.state.previewRuntime.status = status;
    h.state.acknowledgedPreviewPlanId = "child";
    assert.equal(h.previewCanBeAccepted(), false, status);
  }
  h.state.previewRuntime.status = "PREVIEW_RENDERED";
  h.state.acknowledgedPreviewPlanId = "older";
  assert.equal(h.previewCanBeAccepted(), false);
  let requests = 0;
  let confirmations = 0;
  const submit = loadFunction(sourceSection(appSource, "async function submitAcceptance(", "\nfunction renderRepair("), "submitAcceptance", {
    state: h.state,
    pendingSelection: null,
    previewCanBeAccepted: h.previewCanBeAccepted,
    toast() {},
    window: { confirm: () => { confirmations += 1; return true; } },
    api: async () => { requests += 1; throw new Error("unexpected acceptance request"); },
  });
  await submit("accept_repair");
  assert.equal(requests, 0);
  assert.equal(confirmations, 0);
  h.state.acknowledgedPreviewPlanId = "child";
  assert.equal(h.previewCanBeAccepted(), true);
  h.state.session.proposal.acceptance_eligible = false;
  assert.equal(h.previewCanBeAccepted(), false);
});

function acceptanceHarness() {
  const state = {
    session: { session_id: "session", revision: 4, accepted_plan_id: "parent", proposal: {
      state: "eligible", acceptance_eligible: true, child_plan_id: "child", child_plan_content_hash: "child-hash",
    } },
    previewRuntime: { status: "PREVIEW_RENDERED" }, acknowledgedPreviewPlanId: "child",
  };
  const dialog = new EventTarget();
  Object.assign(dialog, { open: false, dataset: {}, returnValue: "", shows: 0 });
  dialog.showModal = () => { dialog.open = true; dialog.shows += 1; };
  dialog.close = (value) => {
    if (value !== undefined) dialog.returnValue = value;
    dialog.open = false;
    dialog.dispatchEvent(new Event("close"));
  };
  const message = { textContent: "" };
  const confirm = { textContent: "" };
  const requests = [];
  const toasts = [];
  let deliver;
  const submit = loadFunction(sourceSection(appSource, "async function submitAcceptance(", "\nfunction renderRepair("), "submitAcceptance", {
    state, pendingSelection: null,
    $: selector => ({ "#acceptance-dialog": dialog, "#acceptance-message": message, "#acceptance-confirm": confirm })[selector],
    previewCanBeAccepted: () => state.previewRuntime.status === "PREVIEW_RENDERED"
      && state.session.proposal?.acceptance_eligible === true
      && state.acknowledgedPreviewPlanId === state.session.proposal.child_plan_id,
    window: { confirm() { throw new Error("native_confirmation_unavailable"); } },
    toast: (...args) => toasts.push(args), crypto: { randomUUID: () => "test-request" },
    api: (url, request) => {
      requests.push({ url, request });
      return new Promise((resolve, reject) => { deliver = { resolve, reject }; });
    },
    normalizeAcceptanceAction: payload => payload,
    syncPreviewRuntimeFromSession() {}, renderAll() {},
  });
  const start = (type = "accept_repair") => {
    const action = submit(type);
    action.catch(() => {}); // Preserve a clean assertion failure against the old native-dialog implementation.
    return action;
  };
  const completedSession = structuredClone(state.session);
  const succeed = () => deliver.resolve({ session: { ...completedSession, revision: 5, accepted_plan_id: "child", draft: [], proposal: null }, workspace: {} });
  return { state, dialog, message, confirm, requests, toasts, start, succeed, fail: error => deliver.reject(error) };
}

test("decision waits for an in-page confirmation; Cancel and dismissal send nothing", async () => {
  const h = acceptanceHarness();
  for (const outcome of ["cancel", undefined]) {
    const action = h.start();
    assert.equal(h.dialog.open, true);
    assert.equal(h.requests.length, 0);
    assert.match(h.message.textContent, /independently evaluated repair/);
    assert.equal(h.confirm.textContent, "Accept repair");
    h.dialog.close(outcome);
    await action;
    assert.equal(h.requests.length, 0);
    assert.equal(h.state.session.accepted_plan_id, "parent");
    assert.equal(h.dialog.dataset.submitting, undefined);
  }
});

test("explicit confirmation sends one revision-bound decision and updates the accepted state", async () => {
  const h = acceptanceHarness();
  const action = h.start();
  h.dialog.close("confirm");
  await Promise.resolve();
  assert.equal(h.requests.length, 1);
  assert.equal(h.requests[0].url, "/api/sessions/session/accept");
  assert.deepEqual(h.requests[0].request.body, {
    expected_revision: 4, confirmation: "accept_evaluated_repair", idempotency_key: "accept:test-request",
  });
  h.succeed();
  await action;
  assert.equal(h.state.session.accepted_plan_id, "child");
  assert.equal(h.dialog.dataset.submitting, undefined);
});

test("repeated actions cannot open duplicate dialogs or dispatch while a decision is pending", async () => {
  const h = acceptanceHarness();
  const action = h.start();
  await h.start();
  assert.equal(h.dialog.shows, 1);
  h.dialog.close("confirm");
  await Promise.resolve();
  await h.start();
  assert.equal(h.dialog.shows, 1);
  assert.equal(h.requests.length, 1);
  h.succeed();
  await action;
});

for (const decisionType of ["accept_repair", "keep_original"]) {
  for (const [name, change] of [
    ["newer selection revision", h => { h.state.session.revision = 8; h.state.session.selected_day = 7; }],
    ["different session", h => { h.state.session = { ...h.state.session, session_id: "other-session", revision: 0 }; }],
    ["different accepted parent", h => { h.state.session.accepted_plan_id = "newer-parent"; }],
    ["rebound conversation", h => { h.state.session.conversation_id = "new-conversation"; }],
  ]) test(`late ${decisionType} response preserves ${name}`, async () => {
    const h = acceptanceHarness();
    const action = h.start(decisionType);
    h.dialog.close("confirm");
    await Promise.resolve();
    assert.equal(h.requests.length, 1);
    change(h);
    const current = structuredClone(h.state.session);
    const workspace = { newerWorkspace: true };
    h.state.workspace = workspace;
    h.succeed();
    await action;
    assert.deepEqual(h.state.session, current, "A delayed decision response must not replace newer visible state");
    assert.equal(h.state.workspace, workspace);
    assert.equal(h.dialog.dataset.submitting, undefined);
    assert.match(h.toasts.at(-1)[0], /changed.*saved decision/i);
  });
}

for (const [name, change] of [
  ["session revision", h => { h.state.session.revision += 1; }],
  ["session identity", h => { h.state.session.session_id = "other"; }],
  ["accepted parent", h => { h.state.session.accepted_plan_id = "other"; }],
  ["preview identity", h => { h.state.session.proposal.child_plan_id = "other"; h.state.acknowledgedPreviewPlanId = "other"; }],
  ["preview content", h => { h.state.session.proposal.child_plan_content_hash = "other-hash"; }],
  ["map readiness", h => { h.state.previewRuntime.status = "MAP_RENDER_FAILED"; }],
]) test(`confirmation refuses a changed ${name} before dispatch`, async () => {
  const h = acceptanceHarness();
  const action = h.start();
  change(h);
  h.dialog.close("confirm");
  await action;
  assert.equal(h.requests.length, 0);
  assert.match(h.toasts.at(-1)[0], /changed.*confirm again/i);
  assert.equal(h.dialog.dataset.submitting, undefined);
});

test("Keep original uses the same explicit confirmation boundary", async () => {
  const h = acceptanceHarness();
  const action = h.start("keep_original");
  assert.match(h.message.textContent, /immutable original/);
  assert.equal(h.confirm.textContent, "Keep original");
  assert.equal(h.requests.length, 0);
  h.dialog.close("confirm");
  await Promise.resolve();
  assert.equal(h.requests[0].url, "/api/sessions/session/keep-original");
  assert.equal(h.requests[0].request.body.confirmation, "keep_original_plan");
  h.fail(new Error("controlled_server_failure"));
  await action;
  assert.equal(h.state.session.accepted_plan_id, "parent");
  assert.equal(h.dialog.dataset.submitting, undefined);
  const retry = h.start("keep_original");
  assert.equal(h.dialog.returnValue, "cancel");
  h.dialog.close();
  await retry;
  assert.equal(h.requests.length, 1);
});

test("boot restores the selected child stop inspector before the first render", async () => {
  const state = { route: "/app/itinerary", interestRegions: {}, mapInteraction: { selectionKind: null, selectedStopPlanId: null } };
  const selected = { id: "pfeiffer", plan_id: "child", day: 5 };
  let firstRender = null;
  let startupError = null;
  const boot = loadFunction(sourceSection(appSource, "async function boot()", "\nasync function refreshMapRuntime()"), "boot", {
    state,
    api: async (path) => path === "/api/health"
      ? { schema_version: "product-health-v2", product_id: "itinerary-repair-copilot", core_ready: true }
      : { schema_version: "product-map-configuration-v2" },
    restoreInterestPreferences: () => ({}), workspaceStorage: {}, interestPreferencesKey: () => "interest",
    restorePendingMutationInput() {},
    restoreInterestPreferences, workspaceStorage: { getItem: () => null },
    interestPreferencesKey: () => `itinerary-repair-copilot.interest.v1:${state.session.trip_id}`,
    refreshMapRuntime: async () => {},
    mutationRecovery: { restore: async () => null, pending: null },
    restoreOrCreateSession: async () => ({ workspace: {}, registry: {}, session: { trip_id: "trip", selected_stop_id: "pfeiffer", selected_day: 5 } }),
    syncPreviewRuntimeFromSession() {},
    loadDraftImpactPreview: async () => {},
    bindEvents() {},
    applyRuntimeAvailability() {},
    $: () => ({}),
    findSelectedStop: () => state.session?.selected_stop_id === selected.id ? selected : null,
    requestAnimationFrame: (callback) => callback(),
    renderAll: () => { firstRender = structuredClone(state.mapInteraction); },
    copilot: { restore: async () => {} },
    renderStartupFailure: (error) => { startupError = error; },
  });
  await boot();
  assert.equal(startupError, null);
  assert.deepEqual(firstRender, { selectionKind: "stop", selectedStopPlanId: "child" });
});

function renderStatusCallback(harness, displayed, options = {}) {
  const renderSource = sourceSection(appSource, "function renderMap()", "\nfunction mapAttribution(");
  const callback = renderSource.match(/onStatus: ([^\r\n]+),\r?\n  \}\);/);
  assert.ok(callback, "the actual workspace render must provide its status callback");
  const binding = sourceSection(renderSource, "  let mapAcknowledgementTimer", "  renderGeographicMap({");
  return loadFunction(`${binding}\nconst callback = ${callback[1]};`, "callback", {
    displayed, updateGeographicMapStatus: harness.updateGeographicMapStatus,
    container: { isConnected: true }, proposalEligible: true, setTimeout: () => 1, clearTimeout() {},
    ...options,
  });
}

test("a silent current map times out and only a later exact acknowledgement restores Accept", () => {
  const h = lifecycleHarness();
  let expire;
  const callback = renderStatusCallback(h, { plan_id: "child", content_hash: "child-hash" }, {
    setTimeout(fn) { expire = fn; return 1; },
  });
  callback({ state: "loading", code: "map_render_revalidation_pending" });
  assert.equal(h.stage.dataset.previewState, "PREVIEW_DATA_READY");
  assert.equal(h.acceptControl.disabled, true);
  expire();
  assert.equal(h.element.dataset.mapStatusCode, "map_acknowledgement_timeout");
  assert.equal(h.recovery.hidden, false);
  assert.equal(h.acceptControl.disabled, true);
  callback({ state: "ready", activePlanId: "child", activePlanContentHash: "child-hash",
    activeGeometryHash: "a".repeat(64), activeMarkerIds: ["pfeiffer"] });
  assert.equal(h.acceptControl.disabled, false);
});

test("old-parent callbacks cannot fail a pending child or withdraw its later acknowledgement", () => {
  for (const parent of [
    { plan_id: "parent", content_hash: "parent-hash" },
    { plan_id: "child", content_hash: "previous-child-hash" },
  ]) {
    const h = lifecycleHarness();
    const oldCallback = renderStatusCallback(h, parent);
    const oldReady = { state: "ready", activePlanId: parent.plan_id,
      activePlanContentHash: parent.content_hash, activeGeometryHash: "b".repeat(64), activeMarkerIds: ["old-stop"] };
    oldCallback(oldReady);
    assert.equal(h.state.previewRuntime.status, "PREVIEW_DATA_READY");
    assert.equal(h.state.acknowledgedPreviewPlanId, null);
    assert.equal(h.previewCanBeAccepted(), false);
    h.ready();
    assert.equal(h.previewCanBeAccepted(), true);
    for (const status of [oldReady, { state: "loading" }, { state: "failed" }]) {
      oldCallback(status);
      assert.equal(h.state.previewRuntime.status, "PREVIEW_RENDERED");
      assert.equal(h.state.acknowledgedPreviewPlanId, "child");
      assert.equal(h.stage.dataset.renderedMapPlanId, "child");
      assert.equal(h.previewCanBeAccepted(), true);
    }
  }
});

test("current-render wrong identity, hash or marker payload still fails closed", () => {
  for (const invalid of [
    { activePlanId: "parent" }, { activePlanContentHash: "wrong-hash" }, { activeMarkerIds: ["old-stop"] },
  ]) {
    const h = lifecycleHarness();
    h.ready();
    renderStatusCallback(h, { plan_id: "child", content_hash: "child-hash" })({
      state: "ready", activePlanId: "child", activePlanContentHash: "child-hash",
      activeGeometryHash: "a".repeat(64), activeMarkerIds: ["pfeiffer"], ...invalid,
    });
    assert.equal(h.state.previewRuntime.status, "MAP_IDENTITY_FAILED");
    assert.equal(h.state.acknowledgedPreviewPlanId, null);
    assert.equal(h.stage.dataset.renderedMapPlanId, undefined);
    assert.equal(h.previewCanBeAccepted(), false);
  }
});

test("current-render loading and failure still withdraw acceptance until a fresh acknowledgement", () => {
  for (const [state, expected] of [["loading", "PREVIEW_DATA_READY"], ["failed", "MAP_RENDER_FAILED"]]) {
    const h = lifecycleHarness();
    h.ready();
    renderStatusCallback(h, { plan_id: "child", content_hash: "child-hash" })({ state });
    assert.equal(h.state.previewRuntime.status, expected);
    assert.equal(h.state.acknowledgedPreviewPlanId, null);
    assert.equal(h.previewCanBeAccepted(), false);
    h.ready();
    assert.equal(h.previewCanBeAccepted(), true);
  }
});
