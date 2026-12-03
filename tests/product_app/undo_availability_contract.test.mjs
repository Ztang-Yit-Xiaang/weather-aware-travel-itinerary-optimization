import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import {fileURLToPath, pathToFileURL} from "node:url";

const root = process.argv[3] || path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const source = fs.readFileSync(process.argv[2] || path.join(root, "src/itinerary_system/product_app/static/js/app.js"), "utf8");
const {createMutationRecovery} = await import(pathToFileURL(path.join(root, "src/itinerary_system/product_app/static/js/mutation-recovery.js")));
const keep = {operation_id: "keep_fixture", type: "keep_stop", target: "golden_gate_bridge", parameters: {}, source: "map"};
const replace = {operation_id: "replace_fixture", type: "replace_nearby", target: "bixby_creek_bridge_viewpoint",
  parameters: {candidate_id: "pfeiffer_big_sur_state_park"}, source: "map"};
const receipt = {before_session: {session_id: "session_fixture", trip_id: "trip_fixture", run_id: "run_fixture",
  accepted_plan_id: "parent_fixture", revision: 11, selected_day: 5, selected_stop_id: "pfeiffer_big_sur_state_park",
  selected_segment_id: null, draft: [keep, replace], proposal: {state: "eligible"}}};
const committed = {session: {...structuredClone(receipt.before_session), revision: 12,
  selected_stop_id: null, draft: [keep], proposal: null}, undone: replace};
const flush = async () => {for (let i = 0; i < 40; i++) await Promise.resolve();};
const deferred = () => {let resolve; const promise = new Promise(yes => {resolve = yes;}); return {promise, resolve};};
function section(start, end) {
  const first = source.indexOf(start), last = source.indexOf(end, first + start.length);
  assert.ok(first >= 0 && last > first, start);
  return source.slice(first, last);
}
const canonical = value => Array.isArray(value) ? value.map(canonical) : value && typeof value === "object"
  ? Object.fromEntries(Object.keys(value).sort().map(key => [key, canonical(value[key])])) : value;

function harness({uncertain = false, rejection = null, locks = {}} = {}) {
  const state = {session: structuredClone(receipt.before_session), undoPending: false,
    ...locks, mapInteraction: {}, typedImpact: {}, previewRuntime: {epoch: 1, status: "PREVIEW_RENDERED"}};
  const values = new Map(), calls = [], views = [], held = deferred(), controls = {}, dialog = {open: true};
  let functions, impactCount = 0, journal;
  const template = id => {
    const expression = new RegExp('<button[^>]*id="' + id + '"[^>]*>[^<]*</button>');
    const match = source.match(expression);
    assert.ok(match, id);
    return new Function("state", "draftCount", "return `" + match[0] + "`;")(state, state.session.draft.length);
  };
  const modalStatement = source.match(/\$\("#draft-undo"\)\.disabled = [^;]+;/)[0];
  const refreshMapEditDialog = () => {
    controls["#draft-undo"] ||= {};
    new Function("state", "$", modalStatement)(state, key => controls[key]);
    if (journal?.blocked) controls["#draft-undo"].disabled = true;
  };
  const renderAll = () => {
    for (const id of ["inline-undo", "context-undo"]) controls["#" + id] = {disabled: /\sdisabled(?:[\s>])/.test(template(id))};
    if (journal?.blocked) for (const control of Object.values(controls)) control.disabled = true;
    views.push({pending: state.undoPending, draft: state.session.draft.length,
      disabled: controls["#inline-undo"].disabled});
  };
  journal = createMutationRecovery({key: "pending", getSession: () => state.session,
    storage: {getItem: key => values.get(key) || null, setItem: (key, value) => values.set(key, value), removeItem: key => values.delete(key)},
    onChange: recovery => {
      state.mutationRecovery = recovery;
      if (rejection) renderAll();
      if (recovery.blocked) for (const control of Object.values(controls)) control.disabled = true;
    },
    api: async (url, options) => {
      assert.ok(url.endsWith("/draft/undo")); calls.push(structuredClone(options.body));
      if (uncertain) throw Object.assign(new Error("uncertain transport"), {status: 503, code: "other_unavailable"});
      if (rejection) throw Object.assign(new Error("rejected transaction"), rejection);
      const session = calls.length === 1 ? structuredClone(committed.session) : {...structuredClone(committed.session), revision: 13, draft: []};
      assert.equal(session.revision, options.body.expected_revision + 1);
      return {session, undone: structuredClone(calls.length === 1 ? committed.undone : receipt.before_session.draft[0]), mutation_receipt: {
        mutation_id: options.body.mutation_id, action: "undo", expected_revision: options.body.expected_revision,
        committed_revision: session.revision, request_sha256: createHash("sha256").update(JSON.stringify(canonical({action: "undo", payload: options.body}))).digest("hex"),
      }};
    },
  });
  const dependencies = {state, pendingSelection: null, copilot: {update: () => {}},
    submitDraftMutation: action => journal.submit(action, {expected_revision: state.session.revision}),
    installDraftMutationSession: session => {state.session = session;}, syncPreviewRuntimeFromSession: () => {},
    resetPoiDiscovery: () => {}, selectedDraftWaypoint: () => null,
    loadDraftImpactPreview: async () => {
      const request = {revision: state.session.revision}; state.typedImpact.request = request;
      if (++impactCount === 1) await held.promise;
    },
    draftImpactRequestIsCurrent: request => request === state.typedImpact.request && request.revision === state.session.revision,
    renderAll, refreshMapEditDialog, $: key => key === "#map-edit-dialog" ? dialog : controls[key],
    toast: () => {}, refreshStaleWorkspace: error => {
      assert.equal(rejection?.code, "stale_session_revision");
      assert.equal(error.status, 409);
      state.session = {...state.session, revision: state.session.revision + 1};
      renderAll(); refreshMapEditDialog();
      return true;
    },
  };
  functions = new Function(...Object.keys(dependencies), section("async function undoDraft()", "async function previewDraft(") + ";return {undoDraft};")(...Object.values(dependencies));
  renderAll(); refreshMapEditDialog();
  return {state, calls, views, controls, journal, held, functions, values, renderAll};
}

for (const impact of ["success", "failed", "superseded"]) {
  test(`two-operation Undo exposes truthful busy controls through ${impact} impact`, async () => {
    const h = harness(), first = h.functions.undoDraft(); await flush();
    assert.equal(h.state.session.revision, 12);
    assert.equal(h.state.session.draft.length, 1);
    assert.equal(h.journal.blocked, false, "The actual valid keyed receipt has cleared the real journal");
    assert.equal(h.state.undoPending, true);
    for (const id of ["#inline-undo", "#context-undo", "#draft-undo"]) {
      assert.equal(h.controls[id].disabled, true, `${id} must not advertise a click the handler would discard`);
    }
    await h.functions.undoDraft(); assert.equal(h.calls.length, 1, "The duplicate guard remains intact");
    if (impact === "superseded") h.state.typedImpact.request = {revision: 12, newer: true};
    h.held.resolve(impact === "failed" ? null : {}); await first;
    assert.equal(h.state.undoPending, false);
    for (const id of ["#inline-undo", "#context-undo", "#draft-undo"]) assert.equal(h.controls[id].disabled, false, id);
    await h.functions.undoDraft();
    assert.equal(h.calls.length, 2);
    assert.equal(h.calls[1].expected_revision, 12);
    assert.notEqual(h.calls[0].mutation_id, h.calls[1].mutation_id);
    assert.equal(h.state.session.revision, 13); assert.equal(h.state.session.draft.length, 0);
    for (const id of ["#inline-undo", "#context-undo", "#draft-undo"]) assert.equal(h.controls[id].disabled, true, id);
  });
}

test("final rendering must not unlock an uncertain durable journal", async () => {
  const h = harness({uncertain: true}); await h.functions.undoDraft();
  assert.equal(h.journal.blocked, true); assert.equal(h.values.size, 1);
  assert.equal(h.state.session.revision, 11); assert.equal(h.calls.length, 1);
  for (const id of ["#inline-undo", "#context-undo", "#draft-undo"]) assert.equal(h.controls[id].disabled, true, id);
  await h.functions.undoDraft(); assert.equal(h.calls.length, 1);
});

for (const code of ["stale_session_revision", "mutation_receipt_limit_reached", "mutation_workspace_changed"]) {
  test(`definitive ${code} restores Undo availability without installing the rejected mutation`, async () => {
    const h = harness({rejection: {status: 409, code}});
    await h.functions.undoDraft();
    assert.equal(h.state.undoPending, false);
    assert.equal(h.journal.blocked, false);
    assert.equal(h.calls.length, 1);
    assert.equal(h.state.session.draft.length, 2);
    assert.equal(h.state.session.revision, code === "stale_session_revision" ? 12 : 11);
    assert.equal(h.views.at(-1).pending, true, "The journal/refresh last rendered while the handler was busy");
    for (const id of ["#inline-undo", "#context-undo", "#draft-undo"]) assert.equal(h.controls[id].disabled, false, id);
  });
}
for (const locks of [{buildRecovery: "product_server_build_changed"}, {workspaceConflict: {refreshing: true}}, {workspaceSyncPending: true}]) {
  test(`rejected Undo preserves the current ${Object.keys(locks)[0]} safety lock`, async () => {
    const h = harness({rejection: {status: 503, code: "product_server_build_changed"}, locks});
    await h.functions.undoDraft();
    assert.equal(h.state.undoPending, false);
    assert.equal(h.journal.blocked, false);
    assert.equal(h.state.session.draft.length, 2);
    assert.equal(h.state.session.revision, 11);
    for (const id of ["#inline-undo", "#context-undo", "#draft-undo"]) assert.equal(h.controls[id].disabled, true, id);
  });
}
