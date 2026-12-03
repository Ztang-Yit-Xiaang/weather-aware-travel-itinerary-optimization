import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import test from "node:test";
import { createMutationRecovery } from "../../src/itinerary_system/product_app/static/js/mutation-recovery.js";

// Component-level adversarial tests reuse an actual backend response; the
// separate browser journey exercises the real HTTP/optimizer/rendering path.
assert.ok(process.env.R19_PREVIEW_IO, "R19_PREVIEW_IO must name a recorded real preview JSON");
const capture = JSON.parse(readFileSync(process.env.R19_PREVIEW_IO, "utf8"));
const actual = capture.first || capture.preview || capture;
assert.equal(actual.proposal.state, "eligible");
assert.ok(process.env.RUNTIME_PREVIEW_WORKSPACE_IO, "RUNTIME_PREVIEW_WORKSPACE_IO must identify the matching captured parent workspace");
const workspaceHttp = JSON.parse(readFileSync(process.env.RUNTIME_PREVIEW_WORKSPACE_IO, "utf8"));
assert.equal(workspaceHttp.response_status_code, 200);
for (const kind of ["request", "response"]) {
  assert.equal(createHash("sha256").update(workspaceHttp[`${kind}_body_utf8`]).digest("hex"), workspaceHttp[`${kind}_body_sha256`], `Workspace exact ${kind} bytes`);
}
const workspace = JSON.parse(workspaceHttp.response_body_utf8);
assert.equal(workspace.session.session_id, actual.session.session_id);
assert.equal(workspace.session.accepted_plan_id, actual.session.accepted_plan_id);
assert.equal(workspace.workspace.geography.plans.find(plan => plan.plan_id === actual.session.accepted_plan_id)?.content_hash,
  actual.proposal.parent_plan_content_hash, "Captured workspace binds the exact accepted parent");
const source = readFileSync(new URL("../../src/itinerary_system/product_app/static/js/app.js", import.meta.url), "utf8");
const contract = source.slice(source.indexOf("const TYPED_EDIT_OPERATIONS"), source.indexOf("function safeExternalLink"));
const apiCode = source.slice(source.indexOf("function isBuildMismatch("), source.indexOf("function copilotStreamError("));
const helper = source.slice(source.indexOf("function previewExpectedContext("), source.indexOf("async function addDraft("));
const create = new Function("state", "fetch", "renderAll", "copilot", "apiErrorMessage", "announceWorkspaceChange",
  `const mutationRecovery = {submit: (action, body) => api(\`/api/sessions/\${state.session.session_id}/draft/\${action}\`, {method:"POST", body, pendingMutation:true})};\n${contract}\n${apiCode}\n${helper}\nreturn { submitDraftMutation, previewExpectedContext, previewRequestIsCurrent };`);
const routeNormalizer = new Function(`${contract}; return normalizeRouteValidation;`)();
const canonicalRequest = new Function(`${contract}; return canonicalJson;`)();
const requestFingerprint = (action, payload) => createHash("sha256").update(canonicalRequest({ action, payload })).digest("hex");
// Exercise the real durable journal and the app's actual onChange binding.
// Only storage, HTTP and DOM rendering are in-memory boundaries here.
const recoveryBinding = source.slice(source.indexOf("const mutationRecovery = createMutationRecovery("),
  source.indexOf("function savePendingMutationInput("));
const createIntegrated = new Function("state", "fetch", "renderAll", "copilot", "apiErrorMessage", "announceWorkspaceChange",
  "createMutationRecovery", "workspaceStorage", "PENDING_MUTATION_KEY", "savePendingMutationInput", "$",
  `${recoveryBinding}\n${contract}\n${apiCode}\n${helper}\nreturn { submitDraftMutation, previewExpectedContext, previewRequestIsCurrent, mutationRecovery };`);


test("frozen additive route identity binds matrix and composite bundle to the same descriptor hash", () => {
  const route = structuredClone(actual.proposal.route_validation);
  const prefix = route.source_content_sha256.slice(0, 16);
  route.matrix_id = `route_matrix_delta_${prefix}`;
  route.source_bundle_id = `route_bundle_composite_${prefix}`;
  assert.deepEqual(routeNormalizer(route), route);
});

for (const [name, mutate] of [
  ["mixed original and composite identifiers", route => { route.matrix_id = "route_matrix_" + route.source_content_sha256.slice(0, 16); }],
  ["matrix descriptor mismatch", route => { route.matrix_id = "route_matrix_delta_1111111111111111"; }],
  ["bundle descriptor mismatch", route => { route.source_bundle_id = "route_bundle_composite_1111111111111111"; }],
  ["descriptor content hash mismatch", route => { route.source_content_sha256 = "0".repeat(64); }],
  ["invented evidence prefix", route => { route.matrix_id = "route_matrix_dynamic_" + route.source_content_sha256.slice(0, 16); }],
]) {
  test(`composite route evidence rejects ${name}`, () => {
    const route = structuredClone(actual.proposal.route_validation);
    const prefix = route.source_content_sha256.slice(0, 16);
    route.matrix_id = `route_matrix_delta_${prefix}`;
    route.source_bundle_id = `route_bundle_composite_${prefix}`;
    mutate(route);
    assert.equal(routeNormalizer(route), null);
  });
}

function setup({ status = 409, code = "stale_session_revision", mutate = () => {}, phase = "PREVIEW_RUNNING", retryStatus = 200, onGet = () => {}, integrated = false, mutateReceipt = () => {}, failRetryStorage = false } = {}) {
  const before = structuredClone(actual.session);
  before.revision = actual.proposal.expected_revision;
  before.proposal = null;
  const state = {
    session: before, token: "unit-only-not-a-secret", clientBuildId: "build_unit_fixture", workspace: structuredClone(workspace.workspace),
    typedImpact: { response: { parent_plan_content_hash: actual.proposal.parent_plan_content_hash } },
    previewRuntime: { epoch: 8, status: phase, requestId: null },
  };
  const current = structuredClone(actual);
  mutate(current);
  const calls = [], renders = [], values = new Map();
  const storage = { getItem: key => values.get(key) || null,
    setItem: (key, value) => { if (failRetryStorage && calls.some(row => row.method === "GET")) throw new Error("Storage unavailable"); values.set(key, value); },
    removeItem: key => values.delete(key) };
  let posts = 0, recoveryReads = null, retryProof = null;
  const after = { session: { ...structuredClone(current.session), revision: current.session.revision + 1, draft: [], proposal: null } };
  const fetch = async (path, options) => {
    calls.push({ path, method: options.method, body: options.body ? JSON.parse(options.body) : null });
    if (options.method === "GET") {
      if (recoveryReads) return new Response(JSON.stringify(recoveryReads(path)), { status: 200, headers: { "Content-Type": "application/json" } });
      onGet(state);
      return new Response(JSON.stringify({ session: current.session }), { status: 200, headers: { "Content-Type": "application/json" } });
    }
    if (integrated) assert.ok(values.get("pending"), "Journal is durable before every dispatch");
    posts += 1;
    const httpStatus = posts === 1 ? status : retryStatus;
    const request = JSON.parse(options.body);
    const success = integrated ? { ...after, mutation_receipt: {
      mutation_id: request.mutation_id, action: path.split("/").at(-1), request_sha256: requestFingerprint(path.split("/").at(-1), request),
      expected_revision: request.expected_revision, committed_revision: request.expected_revision + 1,
    } } : after;
    if (integrated) {
      mutateReceipt(success.mutation_receipt);
      if (posts === 2) retryProof = structuredClone(success);
    }
    return new Response(JSON.stringify(httpStatus === 200 ? success : { detail: code }), {
      status: httpStatus, headers: { "Content-Type": "application/json" },
    });
  };
  const renderAll = () => renders.push({ epoch: state.previewRuntime.epoch, revision: state.session.revision,
    proposal: state.session.proposal, ...state.mutationRecovery });
  const args = [state, fetch, renderAll, { previewStateChanged() {} }, code => code, () => {}];
  const controller = integrated ? createIntegrated(...args, createMutationRecovery, storage, "pending", () => {}, () => ({ hidden: false }))
    : create(...args);
  return { state, calls, after, renders, values,
    serveRecovery: reader => { recoveryReads = reader; }, get retryProof() { return retryProof; }, ...controller };
}

test("completed exact preview permits only one unchanged draft retry and never installs old proposal", async () => {
  const h = setup();
  const before = structuredClone(h.state.session);
  const expected = h.previewExpectedContext();
  const originalEpoch = h.state.previewRuntime.epoch;
  assert.deepEqual(await h.submitDraftMutation("undo"), h.after);
  assert.deepEqual(h.state.session, { ...before, revision: before.revision + 1 });
  assert.equal(h.previewRequestIsCurrent(originalEpoch, expected), false);
  assert.deepEqual(h.calls.map(row => row.method), ["POST", "GET", "POST"]);
  assert.equal(h.calls[0].body.expected_revision + 1, h.calls[2].body.expected_revision);
  assert.equal(h.calls[0].path, h.calls[2].path);
});

test("add retry preserves exact operation semantics", async () => {
  const h = setup();
  const body = { type: "replace_nearby", target: "bixby_creek_bridge_viewpoint", parameters: { candidate_id: "point_lobos_state_natural_reserve" }, source: "map" };
  await h.submitDraftMutation("operations", body);
  const first = { ...h.calls[0].body };
  const retry = { ...h.calls[2].body };
  delete first.expected_revision;
  delete retry.expected_revision;
  assert.deepEqual(first, body);
  assert.deepEqual(retry, body);
});

for (const [name, mutate] of [
  ["different draft", value => { value.session.draft = []; }],
  ["different accepted plan", value => { value.session.accepted_plan_id = "plan_1111111111111111"; }],
  ["different session", value => { value.session.session_id += "x"; }],
  ["different conversation", value => { value.session.conversation_id += "x"; }],
  ["permission change", value => { value.session.permission_decisions = [{ permission: "changed" }]; }],
  ["two intervening revisions", value => { value.session.revision += 1; }],
  ["no evaluated proposal", value => { value.session.proposal = null; }],
  ["wrong proposal hash", value => { value.session.proposal.child_plan_content_hash = "1111111111111111"; }],
  ["wrong evaluation hash", value => { value.session.proposal.runtime_execution.evaluation_certificate.plan_content_hash = "1111111111111111"; }],
]) {
  test(`does not rebase ${name}`, async () => {
    const h = setup({ mutate });
    await assert.rejects(h.submitDraftMutation("undo"));
    assert.deepEqual(h.calls.map(row => row.method), ["POST", "GET"]);
    assert.equal(h.state.session.proposal, null);
    assert.equal(h.state.previewRuntime.status, "PARENT_RENDERED");
  });
}

test("does not retry if a newer UI action starts during reconciliation", async () => {
  const h = setup({ onGet: state => { state.previewRuntime.epoch += 1; } });
  await assert.rejects(h.submitDraftMutation("undo"));
  assert.equal(h.calls.length, 2);
});

for (const options of [{ status: 503 }, { code: "other_conflict" }, { phase: "PARENT_RENDERED" }]) {
  test(`does not retry unrelated failure ${JSON.stringify(options)}`, async () => {
    const h = setup(options);
    await assert.rejects(h.submitDraftMutation("undo"), error => error.status === (options.status || 409));
    assert.equal(h.calls.length, 1);
  });
}

test("a second revision conflict is returned without a retry loop", async () => {
  const h = setup({ retryStatus: 409 });
  await assert.rejects(h.submitDraftMutation("undo"));
  assert.equal(h.calls.length, 3);
});

test("normal draft success does not perform a reconciliation read", async () => {
  const h = setup({ status: 200 });
  assert.deepEqual(await h.submitDraftMutation("undo"), h.after);
  assert.equal(h.calls.length, 1);
});

test("this helper cannot dispatch preview, acceptance, or billed conversation retries", async () => {
  for (const action of ["preview", "accept", "copilot/messages"]) {
    const h = setup();
    await assert.rejects(h.submitDraftMutation(action), /unsupported_draft_mutation/);
    assert.equal(h.calls.length, 0);
  }
});

for (const action of ["undo", "operations"]) {
  test(`real journal: completed preview reconciles ${action} without installing its child`, async () => {
    const h = setup({ integrated: true });
    const before = structuredClone(h.state.session), expected = h.previewExpectedContext();
    const body = action === "undo" ? {} : { type: "replace_nearby", target: "bixby_creek_bridge_viewpoint",
      parameters: { candidate_id: "point_lobos_state_natural_reserve" }, source: "map" };
    const result = await h.submitDraftMutation(action, body);
    assert.deepEqual(result.session, h.after.session);
    assert.equal(result.recovery_outcome, "applied");
    assert.equal(result.mutation_receipt.request_sha256, requestFingerprint(action, h.calls[2].body));
    assert.equal(result.mutation_receipt.mutation_id, h.calls[2].body.mutation_id);
    assert.deepEqual(h.calls.map(row => row.method), ["POST", "GET", "POST"]);
    assert.equal(h.calls[0].body.expected_revision, before.revision);
    assert.equal(h.calls[2].body.expected_revision, before.revision + 1);
    assert.equal(h.calls[0].path, h.calls[2].path);
    const semantics = request => { const { expected_revision, mutation_id, ...edit } = request; return edit; };
    assert.deepEqual(semantics(h.calls[0].body), body);
    assert.deepEqual(semantics(h.calls[2].body), body);
    assert.notEqual(h.calls[0].body.mutation_id, h.calls[2].body.mutation_id);
    assert.deepEqual(h.state.session, { ...before, revision: before.revision + 1 });
    assert.ok(h.renders.length >= 6, "Real onChange renders both journal lifecycles");
    assert.ok(h.renders.every(row => row.epoch === 9 && row.proposal === null));
    assert.ok(h.renders.some(row => row.blocked) && h.renders.some(row => row.blocked === false));
    assert.equal(h.previewRequestIsCurrent(8, expected), false, "Held older preview stays invalidated");
    assert.equal(h.mutationRecovery.pending, null);
    assert.equal(h.values.size, 0);
  });
}

for (const [name, mutate] of [
  ["different draft", value => { value.session.draft = []; }],
  ["different accepted plan", value => { value.session.accepted_plan_id = "plan_1111111111111111"; }],
  ["two revisions", value => { value.session.revision += 1; }],
  ["invalid certificate", value => { value.session.proposal.runtime_execution.evaluation_certificate.plan_content_hash = "1111111111111111"; }],
]) {
  test(`real journal refuses to rebase ${name}`, async () => {
    const h = setup({ integrated: true, mutate });
    const before = structuredClone(h.state.session);
    await assert.rejects(h.submitDraftMutation("undo"), error => error.code === "stale_session_revision");
    assert.deepEqual(h.calls.map(row => row.method), ["POST", "GET"]);
    assert.deepEqual(h.state.session, before);
    assert.equal(h.mutationRecovery.pending, null);
    assert.equal(h.values.size, 0);
  });
}

test("real journal preserves the newer UI epoch during workspace reconciliation", async () => {
  const h = setup({ integrated: true, onGet: state => { state.previewRuntime.epoch += 1; } });
  const before = structuredClone(h.state.session);
  await assert.rejects(h.submitDraftMutation("undo"));
  assert.deepEqual(h.calls.map(row => row.method), ["POST", "GET"]);
  assert.deepEqual(h.state.session, before);
  assert.equal(h.state.previewRuntime.epoch, 10);
  assert.equal(h.mutationRecovery.pending, null);
});

for (const retryStatus of [409, 503]) {
  test(`real journal retains strict recovery after retry status ${retryStatus}`, async () => {
    const h = setup({ integrated: true, retryStatus });
    const revision = h.state.session.revision;
    await assert.rejects(h.submitDraftMutation("undo"), error => error.status === retryStatus);
    assert.deepEqual(h.calls.map(row => row.method), ["POST", "GET", "POST"]);
    assert.equal(h.state.session.revision, revision + 1);
    assert.equal(h.state.session.proposal, null);
    assert.equal(h.state.previewRuntime.status, "PARENT_RENDERED");
    assert.equal(Boolean(h.mutationRecovery.pending), retryStatus === 503);
    assert.equal(h.values.size, retryStatus === 503 ? 1 : 0);
  });
}

for (const [name, mutateReceipt] of [
  ["wrong action", receipt => { receipt.action = "selection"; }],
  ["wrong mutation ID", receipt => { receipt.mutation_id = "mutation_" + "0".repeat(32); }],
  ["wrong committed revision", receipt => { receipt.committed_revision += 1; }],
]) {
  test(`real journal does not accept ${name} after guarded preview reconciliation`, async () => {
    const h = setup({ integrated: true, mutateReceipt });
    const revision = h.state.session.revision;
    await assert.rejects(h.submitDraftMutation("undo"), error => error.code === "invalid_mutation_receipt");
    assert.deepEqual(h.calls.map(row => row.method), ["POST", "GET", "POST"]);
    assert.equal(h.state.session.revision, revision + 1, "Never roll back the independently verified server revision");
    assert.equal(h.state.session.proposal, null);
    assert.equal(h.mutationRecovery.pending.expected_revision, revision + 1);
    assert.equal(h.mutationRecovery.blocked, true);
    assert.equal(h.values.size, 1);
  });
}

for (const outcome of ["applied", "unseen_same_revision", "unseen_later_revision"]) {
  test(`real journal reconciles an uncertain guarded retry: ${outcome}`, async () => {
    const h = setup({ integrated: true, retryStatus: 503 });
    const before = structuredClone(h.state.session);
    await assert.rejects(h.submitDraftMutation("undo"), error => error.status === 503);
    const pending = h.mutationRecovery.pending, saved = h.values.get("pending");
    assert.equal(pending.expected_revision, before.revision + 1);
    await assert.rejects(h.submitDraftMutation("undo"), error => error.code === "mutation_outcome_uncertain");
    assert.equal(h.calls.length, 3, "Uncertain retry cannot dispatch a fresh action");
    const session = outcome === "unseen_same_revision" ? { ...structuredClone(before), revision: pending.expected_revision }
      : structuredClone(h.after.session);
    h.serveRecovery(path => path.includes("/mutations/") ? {
      schema_version: "product-mutation-status-v1", state: outcome === "applied" ? "applied" : "unseen",
      mutation_id: pending.mutation_id, mutation_receipt: outcome === "applied" ? h.retryProof.mutation_receipt : null,
      result: outcome === "applied" ? h.retryProof : null,
    } : { session, workspace: structuredClone(workspace.workspace), registry: structuredClone(workspace.registry) });
    if (outcome === "unseen_same_revision") {
      await assert.rejects(h.mutationRecovery.check(), error => error.code === "mutation_outcome_uncertain");
      assert.equal(h.values.get("pending"), saved);
      assert.equal(h.mutationRecovery.blocked, true);
    } else {
      const result = await h.mutationRecovery.check();
      assert.equal(result.recovery_outcome, outcome === "applied" ? "applied" : "not_applied");
      assert.deepEqual(result.session, session);
      assert.equal(h.mutationRecovery.pending, null);
      assert.equal(h.values.size, 0);
    }
    assert.deepEqual(h.state.session, { ...before, revision: before.revision + 1 });
    assert.equal(h.calls.filter(row => row.method === "POST").length, 2, "Status reconciliation sends no new edit");
    if (outcome === "applied") assert.equal(h.retryProof.mutation_receipt.request_sha256, requestFingerprint("undo", h.calls[2].body));
  });
}

test("validated revision survives journal storage failure before retry dispatch", async () => {
  const h = setup({ integrated: true, failRetryStorage: true });
  const before = structuredClone(h.state.session);
  await assert.rejects(h.submitDraftMutation("undo"), error => error.code === "mutation_journal_unavailable");
  assert.deepEqual(h.calls.map(row => row.method), ["POST", "GET"]);
  assert.deepEqual(h.state.session, { ...before, revision: before.revision + 1 });
  assert.equal(h.mutationRecovery.pending, null);
  assert.equal(h.mutationRecovery.blocked, false);
  assert.equal(h.values.size, 0);
});
