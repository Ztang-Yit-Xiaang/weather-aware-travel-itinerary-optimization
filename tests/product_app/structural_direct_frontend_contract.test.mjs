// The frontend accepts an evaluated preview that combines lock, cross-day move or removal with
// direct edits, and rejects one whose child does not match the draft. Captured by
// test_structural_direct_frontend_contract.py; skipped when run without that capture.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const contractPath = process.env.ACTUAL_STRUCTURAL_DIRECT_CONTRACT_PATH;
if (!contractPath) {
  console.log("structural direct frontend contract skipped: no capture");
  process.exit(0);
}
const cases = JSON.parse(fs.readFileSync(contractPath, "utf8"));
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const source = fs.readFileSync(path.join(root, "src", "itinerary_system", "product_app", "static", "js", "app.js"), "utf8");
const contractCode = source.slice(source.indexOf("const TYPED_EDIT_OPERATIONS"), source.indexOf("function safeExternalLink"));

function load(capture) {
  return new Function("state", `${contractCode}\nreturn {normalizeEvaluatedPreviewResponse};`)({
    workspace: capture.workspace,
    session: capture.session,
  });
}

function expectedFor(capture) {
  const session = capture.session;
  return {
    session_id: session.session_id, trip_id: session.trip_id, run_id: session.run_id,
    revision: session.revision, accepted_plan_id: session.accepted_plan_id,
    parent_plan_content_hash: capture.preview.proposal.parent_plan_content_hash,
    draft: structuredClone(session.draft), permission_decisions: structuredClone(session.permission_decisions),
    conversation_id: session.conversation_id,
  };
}

for (const [name, capture] of Object.entries(cases)) {
  const { normalizeEvaluatedPreviewResponse } = load(capture);
  assert.ok(await normalizeEvaluatedPreviewResponse(structuredClone(capture.preview), expectedFor(capture)), name);
}

// A child whose moved stop is not where the order row put it is not shown as evaluated.
const ordered = cases["move and order"];
const forged = structuredClone(ordered.preview);
const day = forged.proposal.runtime_execution.child_plan.ordered_days.find(row => row.day === 6);
day.stop_ids.reverse();
assert.equal(await load(ordered).normalizeEvaluatedPreviewResponse(forged, expectedFor(ordered)), null);

console.log("structural direct frontend contract passed");
