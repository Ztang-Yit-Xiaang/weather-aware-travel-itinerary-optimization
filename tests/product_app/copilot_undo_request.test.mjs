import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import { isUndoRequest } from '../../src/itinerary_system/product_app/static/js/copilot.js';

test('a message that is only an undo request is handled on the page', () => {
  for (const message of ['undo that', 'Undo that.', 'undo', 'please undo', 'undo the last change',
    'undo my last change', 'revert it', 'cancel that', 'take back the last edit', '撤销',
    '撤销刚才的修改', '取消刚才的修改', '撤回上一步']) {
    assert.equal(isUndoRequest(message), true, message);
  }
});

test('an undo inside a larger request, or another request, goes to the Copilot', () => {
  for (const message of ['undo that and move Stearns Wharf to day 3', 'cancel the trip',
    'Move Stearns Wharf to day 7.', 'can I undo changes later?', 'cancel my hotel booking', '取消',
    '取消第五天的行程', '']) {
    assert.equal(isUndoRequest(message), false, message);
  }
});

const app = fs.readFileSync(new URL('../../src/itinerary_system/product_app/static/js/app.js', import.meta.url), 'utf8');
const start = app.indexOf('function undoAcceptanceTarget(');
const end = app.indexOf('// Returns "done", "cancelled" or "nothing".', start);
const undoAcceptanceTarget = new Function(`${app.slice(start, end)}\nreturn undoAcceptanceTarget;`)();
const pointer = (decisionId, acceptedPlanId) => ({ decision_id: decisionId, accepted_plan_id: acceptedPlanId, original_plan_id: 'plan_original' });
const decision = (id, previous, selected) => ({ decision_id: id, previous_plan_id: previous, selected_plan_id: selected });

test('undoing the first accepted change keeps the original plan', () => {
  assert.ok(start >= 0 && end > start, 'undoAcceptanceTarget missing');
  const history = { pointer: pointer('decision_a', 'plan_a'), decisions: [decision('decision_a', 'plan_original', 'plan_a')] };
  assert.deepEqual(undoAcceptanceTarget(history), { decisionType: 'keep_original', targetDecisionId: null });
});

test('undoing a later accepted change rolls back to the decision that chose the plan before it', () => {
  const history = {
    pointer: pointer('decision_b', 'plan_b'),
    decisions: [decision('decision_a', 'plan_original', 'plan_a'), decision('decision_b', 'plan_a', 'plan_b')],
  };
  assert.deepEqual(undoAcceptanceTarget(history), { decisionType: 'rollback_to_eligible_plan', targetDecisionId: 'decision_a' });
});

test('nothing to undo on the original plan or without a decision', () => {
  assert.equal(undoAcceptanceTarget({ pointer: pointer(null, 'plan_original'), decisions: [] }), null);
  assert.equal(undoAcceptanceTarget({ pointer: pointer('decision_k', 'plan_original'), decisions: [decision('decision_k', 'plan_a', 'plan_original')] }), null);
  assert.equal(undoAcceptanceTarget(null), null);
});
