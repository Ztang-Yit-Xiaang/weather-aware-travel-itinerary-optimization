import assert from "node:assert/strict";
import path from "node:path";
import {fileURLToPath,pathToFileURL} from "node:url";
import test from "node:test";

const out=path.dirname(fileURLToPath(import.meta.url));
const modulePath=process.argv[2] || path.resolve(out,"../../src/itinerary_system/product_app/static/js/copilot.js");
const {createCopilotController}=await import(pathToFileURL(modulePath));

class Element {
  constructor(tag="div") {
    this.tagName=tag;this.children=[];this.listeners={};this.dataset={};this.style={};this.attributes={};
    this.value="";this.textContent="";this.hidden=false;this.scrollHeight=100;this.scrollTop=0;this.clientHeight=100;this.replaceCount=0;
    this.classList={add(){},remove(){}};
  }
  append(...children){this.children.push(...children);}
  replaceChildren(...children){this.children=children;this.scrollTop=0;this.replaceCount++;}
  setAttribute(key,value){this.attributes[key]=value;}
  addEventListener(name,action){this.listeners[name]=action;}
  focus(){}
}
const descendants=element=>[element,...element.children.flatMap(descendants)];

async function harness(shape, uncertain=false) {
  const elements=new Map(),element=selector=>{if(!elements.has(selector))elements.set(selector,new Element());return elements.get(selector);};
  globalThis.document={querySelector:element,querySelectorAll:selector=>selector === ".copilot-proposal-actions button"
    ? descendants(element("#conversation")).filter(row=>row.tagName === "button") : [],createElement:tag=>new Element(tag)};
  globalThis.window={addEventListener(){}};
  const operations=shape === "single" ? [{type:"set_stop_role",target:"wharf",parameters:{role:"scenic_stop"}}] : [
    {type:"set_stop_order",target:"kings",parameters:{day:4,sequence_index:0}},
    {type:"set_stop_order",target:"sequoia",parameters:{day:4,sequence_index:1}},
  ];
  const state={session:{session_id:"session_fixture",trip_id:"trip_fixture",run_id:"run_fixture",
    conversation_id:"conversation_fixture",accepted_plan_id:"accepted_parent",revision:0,selected_day:6,selected_stop_id:"wharf",draft:[]},
    registry:{label:"Synthetic trip"},workspace:{interaction:{enabled:true,provider:"deterministic"},timeline:[],
      draft_capabilities:{parent_targets:["wharf","kings","sequoia"],operations:{},executable_combinations:[{operations:["set_stop_order"],cardinality:2}]},
      typed_edit_capabilities:{operations:{set_stop_role:{enabled:true,preview_executable:true,supported_evaluated_roles:["scenic_stop"]},set_stop_order:{enabled:true,preview_executable:true}}}}};
  const conversation={schema_version:"product-conversation-v1",session_id:"session_fixture",trip_id:"trip_fixture",run_id:"run_fixture",
    conversation_id:"conversation_fixture",revision:1,turns:[{client_message_id:"initial",context_revision:0,state:"completed",
      user_message:"Prepare the edit.",assistant_message:"Review the proposed edit.",interpretation:{state:"proposal_ready",
        intents:operations.map(row=>({type:row.type,target_stop_id:row.target,parameters:row.parameters}))}}]};
  let additions=0,chatRequests=0,failChat=false,controller,reads=0;
  const preview={calls:0,pending:null},navigations=[];
  controller=createCopilotController({getState:()=>state,
    api:async()=>{reads++;return {session:structuredClone(state.session),conversation:structuredClone(conversation)};},
    previewDraft:async()=>{preview.calls++;return preview.pending ?? true;},
    addDraft:async()=>{additions++;if(uncertain){state.mutationRecovery={blocked:true};controller.update();return false;}state.session.revision++;state.session.draft=structuredClone(operations);return true;},
    streamMessage:async(_url,{body})=>{
      chatRequests++;if(failChat)throw new Error("Controlled message failure");
      const turn={client_message_id:body.client_message_id,context_revision:body.expected_revision,state:"completed",
        user_message:body.message,assistant_message:"Current trip explanation.",interpretation:{state:"explanation_ready",intents:[]}};
      conversation.revision++;conversation.turns.push(turn);return {session:structuredClone(state.session),turn};
    },getPreviewState:()=>({status:"PARENT_RENDERED"}),getSelectedStop:()=>null,
    toast(){},renderAll:()=>controller.update(),navigate:route=>navigations.push(route)});
  controller.bind();await controller.restore({announce:false});
  const add=descendants(element("#conversation")).find(row=>row.textContent === (shape === "single" ? "Add to draft" : "Add all to draft"));
  assert.ok(add && !add.disabled);await add.listeners.click({currentTarget:add});
  assert.equal(additions,1);if(!uncertain)assert.match(element("#copilot-lifecycle").textContent,/Draft staged/);
  return {state,controller,element,operations,conversation,preview,navigations,reads:()=>reads,additions:()=>additions,chatRequests:()=>chatRequests,
    lifecycle:()=>element("#copilot-lifecycle").textContent,
    send:async failure=>{failChat=failure;element("#copilot-input").value="Review the current trip";
      await element("#copilot-form").listeners.submit({preventDefault(){}});}};
}


for(const shape of ["single","batch"]){
  for(const scenario of ["lost_add_reply","pending_undo"]){
    test(`${shape}: ${scenario} remains accurately blocked across card rerender and restore`,async()=>{
      const h=await harness(shape,scenario === "lost_add_reply");
      h.element("#copilot-input").value="Preserve this unsent message";
      h.state.mutationRecovery={blocked:true};h.controller.update();
      const blocked=()=>{
        assert.match(h.lifecycle(),/Awaiting confirmation/);
        assert.doesNotMatch(h.lifecycle(),/not staged|Failed:/);
        const controls=descendants(h.element("#conversation")).filter(e=>e.tagName === "button");
        assert.ok(controls.length>0);assert.ok(controls.every(e=>e.disabled));
        assert.equal(h.element("#copilot-submit").disabled,true);
        assert.equal(h.element("#copilot-input").value,"Preserve this unsent message");
        assert.equal(h.additions(),1);
      };
      blocked();h.controller.previewStateChanged();blocked();
      await h.controller.restore({announce:false});h.controller.update();blocked();
      h.state.mutationRecovery={blocked:false};
      h.state.session.draft=structuredClone(h.operations);h.state.session.revision++;
      await h.controller.restore({announce:false});h.controller.update();
      assert.doesNotMatch(h.lifecycle(),/Awaiting confirmation/);
      assert.equal(h.element("#copilot-submit").disabled,false);
      assert.ok(descendants(h.element("#conversation")).some(e=>e.tagName === "button" && !e.disabled));
      assert.equal(h.additions(),1);assert.equal(h.state.session.accepted_plan_id,"accepted_parent");
    });
  }
}


for (const shape of ["single", "batch"]) {
  test(`${shape}: a cleared mutation restores navigation without reviving stale edits or repainting ordinary updates`, async () => {
    const h = await harness(shape);
    const transcript = h.element("#conversation");
    const find = label => descendants(transcript).find(node => node.textContent === label);
    const oldAdd = find(shape === "single" ? "Added to draft" : "All changes added to draft");
    const preview = find(shape === "single" ? "Preview this repair" : "Preview combined repair");
    assert.ok(oldAdd && oldAdd.disabled);
    assert.ok(preview && !preview.disabled);
    transcript.scrollHeight = 1200;
    transcript.clientHeight = 200;
    transcript.scrollTop = 137; // Reader is above the bottom; replaceChildren models clamping to zero.
    h.element("#copilot-input").value = "Preserve this unsent message";
    const originalChildren = transcript.children, initialRenders = transcript.replaceCount, initialReads = h.reads();
    h.controller.update();
    assert.strictEqual(transcript.children, originalChildren);
    assert.equal(transcript.replaceCount, initialRenders);
    assert.equal(find("Compare").disabled, false);
    find("Compare").listeners.click();
    assert.deepEqual(h.navigations, ["/app/compare"]);

    h.state.mutationRecovery = {blocked:true};
    h.controller.update();
    const blockedChildren = transcript.children, blockedRenders = transcript.replaceCount;
    assert.ok(descendants(transcript).filter(node => node.tagName === "button").every(node => node.disabled));
    assert.equal(find("Review evidence").dataset.pendingMutationDisabled, undefined);
    await preview.listeners.click({currentTarget:preview});
    assert.equal(h.preview.calls, 0, "A pending mutation still rejects the actual preview handler");
    h.controller.update();
    assert.strictEqual(transcript.children, blockedChildren);
    assert.equal(transcript.replaceCount, blockedRenders, "Still-blocked updates must not repaint the transcript");

    // A newer canonical snapshot no longer stages the old edit; only update() follows, with no map callback or restore.
    h.state.session.revision++;
    h.state.session.selected_day = 5;
    h.state.session.draft = [];
    const canonical = structuredClone(h.state.session);
    h.state.mutationRecovery.blocked = false;
    h.controller.update();
    assert.equal(find("Review evidence").disabled, false, "Navigation must recover after a successful mutation");
    assert.equal(find("Compare").disabled, false);
    assert.equal(transcript.replaceCount, blockedRenders + 1, "Recompute real eligibility once on the clear transition");
    assert.notStrictEqual(transcript.children, blockedChildren);
    assert.equal(transcript.scrollTop, 137, "The existing renderer must preserve the reader's scroll position");
    assert.equal(h.element("#copilot-input").value, "Preserve this unsent message");
    if (shape === "single") {
      assert.equal(find("Cannot add to draft").disabled, true, "A stale edit is not re-enabled with navigation");
      assert.equal(find("Preview this repair"), undefined);
    } else {
      assert.equal(find("Add all to draft").disabled, true);
      assert.equal(find("Preview combined repair").disabled, true);
    }
    await oldAdd.listeners.click({currentTarget:oldAdd});
    assert.equal(h.additions(), 1, "A retained stale handler must not stage another edit");
    find("Review evidence").listeners.click();
    assert.deepEqual(h.navigations, ["/app/compare", "/app/evidence"]);
    const recoveredChildren = transcript.children, recoveredRenders = transcript.replaceCount;
    h.controller.update();
    h.controller.update();
    assert.strictEqual(transcript.children, recoveredChildren);
    assert.equal(transcript.replaceCount, recoveredRenders, "Ordinary unblocked updates must not repaint");
    assert.equal(h.reads(), initialReads, "Recovery uses the current controller state, with no hidden restore/API read");
    assert.deepEqual(h.state.session, canonical);
    assert.equal(h.chatRequests(), 0);
  });

  test(`${shape}: clearing recovery cannot release an active preview's controls`, async () => {
    const h = await harness(shape);
    const find = label => descendants(h.element("#conversation")).find(node => node.textContent === label);
    let finishPreview;
    h.preview.pending = new Promise(resolve => { finishPreview = resolve; });
    const control = find(shape === "single" ? "Preview this repair" : "Preview combined repair");
    assert.ok(control && !control.disabled);
    const running = control.listeners.click({currentTarget:control});
    try {
      assert.equal(h.preview.calls, 1);
      assert.equal(h.controller.isBusy(), true);
      h.state.mutationRecovery = {blocked:true};
      h.controller.update();
      h.state.mutationRecovery.blocked = false;
      h.controller.update();
      assert.equal(h.controller.isBusy(), true, "The clear transition must preserve previewActionActive");
      assert.equal(h.element("#copilot-submit").disabled, true);
      assert.equal(find("Compare").disabled, true);
      assert.equal(find("Review evidence").disabled, false, "Read-only Evidence stays usable during Preview");
      const guarded = find(shape === "single" ? "Preview this repair" : "Preview combined repair");
      assert.equal(guarded.disabled, true);
      await guarded.listeners.click({currentTarget:guarded});
      assert.equal(h.preview.calls, 1, "Invoking the retained handler cannot dispatch a second preview");
      assert.equal(h.additions(), 1);
    } finally {
      finishPreview(true);
      await running;
    }
    assert.equal(h.controller.isBusy(), false);
    assert.equal(find("Compare").disabled, false);
    assert.equal(find("Review evidence").disabled, false);
    assert.equal(h.preview.calls, 1);
    assert.equal(h.additions(), 1);
    assert.equal(h.state.session.accepted_plan_id, "accepted_parent");
  });
}

for (const shape of ["single", "batch"]) {
  test(`${shape}: a selection revision refreshes stale actions once without a recovery transition`, async () => {
    const h = await harness(shape);
    const transcript = h.element("#conversation");
    const find = label => descendants(transcript).find(node => node.textContent === label);
    const oldAdd = find(shape === "single" ? "Added to draft" : "All changes added to draft");
    transcript.scrollHeight = 1200;
    transcript.clientHeight = 200;
    transcript.scrollTop = 137;
    h.element("#copilot-input").value = "Keep this unsent message";
    const renders = transcript.replaceCount, reads = h.reads();
    h.state.session.revision++;
    h.state.session.selected_day = 4;
    h.state.session.selected_stop_id = "kings";
    h.state.session.draft = [];
    h.controller.update();
    assert.equal(transcript.replaceCount, renders + 1);
    assert.equal(transcript.scrollTop, 137);
    assert.equal(h.element("#copilot-input").value, "Keep this unsent message");
    if (shape === "single") {
      assert.equal(find("Cannot add to draft").disabled, true);
      assert.equal(find("Preview this repair"), undefined);
    } else {
      assert.equal(find("Add all to draft").disabled, true);
      assert.equal(find("Preview combined repair").disabled, true);
    }
    assert.equal(find("Compare").disabled, false);
    assert.equal(find("Review evidence").disabled, false);
    await oldAdd.listeners.click({currentTarget:oldAdd});
    assert.equal(h.additions(), 1);
    const children = transcript.children;
    h.controller.update();
    h.controller.update();
    assert.strictEqual(transcript.children, children);
    assert.equal(transcript.replaceCount, renders + 1);
    assert.equal(h.reads(), reads);
    assert.equal(h.chatRequests(), 0);
  });
}

test("recovery clearing after a conversation switch cannot resurrect the old actions", async () => {
  const h = await harness("single");
  const transcript = h.element("#conversation");
  const oldAdd = descendants(transcript).find(node => node.textContent === "Added to draft");
  const initialReads = h.reads();
  h.state.mutationRecovery = {blocked:true};
  h.controller.update();
  h.state.session.conversation_id = "conversation_after_recovery";
  h.state.session.revision++;
  h.state.session.draft = [];
  h.state.mutationRecovery.blocked = false;
  h.controller.update();
  assert.equal(descendants(transcript).some(node => node.textContent === "Prepare the edit."), false);
  assert.equal(descendants(transcript).some(node => node.className === "copilot-proposal-actions"), false);
  await oldAdd.listeners.click({currentTarget:oldAdd});
  assert.equal(h.additions(), 1, "Previous-generation handlers must remain rejected");
  const children = transcript.children, renders = transcript.replaceCount;
  h.controller.update();
  assert.strictEqual(transcript.children, children);
  assert.equal(transcript.replaceCount, renders);
  assert.equal(h.reads(), initialReads);
  assert.equal(h.state.session.conversation_id, "conversation_after_recovery");
  assert.equal(h.state.session.accepted_plan_id, "accepted_parent");
});
