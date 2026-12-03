import assert from "node:assert/strict";
import fs from "node:fs";
import { fileURLToPath } from "node:url";

const source = fs.readFileSync(fileURLToPath(new URL("../../src/itinerary_system/product_app/static/js/app.js", import.meta.url)), "utf8");
const code = source.slice(source.indexOf("function selectContext("), source.indexOf("function resetPoiDiscovery("));
const state = {session:{session_id:"same-session", revision:0, selected_stop_id:null}};
const calls = [];
let release;
const held = new Promise(resolve => { release = resolve; });
async function updateSelection(patch) {
  calls.push({revision:state.session.revision, stop:state.session.selected_stop_id, ...patch});
  if (calls.length === 1) await held;
  Object.assign(state.session, patch, {revision:state.session.revision+1});
  return true;
}
const select = new Function("state", "updateSelection", "scheduleInterestRefresh", `let pendingSelection=null; function updateAcceptanceControl() {} ${code}; return selectContext;`)(state,updateSelection,() => {});
const first = select({selected_stop_id:"bixby"});
const second = select({selected_alternative_id:"recommended"});
await Promise.resolve();
await Promise.resolve();
assert.equal(calls.length, 1);
release();
assert.deepEqual(await Promise.all([first,second]),[true,true]);
assert.equal(calls[1].revision,1);
assert.equal(calls[1].stop,"bixby");
assert.equal(state.session.revision,2);
assert.equal(state.session.selected_alternative_id,"recommended");
const abandoned = select({selected_stop_id:"obsolete"});
state.session = {session_id:"different-session",revision:0};
assert.equal(await abandoned,false);
assert.equal(calls.length,2);
console.log("Selection writes serialize current revisions and preserve the selected stop; switched-session work is discarded.");


import {test} from "node:test";
import {createHash, randomUUID} from "node:crypto";

const section = (start, end) => source.slice(source.indexOf(start), source.indexOf(end, source.indexOf(start)));
const recoverySource = fs.readFileSync(new URL("../../src/itinerary_system/product_app/static/js/mutation-recovery.js", import.meta.url), "utf8");
const createRecovery = new Function("crypto", recoverySource.replace("export function createMutationRecovery", "function createMutationRecovery") + ";return createMutationRecovery;")({randomUUID});
const deferred = () => {let resolve, reject; const promise = new Promise((a,b) => {resolve=a;reject=b;}); return {promise,resolve,reject};};
const flush = async () => {for(let i=0;i<40;i++) await Promise.resolve();};
const canonical = value => value && typeof value === "object" && !Array.isArray(value)
  ? Object.fromEntries(Object.keys(value).sort().map(key => [key,canonical(value[key])])) : value;

function discoveryFixture({holdRead=false, failSelection=false, failRead=false}={}) {
  const runtime={session:{session_id:"same-session",trip_id:"trip",run_id:"run",accepted_plan_id:"parent",
    conversation_id:null,revision:1,selected_day:5,selected_stop_id:null,selected_segment_id:null,
    selected_candidate_id:null,selected_alternative_id:null,draft:[],proposal:null},
    mapInteraction:{mode:"edit",selectedRouteLeg:{route_leg_id:"leg-A",day:5,plan_id:"parent"}},
    poiDiscovery:{generation:0,status:"idle",response:null,error:null,selectedCandidateId:null,
      replacementTargetId:null,showLayer:true,role:"",maxDetourMinutes:60,limit:5},
    workspaceConflict:false,workspaceSyncPending:false};
  let server=structuredClone(runtime.session), paints=0;
  const writes=[],reads=[],messages=[],readGate=deferred(),journal=new Map();
  const api=async(path,options={}) => {
    if(path.endsWith("/selection")) {
      if(failSelection) throw Object.assign(new Error("invalid_selected_segment"),{status:422,code:"invalid_selected_segment"});
      assert.equal(options.body.expected_revision,server.revision);
      const body=options.body,gate=deferred();
      server={...server,...Object.fromEntries(Object.entries(body).filter(([key])=>!["expected_revision","mutation_id"].includes(key))),revision:server.revision+1};
      const response={session:structuredClone(server),mutation_receipt:{mutation_id:body.mutation_id,action:"selection",
        expected_revision:body.expected_revision,committed_revision:server.revision,
        request_sha256:createHash("sha256").update(JSON.stringify(canonical({action:"selection",payload:body}))).digest("hex")}};
      writes.push({gate,response});
      await gate.promise;
      return response;
    }
    if(path.includes("/map/poi-candidates?")) {
      const query=new URL(path,"http://127.0.0.1:8127").searchParams;
      const revision=Number(query.get("expected_revision"));
      reads.push({path,revision,server_revision:server.revision});
      if(failRead || revision!==server.revision) throw Object.assign(new Error("stale_session_revision"),{status:409,code:"stale_session_revision"});
      const response={session_revision:revision,candidates:[{candidate_id:"candidate-A"}]};
      if(holdRead && reads.length===1) await readGate.promise;
      return response;
    }
    if(path.endsWith("/api/sessions/same-session")) return {session:structuredClone(server),workspace:{accepted_plan_pointer:{accepted_plan_id:server.accepted_plan_id}},registry:{}};
    throw new Error("Unexpected model API path: "+path);
  };
  const recovery=createRecovery({api,storage:{getItem:key=>journal.get(key)??null,setItem:(key,value)=>journal.set(key,value),removeItem:key=>journal.delete(key)},
    key:"pending",getSession:()=>runtime.session,onChange:()=>{paints++;}});
  const make=new Function("state","mutationRecovery","api","normalizePoiCandidateResponse","toast","renderMap","renderAll",
    "loadDraftImpactPreview","syncPreviewRuntimeFromSession","refreshStaleWorkspace","scheduleInterestRefresh","resetInterestRegions",
    "let pendingSelection=null; function updateAcceptanceControl() {}"+
    section("async function updateSelection(","function operationEnabled(")+
    section("function selectContext(","function resetPoiDiscovery(")+
    section("function resetPoiDiscovery(","function resetInterestRegions(")+
    section("async function fetchPoiCandidates(","function refreshPoiCandidateFilters(")+
    ";return {selectContext,fetchPoiCandidates,resetPoiDiscovery};");
  const controls=make(runtime,recovery,api,(payload,expected)=>{assert.equal(payload.session_revision,expected.revision);return payload;},
    message=>messages.push(message),()=>{paints++;},()=>{paints++;},async()=>null,()=>{},async()=>false,()=>{},()=>{});
  const select=()=>controls.selectContext({selected_day:5,selected_stop_id:null,selected_segment_id:"leg-A"});
  return {runtime,writes,reads,messages,readGate,controls,select,server:()=>server,paints:()=>paints};
}

test("candidate GET waits for actual queued selection and journal response before reading revision",async()=>{
  const f=discoveryFixture(),selection=f.select();await flush();
  assert.equal(f.server().revision,2);assert.equal(f.runtime.session.revision,1);
  const discovery=f.controls.fetchPoiCandidates();await flush();const earlyReads=f.reads.length;
  f.writes[0].gate.resolve();const results=await Promise.all([selection,discovery]);
  assert.equal(earlyReads,0);assert.deepEqual(results,[true,true]);
  assert.deepEqual(f.reads.map(row=>[row.revision,row.server_revision]),[[2,2]]);
  assert.equal(f.runtime.poiDiscovery.status,"ready");
});

test("failed queued selection sends no candidate request",async()=>{
  const f=discoveryFixture({failSelection:true}),selection=f.select();
  const discovery=f.controls.fetchPoiCandidates();await Promise.all([selection,discovery]);
  assert.equal(await discovery,false);assert.equal(f.reads.length,0);
});

test("newer queued selection cancels discovery instead of waiting through or querying it",async()=>{
  const f=discoveryFixture(),first=f.select();await flush();
  const discovery=f.controls.fetchPoiCandidates(),second=f.select();
  f.writes[0].gate.resolve();await first;await flush();
  const result=await discovery,reads=f.reads.length;
  assert.equal(f.writes.length,2);f.writes[1].gate.resolve();await second;
  assert.equal(result,false);assert.equal(reads,0);
});

test("close while waiting selection invalidates the discovery before dispatch",async()=>{
  const f=discoveryFixture(),selection=f.select();await flush();
  const discovery=f.controls.fetchPoiCandidates();f.controls.resetPoiDiscovery({keepReplacementTarget:false});
  f.writes[0].gate.resolve();await selection;
  assert.equal(await discovery,false);assert.equal(f.reads.length,0);assert.equal(f.runtime.poiDiscovery.status,"idle");
});

test("only newest discovery waiting on the same selection may dispatch",async()=>{
  const f=discoveryFixture(),selection=f.select();await flush();
  const old=f.controls.fetchPoiCandidates(),latest=f.controls.fetchPoiCandidates();
  f.writes[0].gate.resolve();await selection;
  assert.deepEqual(await Promise.all([old,latest]),[false,true]);assert.equal(f.reads.length,1);
});

for(const change of ["route","session","replacement","parent","close","revision"]){
  for(const outcome of ["success","error"]){
    test(`late candidate ${outcome} cannot repaint changed ${change} ownership`,async()=>{
      const f=discoveryFixture({holdRead:true}),selection=f.select();await flush();f.writes[0].gate.resolve();await selection;
      const discovery=f.controls.fetchPoiCandidates();await flush();assert.equal(f.reads.length,1);
      if(change==="route")f.runtime.mapInteraction.selectedRouteLeg={route_leg_id:"leg-B",day:5,plan_id:"parent"};
      if(change==="session")f.runtime.session={...f.runtime.session,session_id:"new-session"};
      if(change==="replacement")f.runtime.poiDiscovery.replacementTargetId="another-target";
      if(change==="parent")f.runtime.session.accepted_plan_id="new-parent";
      if(change==="revision")f.runtime.session.revision++;
      if(change==="close")f.controls.resetPoiDiscovery({keepReplacementTarget:false});
      const next=structuredClone(f.runtime.poiDiscovery),paintCount=f.paints(),messageCount=f.messages.length;
      if(outcome==="error")f.readGate.reject(Object.assign(new Error("old failure"),{status:409}));else f.readGate.resolve();
      assert.equal(await discovery,false);assert.deepEqual(f.runtime.poiDiscovery,next);
      assert.equal(f.paints(),paintCount);assert.equal(f.messages.length,messageCount);
    });
  }
}

test("a genuine current-context409 remains visible and is never retried",async()=>{
  const f=discoveryFixture({failRead:true}),selection=f.select();await flush();f.writes[0].gate.resolve();await selection;
  assert.equal(await f.controls.fetchPoiCandidates(),false);assert.equal(f.reads.length,1);
  assert.equal(f.runtime.poiDiscovery.status,"failed");assert.match(f.runtime.poiDiscovery.error,/stale_session_revision/);
});


for(const outcome of ["success","error"]){
  test(`older ${outcome} cannot repaint a newer successful discovery in the same context`,async()=>{
    const f=discoveryFixture({holdRead:true}),selection=f.select();await flush();f.writes[0].gate.resolve();await selection;
    const old=f.controls.fetchPoiCandidates();await flush();
    assert.equal(await f.controls.fetchPoiCandidates(),true);
    const current=structuredClone(f.runtime.poiDiscovery),paints=f.paints(),messages=f.messages.length;
    if(outcome==="error")f.readGate.reject(new Error("obsolete failure"));else f.readGate.resolve();
    assert.equal(await old,false);assert.deepEqual(f.runtime.poiDiscovery,current);
    assert.equal(f.paints(),paints);assert.equal(f.messages.length,messages);assert.equal(f.reads.length,2);
  });
}
