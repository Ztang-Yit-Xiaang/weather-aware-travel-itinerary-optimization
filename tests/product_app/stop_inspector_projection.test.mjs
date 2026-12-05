import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const input = JSON.parse(readFileSync(process.env.INSPECTOR_INPUT, "utf8"));
const source = readFileSync(new URL("../../src/itinerary_system/product_app/static/js/app.js", import.meta.url), "utf8");
const extract = (name, next) => {
  const begin = source.indexOf(`function ${name}(`);
  const end = source.indexOf(`\nfunction ${next}(`, begin);
  assert.ok(begin >= 0 && end > begin);
  return source.slice(begin, end);
};
const plan = input.geography.plans.find(item => item.plan_id === input.plan_id);
const properties = plan.stops.features.find(item => item.properties.stop_id === "griffith_observatory").properties;
const state = { session:{accepted_plan_id:plan.plan_id,draft:[],selected_stop_id:properties.stop_id}, mapInteraction:{selectionKind:"stop"},
  workspace:{draft_capabilities:{parent_targets:["griffith_observatory"]}} };
const helper = new Function(`${extract("escapeHtml", "unavailable")}\n${extract("humanLabel", "stopNameForId")}\n${source.slice(source.indexOf("function unavailable("),source.indexOf("const TYPED_EDIT_OPERATIONS"))}\nreturn {escapeHtml,unavailable,humanLabel};`)();
const findSelectedStop = new Function("state", "activeGeography", "activeRenderPlan",
  `${extract("findSelectedStop", "metricCell")}
return findSelectedStop;`)(state, () => input.geography, () => plan);
const render = new Function("state","findSelectedStop","escapeHtml","unavailable","formatMetric","humanLabel",
  "safeExternalLink","sourceFreshnessHtml","stopDraftOperations","draftStateHtml","TYPED_EDIT_VOCABULARIES",
  `${extract("formatDurationConstraint", "stopDraftOperations")}\n${extract("mapInspectorHtml", "renderMap")}\nreturn mapInspectorHtml;`)(
    state, findSelectedStop,
    helper.escapeHtml, helper.unavailable, String, helper.humanLabel,
    () => "Unavailable", () => "Unavailable · Unavailable", () => [], () => "No draft",
    {duration_modes:["exact","preferred","minimum","maximum","range"]},
  );
const html = render(input.geography, plan);
assert.match(html, /Day 7 · position 1 in day/);
assert.doesNotMatch(html, /position 9/);
assert.match(html, /<dt>Visit duration<\/dt><dd>45 min · plan value/);
assert.match(html, /<dt>Duration rule<\/dt><dd>Not specified/);
assert.match(html, /<dt>Itinerary role<\/dt><dd>Unavailable/);
assert.match(html, /<dt>Place categories<\/dt><dd>Unavailable/);
assert.match(html, /Recorded weather feasibility: feasible/);
assert.match(html, /Recorded contextual risk: 0.2/);
assert.match(html, /recorded plan context, not a live forecast/);
assert.match(html, /repository curated product fixture · confidence 1 · freshness unavailable/i);
assert.equal((html.match(/role="tab" /g) || []).length, 5);
assert.equal((html.match(/role="tabpanel" /g) || []).length, 5);
assert.equal((html.match(/tabindex="0" hidden/g) || []).length, 4);
assert.match(html, /No sourced photos are available/);
assert.match(html, /No verified visitor reports are available/);

// Exercise the actual tab and expansion handlers without rebuilding the map.
const nodes = new Map();
let focused = null;
function node(key, dataset = {}) {
  const element = {dataset, attributes:{}, handlers:{}, hidden:false,
    classList:{toggle(name,value){this[name]=value;}},
    setAttribute(name,value){this.attributes[name]=value;},
    addEventListener(name,callback){this.handlers[name]=callback;},
    focus(){focused=key;}};
  nodes.set(key,element);
  return element;
}
const tabs = ["overview","visit","photos","reviews","sources"].map(key => {
  node(`#destination-panel-${key}`);
  return node(key,{destinationTab:key});
});
node("#destination-content"); node(".destination-details");
const expand = node("#expand-destination-details");
const begin = source.indexOf('  const destinationTabs = $$("[data-destination-tab]");');
const end = source.indexOf('  $("#prepare-replacement-candidates")',begin);
assert.ok(begin > 0 && end > begin);
new Function("state","$","$$",source.slice(begin,end))(state,key=>nodes.get(key),()=>tabs);
tabs[2].handlers.click();
assert.equal(state.destinationDetails.tab,"photos");
assert.equal(tabs[2].attributes["aria-selected"],"true");
assert.equal(nodes.get("#destination-panel-photos").hidden,false);
assert.equal(nodes.get("#destination-panel-visit").hidden,true);
tabs[2].handlers.keydown({key:"End",preventDefault(){}});
assert.equal(state.destinationDetails.tab,"sources"); assert.equal(focused,"sources");
tabs[4].handlers.keydown({key:"ArrowRight",preventDefault(){}});
assert.equal(state.destinationDetails.tab,"overview"); assert.equal(focused,"overview");
expand.handlers.click({currentTarget:expand});
assert.equal(expand.attributes["aria-expanded"],"true");
assert.equal(nodes.get(".destination-details").classList["is-expanded"],true);
assert.match(render(input.geography,plan),/destination-details is-expanded/);
assert.equal(state.destinationDetails.tab,"overview");
const oldHash=plan.content_hash;
plan.content_hash="different plan";
render(input.geography,plan);
assert.equal(state.destinationDetails.expanded,false);
plan.content_hash=oldHash;
state.session.proposal={runtime_execution:{planning_bundle:{plan:{plan_id:plan.plan_id,
  content_hash:plan.content_hash,selected_stops:[{stop_id:properties.stop_id,description:"Recovered saved preview description"}]}}}};
assert.match(render(input.geography,plan),/Recovered saved preview description/);
state.session.proposal.runtime_execution.planning_bundle.plan.content_hash="wrong hash";
assert.doesNotMatch(render(input.geography,plan),/Recovered saved preview description/);
delete state.session.proposal;

const mapSource = readFileSync(new URL("../../src/itinerary_system/product_app/static/js/map-controller-v2.js", import.meta.url), "utf8");
const validatorEnd = mapSource.indexOf("function selectVisiblePlans(");
assert.ok(validatorEnd > 0);
const validateSource = mapSource.slice(mapSource.indexOf("const EXPECTED_GEOGRAPHY_SCHEMA"), validatorEnd);
new Function(validateSource + "\nreturn validatePlan;")()(plan);
const module = await import(new URL("../../src/itinerary_system/product_app/static/js/map-controller-v2.js", import.meta.url));
const withoutMetadata = structuredClone(plan);
withoutMetadata.stops.features.forEach(item => delete item.properties.inspector_metadata);
assert.equal(await module.routeGeometrySha256(plan), await module.routeGeometrySha256(withoutMetadata), "Stop metadata must not alter route geometry identity");
const retained = properties.inspector_metadata;
properties.inspector_metadata = {schema_version:"unknown"};
assert.match(render(input.geography, plan), /<dt>Weather \/ context<\/dt><dd>Unavailable/);
properties.inspector_metadata = retained;
console.log("Actual accepted inspector canonical projection, unknowns, native map validation and route hash passed");


// Registered04 editor failures: selection POST commits, but the impact POST is
// still pending when the user chooses Visit details. Execute the real selection
// controller, guarded impact loader, inspector renderer and native tab handlers.
const selectionStart = source.indexOf("async function updateSelection(");
const selectionEnd = source.indexOf("function operationEnabled(", selectionStart);
const impactStart = source.indexOf("function draftImpactRequestIsCurrent(");
const impactEnd = source.indexOf("function canRunEvaluatedPreview(", impactStart);
assert.ok(selectionStart >= 0 && selectionEnd > selectionStart);
assert.ok(impactStart >= 0 && impactEnd > impactStart);
const panelKeys = ["overview", "visit", "photos", "reviews", "sources"];
let mountedHtml, mountedTabs;
function mountInspector() {
  mountedHtml = render(input.geography, plan);
  nodes.clear();
  mountedTabs = panelKeys.map(key => {
    const section = mountedHtml.match(new RegExp(`<section[^>]*id="destination-panel-${key}"[^>]*>`));
    assert.ok(section, `Actual inspector must render ${key}`);
    node(`#destination-panel-${key}`).hidden = /\shidden(?:\s|>)/.test(section[0]);
    return node(key, {destinationTab:key});
  });
  node("#destination-content"); node(".destination-details"); node("#expand-destination-details");
  new Function("state", "$", "$$", source.slice(begin,end))(state, key => nodes.get(key), () => mountedTabs);
}
const deferred = () => {
  let resolve, reject;
  const promise = new Promise((a,b) => {resolve=a; reject=b;});
  return {promise, resolve, reject};
};
const previous = plan.stops.features.find(row => row.properties.stop_id === "pfeiffer_big_sur_state_park");
assert.ok(previous, "Use the accepted fixture's real Day 5 stop");
state.workspace.draft_capabilities.parent_targets = plan.stops.features.map(row => row.properties.stop_id);
for (const targetId of ["griffith_observatory", "golden_gate_bridge"]) {
  const target = plan.stops.features.find(row => row.properties.stop_id === targetId).properties;
  for (const impactFails of [false, true]) {
    state.session = {session_id:"editor-selection",trip_id:"trip",run_id:"run",revision:5,
      conversation_id:null,accepted_plan_id:plan.plan_id,selected_stop_id:previous.properties.stop_id,
      selected_day:previous.properties.day,selected_segment_id:null,selected_candidate_id:null,
      selected_alternative_id:null,draft:[],proposal:null};
    state.typedImpact = {request:null,status:"idle",response:null,error:null};
    state.destinationDetails = null;
    mountInspector();
    mountedTabs[2].handlers.click();
    assert.equal(state.destinationDetails.tab, "photos");
    const impact = deferred(), requests = [], messages = [];
    const nextSession = {...state.session,revision:6,selected_stop_id:targetId,selected_day:target.day};
    const update = new Function("state", "mutationRecovery", "api", "syncPreviewRuntimeFromSession",
      "normalizeDraftImpactPreview", "renderAll", "toast",
      `${source.slice(selectionStart,selectionEnd)}\n${source.slice(impactStart,impactEnd)}\nreturn updateSelection;`)(
      state, {submit:async (action, body) => {
        assert.equal(action,"selection"); assert.equal(body.expected_revision,5);
        assert.equal(body.selected_stop_id,targetId); return {session:nextSession};
      }}, async (path, options) => {requests.push({path,options}); return impact.promise;},
      () => {}, value => value, mountInspector, message => messages.push(message));
    const updating = update({selected_day:target.day,selected_stop_id:targetId});
    for (let turn=0;turn<8;turn++) await Promise.resolve();
    const committedTargetWasPainted = state.destinationDetails.selectionKey
      === `${plan.plan_id}:${plan.content_hash}:${targetId}`;
    const unrelatedPhotosDidNotLeak = state.destinationDetails.tab === "overview";
    let result;
    try {
      assert.equal(requests.length,1);
      assert.equal(requests[0].options.body.expected_revision,6);
      assert.equal(state.session.selected_stop_id,targetId);
      mountedTabs[1].handlers.click();
      assert.equal(nodes.get("#destination-panel-visit").hidden,false);
    } finally {
      if (impactFails) impact.reject(new Error("Controlled impact transport failure"));
      else impact.resolve({session_revision:6,summary:{can_run_evaluated_preview:false}});
      result = await updating;
    }
    assert.equal(result,true,messages.join("\n"));
    assert.equal(committedTargetWasPainted,true,"Committed target must replace the old inspector before awaiting impact");
    assert.equal(unrelatedPhotosDidNotLeak,true,"A different stop starts at Overview; old-stop tab preferences must not leak");
    assert.equal(state.destinationDetails.tab,"visit",`${targetId}: impact completion must preserve the user's current-stop Visit choice`);
    assert.equal(nodes.get("#destination-panel-visit").hidden,false);
    assert.match(mountedHtml, /id="destination-panel-visit"[^>]*tabindex="0" >/);
    assert.equal(state.typedImpact.status,impactFails ? "failed" : "ready");
    state.session = {...state.session,revision:7,selected_stop_id:previous.properties.stop_id};
    mountInspector();
    assert.equal(state.destinationDetails.tab,"overview","Selecting a different stop still resets the tab");
    assert.equal(nodes.get("#destination-panel-visit").hidden,true);
  }
}
console.log("Four held-impact editor interleavings preserve the intended-stop tab without cross-stop preference leakage");
