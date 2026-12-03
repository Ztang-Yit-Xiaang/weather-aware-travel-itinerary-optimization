import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";

const source = fs.readFileSync(new URL("../../src/itinerary_system/product_app/static/js/compare.js", import.meta.url), "utf8");
const section = (start, end) => source.slice(source.indexOf(start), source.indexOf(end));
const table = new Function(`${section("function escapeHtml", "function exactBaseline")}
  ${section("function routeMinutes", "/** Resolve")}
  ${section("function selectedMetricsTable", "function diffSummary")}
  return selectedMetricsTable;`)();

function fixture() {
  const baseline = {plan_id:"A",content_hash:"hash-A"};
  const plan = {plan_id:"B",content_hash:"hash-B"};
  const certificate = {plan_id:"B",plan_content_hash:"hash-B",certificate_id:"cert-B",content_hash:"cert-hash-B",evaluation_status:"PASSED_WITH_WARNINGS"};
  const make = (p, c, mean) => ({plan_id:p.plan_id,plan_content_hash:p.content_hash,
    certificate:c,certificate_id:c.certificate_id,certificate_content_hash:c.content_hash,
    parent_plan_id:"A",parent_plan_content_hash:"hash-A",weather:{mean,stop_count:8,mean_change:-0.085,comparable:true},
    preservation:{preserved_stop_count:7,reference_stop_count:8},edit_cost:{weighted:6}});
  const assessments = {A:make(baseline,{...certificate,plan_id:"A",plan_content_hash:"hash-A",certificate_id:"cert-A",content_hash:"cert-hash-A",evaluation_status:"FAILED"},0.2825),B:make(plan,certificate,0.1975)};
  const resolution = {state:"selected",plan,evidenceExact:true,evidence:{certificate},option:{plan_id:"B",weighted_edit_cost:6,display_status:"Eligible"}};
  return {baseline,assessments,resolution};
}

test("Compare shows the same actual risk, retention, cost and warning-bearing certificate", () => {
  const f=fixture(), html=table(f.baseline,f.resolution,f.assessments);
  for (const value of ["0.2825","0.1975","-0.085","7/8","6 points","PASSED_WITH_WARNINGS","FAILED"]) assert.ok(html.includes(value),value);
  assert.match(html,/not a probability or current forecast/);
  assert.match(html,/not money/);
});

test("zero exposure and zero change remain real zero", () => {
  const f=fixture();f.assessments.A.weather.mean=0;f.assessments.B.weather.mean=0;f.assessments.B.weather.mean_change=0;
  const html=table(f.baseline,f.resolution,f.assessments);
  assert.match(html,/Weather exposure[^<]*<\/th><td>lower<\/td><td[^>]*>0<\/td><td[^>]*>0<\/td>/);
  assert.match(html,/Weather mean change<\/th><td>lower<\/td><td[^>]*>0 \(reference\)<\/td><td[^>]*>0<\/td>/);
});

test("partial weather stays unavailable and cannot show a comparison", () => {
  const f=fixture();f.assessments.B.weather.mean=null;f.assessments.B.weather.comparable=false;
  const html=table(f.baseline,f.resolution,f.assessments);
  assert.match(html,/Weather exposure[^<]*<\/th><td>lower<\/td><td[^>]*>0\.2825<\/td><td[^>]*>Unavailable<\/td>/);
  assert.ok(html.includes("Not comparable"));
});

test("foreign plan or certificate cannot supply an assessment", () => {
  for (const mutate of [a=>a.plan_content_hash="foreign",a=>a.certificate_id="foreign",a=>a.certificate_content_hash="foreign"]){
    const f=fixture();mutate(f.assessments.B);const html=table(f.baseline,f.resolution,f.assessments);
    assert.ok(!html.includes("0.1975"));assert.ok(!html.includes("7/8"));
  }
});

test("a repair of A is not presented as a repair of newly accepted C", () => {
  const f=fixture();f.baseline={plan_id:"C",content_hash:"hash-C"};
  const html=table(f.baseline,f.resolution,f.assessments);
  assert.ok(html.includes("Different comparison parent"));assert.ok(html.includes("Not comparable"));
  assert.ok(!html.includes("7/8"));
});

test("no selection does not borrow the first repair's assessment", () => {
  const f=fixture();const html=table(f.baseline,{state:"unavailable"},f.assessments);
  assert.ok(!html.includes("0.1975"));assert.ok(!html.includes("7/8"));assert.ok(!html.includes("6 points"));
});
