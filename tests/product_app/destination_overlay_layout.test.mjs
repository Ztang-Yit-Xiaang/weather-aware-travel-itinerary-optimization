import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const staticRoot = new URL("../../src/itinerary_system/product_app/static/", import.meta.url);
const css = readFileSync(new URL("css/app.css", staticRoot), "utf8");
const app = readFileSync(new URL("js/app.js", staticRoot), "utf8");
const stage = ".map-stage:is(:has(> .destination-details):has(.textual-map-alternative[open]), :has(> .destination-details.is-expanded), :has(> .map-context-card #find-route-candidates):is(:has(> .poi-candidate-drawer), :has(.textual-map-alternative[open])))";
const cards = `${stage} > :is(.map-context-card, .poi-candidate-drawer)`;
function rule(selector) {
  const block = [...css.replace(/\/\*[\s\S]*?\*\//g, "").matchAll(/([^{}]+)\{([^{}]*)\}/g)]
    .find(([, selectors]) => selectors.trim() === selector);
  assert.ok(block, `Missing readable-panel contract: ${selector}`);
  return block[2];
}

// Source contracts only: real visible area, hit targets and scroll reachability
// remain unchanged browser acceptance requirements.
test("warning remains separate from the open route details allocation", () => {
  assert.match(rule(stage), /display: flex; flex-direction: column/);
  assert.doesNotMatch(rule(stage), /min-height: 560px/);
  assert.match(rule(stage), /overflow-y: auto/);
  const panel = rule(`${stage} > .map-accessibility-panel`);
  assert.match(panel, /position: static/);
  assert.match(panel, /flex: 0 0 auto/);
  assert.match(panel, /max-height: none; overflow: visible/);
  const details = rule(`${stage} > .map-accessibility-panel > .textual-map-alternative[open]`);
  assert.match(details, /flex: 0 0 160px; max-height: 160px; overflow: auto/);
});

test("road inspector and drawer use the same bounded flow as other workspace cards", () => {
  const bounded = rule(cards);
  assert.match(bounded, /position: static; flex: 0 0 auto/);
  assert.match(bounded, /width: 100%; min-width: 0/);
  assert.match(bounded, /min-height: 180px; max-height: min\(48dvh, 360px\)/);
  assert.match(rule(`${stage} > .map-context-card:has(#find-route-candidates)`), /display: block/);
  assert.match(rule(`${stage} > :is(.interest-map-summary, .map-note, .map-legend, .map-attribution)`), /position: static/);
  assert.match(rule(`${stage} > .draft-bar`), /position: sticky/);
  assert.match(rule(`${stage} > .draft-bar`), /bottom: 0/);
});

test("expanded details have their own larger bound and retain native inner scrolling", () => {
  assert.match(rule(`${stage} > .destination-details.is-expanded`), /height: min\(72dvh, 640px\)/);
  assert.match(rule(`${stage} > .destination-details.is-expanded`), /min-height: 360px; max-height: 640px/);
  assert.match(css, /\.textual-map-alternative \{[^}]*overflow: auto/);
  assert.match(css, /\.destination-content \{[^}]*overflow-y: auto/);
  assert.match(app, /<details class="textual-map-alternative"/);
  assert.match(app, /<summary>Text route description<\/summary>/);
});

test("details expansion and repeated keyboard tab navigation preserve state without map rendering", () => {
  const nodes = new Map();
  let focused;
  const node = (key, dataset = {}) => {
    const value = { dataset, handlers: {}, attributes: {}, hidden: false,
      classList: { toggle(name, enabled) { this[name] = enabled; } },
      addEventListener(name, handler) { this.handlers[name] = handler; },
      setAttribute(name, text) { this.attributes[name] = text; },
      focus() { focused = key; } };
    nodes.set(key, value);
    return value;
  };
  const tabs = ["overview", "visit", "photos", "reviews", "sources"].map(key => {
    node(`#destination-panel-${key}`);
    return node(key, { destinationTab: key });
  });
  node("#destination-content");
  const details = node(".destination-details");
  const expand = node("#expand-destination-details");
  const state = { destinationDetails: { tab: "visit", expanded: false } };
  const begin = app.indexOf('  const destinationTabs = $$("[data-destination-tab]");');
  const end = app.indexOf('  $("#prepare-replacement-candidates")', begin);
  assert.ok(begin >= 0 && end > begin);
  new Function("state", "$", "$$", app.slice(begin, end))(
    state, selector => nodes.get(selector), () => tabs,
  );
  for (let repeat = 0; repeat < 3; repeat += 1) {
    expand.handlers.click({ currentTarget: expand });
    assert.equal(details.classList["is-expanded"], true);
    assert.equal(expand.attributes["aria-expanded"], "true");
    tabs[1].handlers.keydown({ key: "ArrowRight", preventDefault() {} });
    assert.equal(state.destinationDetails.tab, "photos");
    assert.equal(focused, "photos");
    assert.equal(nodes.get("#destination-panel-photos").hidden, false);
    assert.equal(tabs[2].attributes["aria-selected"], "true");
    assert.equal(tabs[2].tabIndex, 0);
    tabs[2].handlers.keydown({ key: "End", preventDefault() {} });
    assert.equal(state.destinationDetails.tab, "sources");
    tabs[4].handlers.keydown({ key: "Home", preventDefault() {} });
    assert.equal(state.destinationDetails.tab, "overview");
    expand.handlers.click({ currentTarget: expand });
    assert.equal(details.classList["is-expanded"], false);
    assert.equal(expand.attributes["aria-expanded"], "false");
  }
});
