// Actual controllers with a small DOM/event model; no browser, providers or services.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { runInNewContext } from "node:vm";
import { createCopilotController } from "../../src/itinerary_system/product_app/static/js/copilot.js";

const staticRoot = new URL("../../src/itinerary_system/product_app/static/", import.meta.url);
const markup = readFileSync(new URL("index.html", staticRoot), "utf8");
const appSource = readFileSync(new URL("js/app.js", staticRoot), "utf8");
const mapEscapeHandler = appSource.match(/  document\.addEventListener\("keydown", \(event\) => \{[\s\S]*?\n  \}\);/)?.[0];
assert.ok(mapEscapeHandler, "Exercise the existing document map Escape handler");
const cancelExploratoryPin = appSource.match(/function cancelExploratoryPin\(render = true\) \{[\s\S]*?\n\}/)?.[0];
assert.ok(cancelExploratoryPin, "Exercise the existing map cancellation and focus behavior");

class Element {
  constructor(tagName = "div", attributes = {}) {
    this.tagName = tagName;
    this.attributes = attributes;
    this.children = [];
    this.listeners = {};
    this.hidden = "hidden" in attributes;
    this.disabled = "disabled" in attributes;
    this.inert = "inert" in attributes;
  }
  append(...children) {
    for (const child of children) { this.children.push(child); child.parentElement = this; }
  }
  setAttribute(key, value) { this.attributes[key] = value; }
  removeAttribute(key) { delete this.attributes[key]; }
  getAttribute(key) { return this.attributes[key] ?? null; }
  addEventListener(type, listener, options = false) {
    (this.listeners[type] ??= []).push({ listener, capture: options === true || options?.capture === true });
  }
  contains(node) { return node === this || descendants(this).includes(node); }
  focus() { if (!this.excluded()) document.activeElement = this; }
  excluded() { return this.hidden || this.inert || Boolean(this.parentElement?.excluded()); }
  getClientRects() { return this.excluded() ? [] : [{}]; }
  showModal() { this.open = true; }
  close() { this.open = false; dispatch(this, "close"); }
  querySelectorAll() {
    return descendants(this).filter(element => !element.disabled && (
      ["button", "textarea"].includes(element.tagName)
      || element.getAttribute("href") !== null
      || (element.getAttribute("tabindex") !== null && element.getAttribute("tabindex") !== "-1")
    ));
  }
}
const descendants = element => element.children.flatMap(child => [child, ...descendants(child)]);

function dispatch(target, type, details = {}) {
  const event = { type, target, defaultPrevented: false, cancelBubble: false,
    preventDefault() { this.defaultPrevented = true; },
    stopPropagation() { this.cancelBubble = true; }, ...details };
  const path = [];
  for (let node = target; node; node = node.parentElement) path.push(node);
  for (const node of path.toReversed()) {
    event.currentTarget = node;
    for (const { listener, capture } of node.listeners[type] || []) if (capture) listener(event);
    if (event.cancelBubble) return event;
  }
  for (const node of path) {
    event.currentTarget = node;
    for (const { listener, capture } of node.listeners[type] || []) if (!capture) listener(event);
    if (event.cancelBubble) break;
  }
  return event;
}

function harness(mobile = true) {
  const root = new Element("document"), stack = [root], ids = new Map();
  const voidTags = new Set(["meta", "link", "input", "br", "hr", "img"]);
  // Use the current markup so the dock/background/settings hierarchy cannot drift silently.
  for (const [, closing, tag, attributes] of markup.matchAll(/<(\/?)([a-z][\w-]*)\b([^>]*)>/gi)) {
    if (closing) { stack.pop(); continue; }
    const values = Object.fromEntries([...attributes.matchAll(/([\w-]+)(?:="([^"]*)")?/g)]
      .map(([, key, value]) => [key, value ?? ""]));
    const element = new Element(tag, values);
    stack.at(-1).append(element);
    if (values.id) ids.set(values.id, element);
    // Self-closing tags (such as the inline SVG brand mark) have no closing tag.
    if (!voidTags.has(tag) && !attributes.trimEnd().endsWith("/")) stack.push(element);
  }
  const element = id => { assert.ok(ids.has(id), `Missing fixture element ${id}`); return ids.get(id); };
  root.querySelector = selector => selector === "dialog[open]"
    ? [...ids.values()].find(node => node.tagName === "dialog" && node.open) || null
    : element(selector.slice(1));
  root.querySelectorAll = () => [];
  globalThis.document = root;
  globalThis.window = new Element("window");
  window.append(root); // Native key events traverse window before document during capture.
  window.matchMedia = () => ({ matches: mobile });
  window.innerHeight = 844;
  const shell = element("app-shell"), dock = element("copilot-dock");
  shell.hidden = false;
  element("dock-resizer").getClientRects = () => mobile ? [] : [{}];
  const background = shell.children.filter(node => node !== dock);
  const evidence = descendants(shell).find(node => node.parentElement.getAttribute("class") === "mobile-nav"
    && node.getAttribute("data-route") === "/app/evidence");
  assert.ok(evidence);
  const state = { workspace: { interaction: { enabled: true } },
    mapInteraction: { selectionKind: "exploratory", exploratoryPin: { longitude: -120, latitude: 35 } } };
  let route = "/app/itinerary", cancellations = 0;
  evidence.addEventListener("click", () => { route = "/app/evidence"; element("main-workspace").focus(); });
  const documentKeys = [];
  document.addEventListener("keydown", event => documentKeys.push(event.key));
  // Match app.js: Copilot binds before the document's map Escape handler.
  const controller = createCopilotController({ getState: () => state, navigate: next => { route = next; } });
  controller.bind();
  runInNewContext(`${cancelExploratoryPin}\n${mapEscapeHandler}`, { document, state,
    $: selector => document.querySelector(selector), renderMap() { cancellations++; },
    requestAnimationFrame: callback => callback() });
  const click = target => { if (!target.excluded()) dispatch(target, "click"); };
  return { controller, element, shell, dock, background, evidence, state, documentKeys,
    route: () => route, cancellations: () => cancellations,
    click, open: () => click(element("open-copilot")),
    key: (target, key, shiftKey = false) => dispatch(target, "keydown", { key, shiftKey }),
    resize(value = mobile) { mobile = value; for (const { listener } of window.listeners.resize || []) listener(); } };
}

test("mobile open excludes background navigation and focus; close restores both", () => {
  const h = harness();
  h.open();
  assert.equal(h.dock.hidden, false);
  assert.equal(h.dock.getAttribute("role"), "dialog");
  assert.equal(h.dock.getAttribute("aria-modal"), "true");
  assert.ok(h.background.every(node => node.inert));
  assert.equal(h.shell.inert, false);
  assert.equal(h.dock.inert, false);
  h.click(h.evidence);
  h.element("main-workspace").focus();
  assert.equal(h.route(), "/app/itinerary");
  assert.equal(document.activeElement, h.element("close-copilot"));
  h.click(h.element("close-copilot"));
  assert.equal(h.dock.hidden, true);
  assert.equal(h.dock.getAttribute("role"), "complementary");
  assert.equal(h.dock.getAttribute("aria-modal"), null);
  assert.ok(h.background.every(node => !node.inert));
  assert.equal(document.activeElement, h.element("open-copilot"));
  h.click(h.evidence);
  assert.equal(h.route(), "/app/evidence");
  assert.equal(document.activeElement, h.element("main-workspace"));
});

test("the dock Evidence control leaves the mobile dialog and restores the background", () => {
  const h = harness();
  h.open();
  h.click(h.element("copilot-open-evidence"));
  assert.equal(h.route(), "/app/evidence");
  assert.equal(h.dock.hidden, true);
  assert.ok(h.background.every(node => !node.inert));
});

test("a changed visual viewport keeps the dock above the keyboard", () => {
  const h = harness();
  const css = new Map(), classes = new Map();
  h.dock.style = { setProperty: (key, value) => css.set(key, value) };
  h.dock.classList = { toggle: (key, active) => classes.set(key, active) };
  h.open();
  window.visualViewport = { height: 344, offsetTop: 22 };
  h.resize();
  assert.equal(css.get("--copilot-viewport-top"), "22px");
  assert.equal(css.get("--copilot-viewport-bottom"), "478px");
  assert.equal(classes.get("has-keyboard"), true);
  window.visualViewport = { height: 844, offsetTop: 0 };
  h.resize();
  assert.equal(css.get("--copilot-viewport-bottom"), "0px");
  assert.equal(classes.get("has-keyboard"), false);
});

test("repeated semantic updates and reopen preserve pre-existing inert values", () => {
  const h = harness();
  for (let cycle = 0; cycle < 2; cycle++) {
    h.background[0].inert = cycle === 0;
    const before = h.background.map(node => node.inert);
    h.open();
    h.resize();
    h.resize();
    assert.ok(h.background.every(node => node.inert));
    h.controller.close();
    h.controller.close();
    assert.deepEqual(h.background.map(node => node.inert), before);
  }
});

test("desktop resize releases background while leaving the dock open, and mobile reapplies it", () => {
  const h = harness();
  h.background[0].inert = true;
  const before = h.background.map(node => node.inert);
  h.open();
  h.resize(false);
  assert.equal(h.dock.hidden, false);
  assert.equal(h.dock.getAttribute("role"), "complementary");
  assert.equal(h.dock.getAttribute("aria-modal"), null);
  assert.deepEqual(h.background.map(node => node.inert), before);
  h.click(h.evidence);
  assert.equal(h.route(), "/app/evidence");
  assert.equal(document.activeElement, h.element("main-workspace"));
  h.resize(true);
  assert.equal(h.dock.getAttribute("aria-modal"), "true");
  assert.ok(h.background.every(node => node.inert));
  assert.equal(document.activeElement, h.element("close-copilot"));
  h.resize();
  assert.equal(document.activeElement, h.element("close-copilot"));
  h.element("copilot-submit").focus();
  h.resize();
  h.resize();
  assert.equal(document.activeElement, h.element("copilot-submit"));
  document.activeElement = h.shell.parentElement; // Model native inert blurring background focus to body.
  h.resize();
  assert.equal(document.activeElement, h.element("close-copilot"));
  h.controller.close();
  assert.deepEqual(h.background.map(node => node.inert), before);
});

test("desktop open and hidden dock resize do not make the background modal", () => {
  const h = harness(false);
  h.open();
  assert.ok(h.background.every(node => !node.inert));
  assert.equal(h.dock.getAttribute("role"), "complementary");
  h.controller.close();
  h.resize(true);
  h.resize();
  assert.equal(h.dock.getAttribute("aria-modal"), null);
  assert.equal(h.dock.getAttribute("role"), "complementary");
  assert.ok(h.background.every(node => !node.inert));
  h.open();
  h.dock.hidden = true;
  h.resize();
  assert.equal(h.dock.getAttribute("aria-modal"), null);
  assert.ok(h.background.every(node => !node.inert));
});

test("native transcript settings keeps focus during mobile resize and owns its Escape", () => {
  const h = harness(false);
  h.open();
  const dialog = h.element("transcript-settings-dialog");
  const settings = h.element("transcript-settings-button");
  assert.notEqual(dialog.parentElement, h.shell);
  h.click(settings);
  assert.equal(dialog.open, true);
  assert.equal(dialog.excluded(), false);
  assert.equal(document.activeElement, h.element("delete-current-conversation"));
  for (const mobile of [true, true, false, true]) {
    h.resize(mobile);
    assert.equal(document.activeElement, h.element("delete-current-conversation"));
    assert.equal(dialog.excluded(), false);
  }
  const event = h.key(document.activeElement, "Escape");
  assert.equal(event.defaultPrevented, false, "Native dialog dismissal must remain available");
  assert.equal(event.cancelBubble, false);
  assert.equal(h.dock.hidden, false);
  assert.equal(h.cancellations(), 0);
  dialog.close();
  assert.equal(document.activeElement, settings);
  assert.ok(h.background.every(node => node.inert));
  h.click(settings);
  h.click(h.element("close-transcript-settings"));
  assert.equal(dialog.open, false);
  assert.equal(document.activeElement, settings);
  h.controller.close();
  assert.ok(h.background.every(node => !node.inert));
});

for (const mobile of [true, false]) {
  test(`${mobile ? "mobile" : "desktop"} dock Escape cannot clear the exploratory pin or steal opener focus`, () => {
    const h = harness(mobile);
    const pin = h.state.mapInteraction.exploratoryPin;
    h.open();
    const event = h.key(h.element("copilot-input"), "Escape");
    assert.equal(event.defaultPrevented, true);
    assert.equal(event.cancelBubble, true);
    assert.equal(h.dock.hidden, true);
    assert.equal(h.cancellations(), 0);
    assert.equal(h.state.mapInteraction.exploratoryPin, pin);
    assert.equal(h.state.mapInteraction.selectionKind, "exploratory");
    assert.deepEqual(h.documentKeys, []);
    assert.equal(document.activeElement, h.element("open-copilot"));
    assert.ok(h.background.every(node => !node.inert));
  });
}

test("hidden dock does not intercept Escape, Tab, or the underlying map handler", () => {
  const h = harness();
  h.state.mapInteraction.selectionKind = null;
  for (const key of ["Escape", "Tab"]) {
    const event = h.key(h.element("copilot-input"), key);
    assert.equal(event.defaultPrevented, false);
    assert.equal(event.cancelBubble, false);
  }
  h.state.mapInteraction.selectionKind = "exploratory";
  h.key(h.element("copilot-input"), "Escape");
  assert.equal(h.cancellations(), 1);
  assert.equal(h.state.mapInteraction.exploratoryPin, null);
  assert.equal(document.activeElement, h.element("map-edit-button"));
  assert.deepEqual(h.documentKeys, ["Escape", "Tab", "Escape"]);
});

test("only mobile boundary Tab is prevented; ordinary Tab and other keys still propagate", () => {
  const h = harness();
  h.open();
  for (const shiftKey of [false, true]) {
    const event = h.key(h.element("copilot-input"), "Tab", shiftKey);
    assert.equal(event.defaultPrevented, false);
    assert.equal(event.cancelBubble, false);
  }
  const first = h.element("copilot-open-evidence"), last = h.element("copilot-submit");
  for (const [from, to, shiftKey] of [[last, first, false], [first, last, true]]) {
    from.focus();
    const event = h.key(from, "Tab", shiftKey);
    assert.equal(event.defaultPrevented, true);
    assert.equal(event.cancelBubble, false);
    assert.equal(document.activeElement, to);
  }
  h.resize(false);
  for (const shiftKey of [false, true]) {
    const event = h.key(last, "Tab", shiftKey);
    assert.equal(event.defaultPrevented, false);
    assert.equal(event.cancelBubble, false);
  }
  const event = h.key(first, "ArrowLeft");
  assert.equal(event.defaultPrevented, false);
  assert.equal(event.cancelBubble, false);
  assert.deepEqual(h.documentKeys, ["Tab", "Tab", "Tab", "Tab", "Tab", "Tab", "ArrowLeft"]);
  assert.equal(h.cancellations(), 0);
});

test("mobile Escape from BODY after an inert background click closes only the dock", () => {
  const h = harness();
  const pin = h.state.mapInteraction.exploratoryPin;
  h.open();
  h.click(h.evidence);
  document.activeElement = h.shell.parentElement; // Actual CUA observed BODY after the blocked click.
  assert.equal(h.route(), "/app/itinerary");
  const event = h.key(document.activeElement, "Escape");
  assert.equal(event.defaultPrevented, true);
  assert.equal(event.cancelBubble, true);
  assert.equal(h.dock.hidden, true);
  assert.equal(document.activeElement === h.element("open-copilot"), true);
  assert.ok(h.background.every(node => !node.inert));
  assert.equal(h.state.mapInteraction.exploratoryPin, pin);
  assert.equal(h.cancellations(), 0);
  assert.deepEqual(h.documentKeys, []);
});

for (const shiftKey of [false, true]) {
  test(`mobile ${shiftKey ? "Shift+Tab" : "Tab"} from BODY recovers the modal boundary`, () => {
    const h = harness();
    h.open();
    h.click(h.evidence);
    document.activeElement = h.shell.parentElement;
    const event = h.key(document.activeElement, "Tab", shiftKey);
    assert.equal(event.defaultPrevented, true);
    assert.equal(event.cancelBubble, false);
    assert.equal(document.activeElement === h.element(shiftKey ? "copilot-submit" : "copilot-open-evidence"), true);
    assert.equal(h.dock.hidden, false);
    assert.equal(h.route(), "/app/itinerary");
    assert.equal(h.cancellations(), 0);
    assert.deepEqual(h.documentKeys, ["Tab"]);
  });
}

test("desktop background Escape remains owned by the map while the dock is open", () => {
  const h = harness(false);
  h.open();
  h.element("main-workspace").focus();
  const event = h.key(document.activeElement, "Escape");
  assert.equal(event.defaultPrevented, true, "The existing map handler still handles Escape");
  assert.equal(event.cancelBubble, false);
  assert.equal(h.dock.hidden, false);
  assert.equal(h.cancellations(), 1);
  assert.equal(h.state.mapInteraction.exploratoryPin, null);
  assert.equal(document.activeElement === h.element("map-edit-button"), true);
  assert.deepEqual(h.documentKeys, ["Escape"]);
});

for (const mobile of [true, false]) {
  test(`${mobile ? "mobile" : "desktop"} native dialog retains Escape and Tab ownership even from BODY`, () => {
    const h = harness(mobile);
    const pin = h.state.mapInteraction.exploratoryPin;
    h.open();
    h.click(h.element("transcript-settings-button"));
    const dialog = h.element("transcript-settings-dialog");
    document.activeElement = h.shell.parentElement;
    for (const key of ["Escape", "Tab"]) {
      const event = h.key(document.activeElement, key);
      assert.equal(event.defaultPrevented, false);
      assert.equal(event.cancelBubble, false);
      assert.equal(document.activeElement === h.shell.parentElement, true);
    }
    assert.equal(dialog.open, true);
    assert.equal(h.dock.hidden, false);
    assert.equal(h.cancellations(), 0);
    assert.equal(h.state.mapInteraction.exploratoryPin, pin);
    assert.deepEqual(h.documentKeys, ["Escape", "Tab"]);
  });
}
