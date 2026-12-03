"""Offline layout and hit testing for the Copilot dock in short phone panes."""

from pathlib import Path
from urllib.parse import urlsplit

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import Error, sync_playwright

STATIC = Path(__file__).resolve().parents[3] / "src/itinerary_system/product_app/static"
ORIGIN = "https://copilot-layout.test"
PROPOSAL = """
<article class="message message-assistant">
  <span class="avatar">C</span>
  <div>
    <strong>OpenAI Copilot</strong>
    <p>The seven-day preview starting 2026-11-16 keeps the original days and lodging,
      swaps Bixby for Point Lobos, and checks Golden Gate visitor parking, Grant Grove and all eight visit times.</p>
    <div class="copilot-proposal-list"><div class="copilot-proposal-card">
      <strong class="copilot-card-eyebrow">Typed suggestion</strong>
      <p>Check the fixed seven-day route from 2026-11-16.</p>
      <small>Suggestion only · no itinerary change has been applied.</small>
    </div></div>
    <div class="copilot-proposal-actions">
      <button type="button" data-icon="map">Show on map</button>
      <div class="copilot-proposal-action-row">
        <strong class="copilot-action-target">Check the fixed seven-day route from 2026-11-16.
          Preview compares arrival and visit times with official access hours.</strong>
        <button type="button" data-icon="preview" class="copilot-primary-action">Preview this repair</button>
        <button type="button" data-icon="done" disabled>Added to draft</button>
        <p class="copilot-proposal-note">This exact suggestion is staged. Preview will run the
          deterministic repair and independent evaluation.</p>
      </div>
      <button type="button" data-icon="compare">Compare</button>
      <button type="button" data-icon="evidence">Review evidence</button>
    </div>
  </div>
</article>
"""


@pytest.fixture(scope="module")
def layout_browser():
    with sync_playwright() as runtime:
        channel = {} if Path(runtime.chromium.executable_path).is_file() else {"channel": "chrome"}
        try:
            browser = runtime.chromium.launch(args=["--disable-background-networking"], **channel)
        except Error as error:
            if "not found" in str(error) or "Executable doesn't exist" in str(error):
                pytest.skip("Requires installed Playwright Chromium or Chrome")
            raise
        yield browser
        browser.close()


@pytest.mark.parametrize(
    ("width", "height", "keyboard_bottom"),
    [(470, 586, 0), (390, 480, 0), (390, 844, 0), (390, 844, 500), (320, 568, 0), (1360, 960, 0)],
)
def test_copilot_proposal_actions_fit_and_receive_input(layout_browser, width, height, keyboard_bottom):
    mobile = width <= 820
    context = layout_browser.new_context(
        viewport={"width": width, "height": height},
        is_mobile=mobile,
        has_touch=mobile,
        offline=True,
        service_workers="block",
    )
    try:
        assets = {
            "/": STATIC / "index.html",
            "/static/css/app.css": STATIC / "css/app.css",
            "/static/vendor/fonts/tabler-buttons-3.34.1.woff": STATIC / "vendor/fonts/tabler-buttons-3.34.1.woff",
        }

        def serve_layout(route):
            url = urlsplit(route.request.url)
            asset = assets.get(url.path) if url.netloc == "copilot-layout.test" else None
            if asset:
                route.fulfill(path=asset)
            else:
                route.abort()

        context.route("**/*", serve_layout)
        page = context.new_page()
        page.goto(ORIGIN)
        page.evaluate(
            """([proposal, keyboardBottom]) => {
                document.querySelector('#loading-screen').hidden = true;
                document.querySelector('#app-shell').hidden = false;
                const dock = document.querySelector('#copilot-dock');
                dock.hidden = false;
                if (keyboardBottom) {
                    dock.classList.add('has-keyboard');
                    dock.style.setProperty('--copilot-viewport-bottom', keyboardBottom + 'px');
                }
                document.querySelector('#context-chips').innerHTML =
                    '<span>Run: California Coast · San Francisco to Los Angeles · v1</span>' +
                    '<span>Day 2</span><span>No stop selected</span>' +
                    '<span>Segment: leg_stanford_university_main_quad_best_western_plus_yosemite_way_station_motel</span>' +
                    '<span>Revision 1</span>';
                document.querySelector('#copilot-disclosure').textContent =
                    'Before you send: visible trip context, your message, and a bounded recent conversation ' +
                    'window are sent to OpenAI. Local conversations expire after 30 days without a new turn. ' +
                    'Delete here removes the conversation and dispatch journal; separately saved test/evidence reports are not deleted.';
                document.querySelector('#copilot-lifecycle').textContent = 'Proposal ready: The seven-day preview ' +
                    'starting 2026-11-16 will keep the original days and lodging, swap only Bixby for Point Lobos, ' +
                    'and check Golden Gate visitor parking, Grant Grove and all eight visit times.';
                const log = document.querySelector('#conversation');
                log.innerHTML = proposal;
                log.addEventListener('click', event => {
                    const button = event.target.closest('button');
                    if (button) log.dataset.clicked = button.textContent;
                });
            }""",
            [PROPOSAL, keyboard_bottom],
        )
        page.evaluate("document.fonts.ready")
        conversation = page.locator("#conversation")
        log = conversation.bounding_box()
        composer = page.locator("#copilot-form").bounding_box()
        assert log and composer and log["height"] >= (120 if height == 586 and mobile else 64)
        assert page.locator(".quick-prompts").is_visible() == (not mobile or height > 600 and not keyboard_bottom)
        assert log["y"] + log["height"] <= composer["y"] + 1
        assert composer["y"] + composer["height"] <= height - keyboard_bottom + 1
        if mobile:
            assert not page.locator(".mobile-nav").is_visible()
            for selector in ("#close-copilot", "#copilot-open-evidence", "#copilot-submit"):
                hit = page.locator(selector).evaluate(
                    """node => {
                        const b = node.getBoundingClientRect();
                        return b.width >= 44 && b.height >= 44 && b.left >= 0 && b.right <= innerWidth
                            && node.contains(document.elementFromPoint(b.x + b.width / 2, b.y + b.height / 2));
                    }"""
                )
                assert hit, selector
        if not mobile:
            workspace = page.locator("#main-workspace").bounding_box()
            assert workspace and workspace["x"] + workspace["width"] <= log["x"]
        if mobile and height <= 600:
            page.mouse.move(log["x"] + log["width"] / 2, log["y"] + log["height"] / 2)
            page.mouse.wheel(0, 60)
            page.wait_for_function("document.querySelector('#conversation').scrollTop > 0")

        for label in ("Preview this repair", "Review evidence"):
            button = conversation.get_by_role("button", name=label, exact=True)
            button.evaluate("node => node.scrollIntoView({block: 'center'})")
            hit = button.evaluate(
                """node => {
                    const box = node.getBoundingClientRect();
                    const log = node.closest('#conversation').getBoundingClientRect();
                    const hitCorners = [box.left + 6, box.right - 6].every(x =>
                        [box.top + 6, box.bottom - 6].every(y => node.contains(document.elementFromPoint(x, y))));
                    return {box: box.toJSON(), log: log.toJSON(), hitCorners};
                }""",
            )
            assert hit["box"]["width"] >= 44 and hit["box"]["height"] >= 44, hit
            assert hit["box"]["top"] >= hit["log"]["top"] and hit["box"]["bottom"] <= hit["log"]["bottom"], hit
            assert hit["hitCorners"], hit
            box = button.bounding_box()
            tap = page.touchscreen.tap if mobile else page.mouse.click
            tap(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
            assert conversation.get_attribute("data-clicked") == label

        if mobile:
            textarea = page.locator("#copilot-input")
            textarea.fill("Keep the lodging")
            textarea.press("End")
            textarea.press("Shift+Enter")
            assert textarea.input_value() == "Keep the lodging\n"
    finally:
        context.close()
