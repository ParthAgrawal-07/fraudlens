"""Browser regression tests for the demo page and the analyst dashboard (FL-76).

They drive Chromium through Playwright against the real app (fixture student, fakeredis)
served by uvicorn on a loopback port. Marked ``browser``: ``make test-browser`` runs them,
and the ``browser`` CI job installs Chromium for them. Without Playwright or Chromium they
skip.
"""

from __future__ import annotations

import os
import re
import socket
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import fakeredis
import pytest
import uvicorn

from fraudlens.adapters.redis_audit_log import RedisAuditLog
from fraudlens.adapters.redis_cases import RedisCaseStore
from fraudlens.adapters.redis_errors import RedisErrorTracker
from fraudlens.adapters.redis_flags import RedisFlagStore
from fraudlens.adapters.redis_idempotency import RedisIdempotencyStore
from fraudlens.adapters.redis_score_log import RedisScoreLog
from fraudlens.adapters.redis_sessions import RedisSessionStore
from fraudlens.api.app import create_app
from fraudlens.api.assets import ASSETS
from fraudlens.core.access import AccessPolicy, KeyRing, generate_key, hash_key
from fraudlens.core.flags import DIRECT_REASONS, FeatureFlags, catalogue
from fraudlens.core.scoring import ScoringService
from fraudlens.core.twostep import TwoStep, code_at, new_secret
from tests.serving.conftest import ServiceFactory

pytestmark = pytest.mark.browser
sync_api = pytest.importorskip("playwright.sync_api")

KEY = generate_key()
SPEC = f"ops:admin:{hash_key(KEY)}"
WIDTHS = [320, 390, 768, 1280]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _serve(app: Any) -> Iterator[str]:
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("uvicorn did not start")
        time.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(10)


def _factory(make_service: ServiceFactory) -> Callable[[], ScoringService]:
    redis = fakeredis.FakeRedis(decode_responses=True)

    def make() -> ScoringService:
        service = make_service()
        service.score_log = RedisScoreLog(redis, "scores")
        return service

    return make


@pytest.fixture(scope="module")
def browser() -> Iterator[Any]:
    with sync_api.sync_playwright() as playwright:
        try:
            chromium = playwright.chromium.launch()
        except Exception as error:
            if os.environ.get("FRAUDLENS_REQUIRE_BROWSER"):
                raise  # CI installed Chromium: a launch failure is a failure, not a skip
            pytest.skip(f"Chromium is not installed: {error}")
        yield chromium
        chromium.close()


@pytest.fixture
def open_url(make_service: ServiceFactory) -> Iterator[str]:
    redis = fakeredis.FakeRedis(decode_responses=True)
    app = create_app(
        _factory(make_service),
        audit=RedisAuditLog(redis, "audit"),
        cases=RedisCaseStore(redis, "t"),
        idempotency=RedisIdempotencyStore(redis, "t"),
    )
    yield from _serve(app)


@pytest.fixture
def secured_url(make_service: ServiceFactory) -> Iterator[str]:
    policy = AccessPolicy(required=True, keyring=KeyRing.parse(SPEC))
    yield from _serve(create_app(_factory(make_service), access=policy))


def _go_ahead(page: Any) -> None:
    """Close the toast that offers an undo, which sends the change now (FL-93)."""
    toast = page.locator(".toast", has=page.get_by_role("button", name="Undo"))
    toast.get_by_role("button", name="Dismiss").click()


def _no_horizontal_scroll(page: Any) -> None:
    overflow = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    assert overflow <= 1, f"page scrolls sideways by {overflow}px"


@pytest.mark.parametrize("width", WIDTHS)
def test_demo_scores_a_payment_and_lists_it(browser: Any, open_url: str, width: int) -> None:
    page = browser.new_page(viewport={"width": width, "height": 900})
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(open_url + "/")
    sync_api.expect(page.locator("#health")).to_have_attribute("data-ready", "true")
    assert page.locator("#key-field").is_hidden()
    page.fill("#amount", "1250")
    page.click("#submit")
    sync_api.expect(page.locator("#risk")).to_have_text(re.compile(r"%$"))
    sync_api.expect(page.locator("#status")).to_have_text(re.compile("approve|review|block"))
    sync_api.expect(page.locator("#recent tr")).to_have_count(1)
    assert page.locator("#empty").is_hidden()
    _no_horizontal_scroll(page)
    assert errors == []
    page.close()


def test_demo_rejects_an_invalid_amount_without_calling_the_api(
    browser: Any, open_url: str
) -> None:
    page = browser.new_page()
    calls: list[str] = []
    page.on("request", lambda r: calls.append(r.url) if "/v1/score" in r.url else None)
    page.goto(open_url + "/")
    page.fill("#amount", "-5")
    page.click("#submit")
    page.wait_for_timeout(300)
    assert calls == []
    assert page.locator("#amount").evaluate("e => e.validity.valid") is False
    page.close()


def test_demo_reports_a_failed_request(browser: Any, open_url: str) -> None:
    page = browser.new_page()
    page.route("**/v1/score", lambda route: route.fulfill(status=503, body="{}"))
    page.goto(open_url + "/")
    page.click("#submit")
    sync_api.expect(page.locator("#status")).to_have_text("HTTP 503")
    sync_api.expect(page.locator("#recent tr")).to_have_count(0)
    page.close()


def test_demo_retries_a_lost_answer_without_scoring_twice(browser: Any, open_url: str) -> None:
    """FL-83: the server scored the payment but the answer never arrived."""
    page = browser.new_page()
    sent: list[int] = []

    def lose_the_first(route: Any) -> None:
        answer = route.fetch()
        sent.append(answer.status)
        if len(sent) == 1:
            route.abort()
        else:
            assert answer.headers.get("idempotency-replayed") == "true"
            route.fulfill(response=answer)

    page.route("**/v1/score", lose_the_first)
    page.goto(open_url + "/")
    page.click("#submit")
    sync_api.expect(page.locator("#risk")).to_have_text(re.compile(r"%$"))
    assert sent == [200, 200]
    page.close()


def test_demo_asks_for_a_key_when_auth_is_on(browser: Any, secured_url: str) -> None:
    page = browser.new_page()
    page.goto(secured_url + "/")
    assert page.locator("#key-field").is_visible()
    page.click("#submit")
    sync_api.expect(page.locator("#status")).to_have_text("HTTP 401")
    page.fill("#api-key", KEY)
    page.click("#submit")
    sync_api.expect(page.locator("#risk")).to_have_text(re.compile(r"%$"))
    curl = page.locator("#curl").text_content() or ""  # inside a closed <details>
    assert "Bearer $FRAUDLENS_API_KEY" in curl
    page.close()


@pytest.mark.parametrize("width", [390, 1280])
def test_dashboard_search_case_and_resolution(browser: Any, open_url: str, width: int) -> None:
    page = browser.new_page(viewport={"width": width, "height": 900})
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(open_url + "/")
    page.fill("#amount", "980")
    page.click("#submit")
    sync_api.expect(page.locator("#recent tr")).to_have_count(1)

    page.goto(open_url + "/dashboard")
    sync_api.expect(page.locator("#totals strong").first).to_be_visible()
    page.click("#search button[type=submit]")
    rows = page.locator("#results tr")
    sync_api.expect(rows).to_have_count(1)
    sync_api.expect(rows.first).to_contain_text("$980.00")
    rows.first.get_by_role("button", name="Open case").click()
    sync_api.expect(page.locator("#detail-title")).to_contain_text("open")
    sync_api.expect(page.locator("#cases tr")).to_have_count(1)
    page.fill("#c-note", "Cardholder confirmed fraud")
    page.get_by_role("button", name="Confirm fraud").click()
    _go_ahead(page)
    sync_api.expect(page.locator("#detail-title")).to_contain_text("closed")
    sync_api.expect(page.locator("#notes li")).to_contain_text("Cardholder confirmed fraud")
    assert page.get_by_role("button", name="Confirm fraud").is_disabled()
    _no_horizontal_scroll(page)
    assert errors == []
    page.close()


def test_dashboard_says_when_the_api_cannot_be_reached(browser: Any, open_url: str) -> None:
    page = browser.new_page()
    page.route("**/v1/**", lambda route: route.abort())
    page.goto(open_url + "/dashboard")
    sync_api.expect(page.locator("#error")).to_contain_text("cannot be reached")
    page.close()


# ---------------------------------------------------------------- FL-89: dashboard behaviour

SHIFTS = """() => new Promise(done => new PerformanceObserver(list => done(list.getEntries()
  .filter(e => !e.hadRecentInput).reduce((sum, e) => sum + e.value, 0)))
  .observe({type: "layout-shift", buffered: true}) || setTimeout(() => done(0), 500))"""


def _score(page: Any, url: str, count: int, **changes: Any) -> None:
    for i in range(count):
        body = {"transaction_id": 1000 + i, "user_key": "cust-1", "amount": 20 + i, **changes}
        assert page.request.post(url + "/v1/score", data=body).ok


def test_dashboard_says_what_to_do_when_there_is_nothing(browser: Any, open_url: str) -> None:
    page = browser.new_page()
    page.goto(open_url + "/dashboard")
    sync_api.expect(page.locator("#results")).to_contain_text("No payments scored yet")
    sync_api.expect(page.locator("#cases")).to_contain_text("No open cases")
    sync_api.expect(page.locator("#chart-empty")).to_contain_text("No payments scored in")
    _score(page, open_url, 1)
    page.fill("#f-user", "nobody")
    sync_api.expect(page.locator("#results")).to_contain_text("No match")
    page.get_by_role("button", name="Clear the filters").click()
    sync_api.expect(page.locator("#results")).to_contain_text("cust-1")
    assert page.input_value("#f-user") == ""
    page.close()


def test_dashboard_waits_for_a_key_before_asking(browser: Any, secured_url: str) -> None:
    page = browser.new_page()
    calls: list[str] = []
    page.on("request", lambda r: calls.append(r.url) if "/v1/" in r.url else None)
    page.goto(secured_url + "/dashboard")
    sync_api.expect(page.locator("#results")).to_contain_text("Enter your API key")
    assert page.locator("#error").is_hidden()
    assert calls == []
    page.fill("#api-key", KEY)
    page.locator("#api-key").blur()
    sync_api.expect(page.locator("#results")).to_contain_text("No payments scored yet")
    page.close()


def test_dashboard_searches_once_when_typing_pauses(browser: Any, open_url: str) -> None:
    page = browser.new_page()
    _score(page, open_url, 1)
    page.goto(open_url + "/dashboard")
    sync_api.expect(page.locator("#results")).to_contain_text("cust-1")
    calls: list[str] = []
    page.on("request", lambda r: calls.append(r.url) if "/v1/transactions" in r.url else None)
    page.locator("#f-user").press_sequentially("someone-else", delay=20)
    sync_api.expect(page.locator("#results")).to_contain_text("No match")
    assert len(calls) == 1
    assert "user_key=someone-else" in calls[0]
    page.close()


def test_dashboard_holds_the_space_of_what_is_loading(browser: Any, open_url: str) -> None:
    page = browser.new_page(viewport={"width": 1280, "height": 1400})
    _score(page, open_url, 12)
    waiting: list[Any] = []
    page.route("**/v1/**", waiting.append)
    page.goto(open_url + "/dashboard")
    sync_api.expect(page.locator("#results .bar").first).to_be_visible()
    sync_api.expect(page.locator("#cases .bar").first).to_be_visible()
    for route in waiting:
        route.continue_()
    sync_api.expect(page.locator("#results tr")).to_have_count(12)
    sync_api.expect(page.locator(".bar")).to_have_count(0)
    assert page.evaluate(SHIFTS) < 0.02
    page.close()


def test_dashboard_loads_older_transactions(browser: Any, open_url: str) -> None:
    page = browser.new_page()
    _score(page, open_url, 53)
    page.goto(open_url + "/dashboard")
    rows = page.locator("#results tr")
    sync_api.expect(rows).to_have_count(50)
    page.locator("#results-more").click()
    sync_api.expect(rows).to_have_count(53)
    sync_api.expect(rows.last).to_contain_text("$20.00")
    assert page.locator("#results-more").is_hidden()
    page.close()


def test_dashboard_shows_a_note_at_once_and_takes_it_back(browser: Any, open_url: str) -> None:
    page = browser.new_page()
    _score(page, open_url, 1)
    page.goto(open_url + "/dashboard")
    page.get_by_role("button", name="Open case").click()
    sync_api.expect(page.locator("#detail-title")).to_contain_text("open")

    waiting: list[Any] = []
    page.route("**/v1/cases/*", waiting.append)
    page.fill("#c-note", "Called the cardholder")
    page.click("[data-action=save]")
    sync_api.expect(page.locator("#notes li")).to_have_text("Saving · you: Called the cardholder")
    assert page.input_value("#c-note") == ""
    waiting.pop().continue_()
    sync_api.expect(page.locator("#notes .saving")).to_have_count(0)
    sync_api.expect(page.locator("#notes li")).to_contain_text("Called the cardholder")

    page.fill("#c-note", "Second note")
    page.click("[data-action=save]")
    sync_api.expect(page.locator("#notes li")).to_have_count(2)
    # The page asks three more times before it gives up (FL-102).
    page.route("**/v1/cases/*", lambda route: route.fulfill(status=503, body="{}"))
    waiting.pop().fulfill(status=503, body="{}")
    sync_api.expect(page.locator("#notes li")).to_have_count(1)
    sync_api.expect(page.locator("#error")).to_contain_text("HTTP 503")
    assert page.input_value("#c-note") == "Second note"
    page.unroute("**/v1/cases/*")
    page.click("[data-action=save]")
    sync_api.expect(page.locator("#notes li")).to_have_count(2)
    sync_api.expect(page.locator("#notes .saving")).to_have_count(0)
    page.close()


def test_a_resolution_waits_for_the_server(browser: Any, open_url: str) -> None:
    """It records the payment's label, so the page never shows it before it is true."""
    page = browser.new_page()
    _score(page, open_url, 1)
    page.goto(open_url + "/dashboard")
    page.get_by_role("button", name="Open case").click()
    sync_api.expect(page.locator("#detail-title")).to_contain_text("open")
    waiting: list[Any] = []
    page.route("**/v1/cases/*", waiting.append)
    page.get_by_role("button", name="Confirm fraud").click()
    sync_api.expect(page.get_by_role("button", name="Confirm fraud")).to_be_disabled()
    assert waiting == []  # FL-93: it can still be undone
    _go_ahead(page)
    page.wait_for_timeout(200)
    sync_api.expect(page.locator("#detail-title")).to_contain_text("open")
    waiting.pop().continue_()
    sync_api.expect(page.locator("#detail-title")).to_contain_text("closed")
    sync_api.expect(page.locator("#cases")).to_contain_text("No open cases")
    page.close()


def test_pages_cross_fade_only_when_motion_is_welcome(browser: Any, open_url: str) -> None:
    for path in ("/", "/dashboard"):
        page = browser.new_page()
        page.goto(open_url + path)
        address = page.locator("link[rel=stylesheet]").last.get_attribute("href")
        css = page.request.get(open_url + address).text()
        assert "@media (prefers-reduced-motion:no-preference)" in css
        assert "@view-transition{navigation:auto}" in css
        page.close()


# ---------------------------------------------------------------- FL-92: page files

CDN = "https://cdn.example/fraudlens@abc/"


@pytest.fixture
def cdn_url(make_service: ServiceFactory) -> Iterator[str]:
    yield from _serve(create_app(_factory(make_service), asset_cdn=CDN))


def test_a_page_loads_only_its_own_files(browser: Any, open_url: str) -> None:
    page = browser.new_page()
    files: list[str] = []
    page.on(
        "request", lambda r: files.append(r.url.rsplit("/", 1)[1]) if "/assets/" in r.url else None
    )
    page.goto(open_url + "/")
    sync_api.expect(page.locator("#health")).to_have_attribute("data-ready", "true")
    assert files
    assert not [name for name in files if name.startswith("dashboard")]
    page.close()


def test_pages_use_the_cdn_copy(browser: Any, cdn_url: str) -> None:
    page = browser.new_page()
    served: list[str] = []

    def cdn(route: Any) -> None:
        name = route.request.url.removeprefix(CDN)
        served.append(name)
        route.fulfill(
            body=ASSETS[name].body,
            headers={
                "content-type": ASSETS[name].media_type,
                "access-control-allow-origin": "*",
            },
        )

    page.route(CDN + "**", cdn)
    page.goto(cdn_url + "/")
    sync_api.expect(page.locator("#health")).to_have_attribute("data-ready", "true")
    assert "landing.js" in served
    assert "assets=own" not in page.url
    page.close()


@pytest.mark.parametrize("trouble", ["unreachable", "altered"])
def test_a_cdn_in_trouble_does_not_break_a_page(browser: Any, cdn_url: str, trouble: str) -> None:
    page = browser.new_page()
    page.add_init_script("window.altered = false")

    def cdn(route: Any) -> None:
        if trouble == "unreachable":
            route.abort()
        else:
            route.fulfill(
                body="window.altered = true",
                headers={"content-type": "text/javascript", "access-control-allow-origin": "*"},
            )

    page.route(CDN + "**", cdn)
    page.goto(cdn_url + "/dashboard")
    page.wait_for_url("**/dashboard?assets=own")
    sync_api.expect(page.locator("#cases")).not_to_be_empty()
    assert page.evaluate("window.altered") is False
    page.close()


@pytest.mark.parametrize("path", ["/", "/dashboard"])
def test_the_security_policy_stops_injected_code_only(
    browser: Any, open_url: str, path: str
) -> None:
    """FL-99: the page itself breaks no rule, and a script put into it does not run."""
    page = browser.new_page()
    page.add_init_script(
        "window.refused = []; addEventListener('securitypolicyviolation',"
        " e => refused.push(e.effectiveDirective))"
    )
    page.goto(open_url + path)
    page.get_by_role("button", name="Dark mode").click()
    if path == "/":
        page.fill("#amount", "1250")
        page.click("#submit")
        sync_api.expect(page.locator("#risk")).to_contain_text("%")
    else:
        sync_api.expect(page.locator("#cases")).not_to_have_attribute("aria-busy", "true")
    assert page.evaluate("refused") == []
    page.evaluate(
        """() => {
          const script = document.createElement("script");
          script.textContent = "window.injected = true";
          document.body.append(script);
          const image = "<img src='data:,' onerror='window.injected = true'>";
          document.body.insertAdjacentHTML("beforeend", image);
        }"""
    )
    page.wait_for_timeout(200)
    assert page.evaluate("window.injected") is None
    assert "script-src-elem" in page.evaluate("refused")
    page.close()


# ------------------------------------------- FL-93: dark mode, toasts, field errors, undo


@pytest.mark.parametrize("path", ["/", "/dashboard"])
def test_dark_mode_follows_the_system_until_it_is_chosen(
    browser: Any, open_url: str, path: str
) -> None:
    context = browser.new_context(color_scheme="dark")
    page = context.new_page()
    page.goto(open_url + path)
    background = "getComputedStyle(document.body).backgroundColor"
    dark, light = "rgb(12, 19, 34)", "rgb(245, 247, 252)"
    button = page.get_by_role("button", name="Dark mode")
    assert page.evaluate(background) == dark
    sync_api.expect(button).to_have_attribute("aria-pressed", "true")
    button.click()
    assert page.evaluate(background) == light
    sync_api.expect(button).to_have_attribute("aria-pressed", "false")
    page.reload()  # the choice is kept, for the other page too
    assert page.evaluate(background) == light
    page.goto(open_url + ("/dashboard" if path == "/" else "/"))
    assert page.evaluate(background) == light
    context.close()


def test_the_form_says_what_is_wrong_under_the_field(browser: Any, open_url: str) -> None:
    page = browser.new_page()
    page.goto(open_url + "/")
    error = page.locator("#amount-error")
    for value, words in (
        ("", "Enter an amount."),
        ("-5", "Enter 0 or more."),
        ("1.234", "Use at most two decimals."),
    ):
        page.fill("#amount", value)
        page.click("#submit")
        sync_api.expect(error).to_have_text(words)
        assert page.evaluate("document.activeElement.id") == "amount"
        assert "amount-error" in (page.locator("#amount").get_attribute("aria-describedby") or "")
    page.fill("#amount", "12")
    sync_api.expect(error).to_have_count(0)
    page.click("#submit")
    sync_api.expect(page.locator("#risk")).to_have_text(re.compile(r"%$"))
    page.close()


def test_the_form_shows_what_the_api_refused(browser: Any, open_url: str) -> None:
    page = browser.new_page()
    page.goto(open_url + "/")
    page.fill("#amount", "1" + "0" * 200)  # a valid number that the API finds too large
    page.route(
        "**/v1/score",
        lambda route: route.fulfill(
            status=422,
            content_type="application/problem+json",
            json={"errors": [{"loc": ["body", "amount"], "msg": "Input is too large"}]},
        ),
    )
    page.click("#submit")
    sync_api.expect(page.locator("#amount-error")).to_have_text("Input is too large.")
    page.close()


def test_a_wrong_key_is_marked_on_both_pages(browser: Any, secured_url: str) -> None:
    page = browser.new_page()
    page.goto(secured_url + "/")
    page.click("#submit")
    sync_api.expect(page.locator("#api-key-error")).to_have_text("Enter your API key.")
    page.goto(secured_url + "/dashboard")
    page.fill("#api-key", "flk_wrong")
    page.locator("#api-key").blur()
    sync_api.expect(page.locator("#api-key-error")).to_have_text("This key is not valid.")
    page.close()


def test_closing_a_case_can_be_undone(browser: Any, open_url: str) -> None:
    page = browser.new_page()
    _score(page, open_url, 1)
    page.goto(open_url + "/dashboard")
    page.get_by_role("button", name="Open case").click()
    sync_api.expect(page.locator("#messages")).to_contain_text("opened")
    changes: list[str] = []
    page.on("request", lambda r: changes.append(r.method) if r.method == "PATCH" else None)
    page.fill("#c-note", "Not sure yet")
    page.get_by_role("button", name="Confirm fraud").click()
    sync_api.expect(page.locator("#messages")).to_contain_text("closes as fraud")
    page.get_by_role("button", name="Undo").click()
    sync_api.expect(page.get_by_role("button", name="Confirm fraud")).to_be_enabled()
    assert page.input_value("#c-note") == "Not sure yet"
    page.wait_for_timeout(300)
    assert changes == []
    page.close()


def test_closing_a_case_goes_ahead_when_the_time_is_up(browser: Any, open_url: str) -> None:
    page = browser.new_page()
    _score(page, open_url, 1)
    page.clock.install()
    page.goto(open_url + "/dashboard")
    page.get_by_role("button", name="Open case").click()
    sync_api.expect(page.locator("#detail-title")).to_contain_text("open")
    page.get_by_role("button", name="Mark legitimate").click()
    page.mouse.move(1, 1)
    page.clock.run_for(5500)
    sync_api.expect(page.locator("#detail-title")).to_contain_text("open")
    page.clock.run_for(1000)
    sync_api.expect(page.locator("#detail-title")).to_contain_text("closed")
    page.close()


def test_leaving_the_page_does_not_lose_a_waiting_change(browser: Any, open_url: str) -> None:
    page = browser.new_page()
    _score(page, open_url, 1)
    page.goto(open_url + "/dashboard")
    page.get_by_role("button", name="Open case").click()
    sync_api.expect(page.locator("#detail-title")).to_contain_text("open")
    page.get_by_role("button", name="Confirm fraud").click()
    page.goto(open_url + "/")
    deadline = time.monotonic() + 5
    closed: list[Any] = []
    while not closed and time.monotonic() < deadline:
        closed = page.request.get(open_url + "/v1/cases?status=closed").json()["cases"]
    assert [c["resolution"] for c in closed] == ["fraud"]
    page.close()


def test_a_reset_and_cleared_filters_can_be_undone(browser: Any, open_url: str) -> None:
    page = browser.new_page()
    page.goto(open_url + "/")
    page.fill("#amount", "77")
    page.select_option("#device", "mobile")
    page.click("#reset")
    sync_api.expect(page.locator("#amount")).to_have_value("49.99")
    page.get_by_role("button", name="Undo").click()
    sync_api.expect(page.locator("#amount")).to_have_value("77")
    sync_api.expect(page.locator("#device")).to_have_value("mobile")

    _score(page, open_url, 1)
    page.goto(open_url + "/dashboard")
    page.fill("#f-user", "nobody")
    page.get_by_role("button", name="Clear the filters").click()
    sync_api.expect(page.locator("#results")).to_contain_text("cust-1")
    page.get_by_role("button", name="Undo").click()
    sync_api.expect(page.locator("#f-user")).to_have_value("nobody")
    sync_api.expect(page.locator("#results")).to_contain_text("No match")
    page.close()


# ---------------------------------------------------------------- FL-94: second factor


@pytest.fixture
def two_step_url(make_service: ServiceFactory) -> Iterator[tuple[str, str]]:
    redis = fakeredis.FakeRedis(decode_responses=True)
    policy = AccessPolicy(required=True, keyring=KeyRing.parse(SPEC))
    secret = new_secret()
    two_step = TwoStep(policy.keyring, {"ops": secret}, RedisSessionStore(redis, "t"))
    app = create_app(
        _factory(make_service),
        access=policy,
        cases=RedisCaseStore(redis, "t"),
        two_step=two_step,
    )
    for url in _serve(app):
        yield url, secret


def test_signing_in_with_a_key_and_a_code(browser: Any, two_step_url: tuple[str, str]) -> None:
    url, secret = two_step_url
    page = browser.new_page()
    page.goto(url + "/dashboard")
    sync_api.expect(page.locator("#code")).to_be_hidden()
    page.fill("#api-key", KEY)
    page.locator("#api-key").blur()
    sync_api.expect(page.locator("#code")).to_be_focused()
    sync_api.expect(page.locator("#cases")).to_contain_text("Enter your code")
    page.fill("#code", "12")
    page.get_by_role("button", name="Sign in").click()
    sync_api.expect(page.locator("#code-error")).to_contain_text("6 digits")
    page.fill("#code", "000000")
    page.get_by_role("button", name="Sign in").click()
    sync_api.expect(page.locator("#code-error")).to_contain_text("key or the code is not right")
    page.fill("#code", code_at(secret, int(time.time() // 30)))
    page.keyboard.press("Enter")
    sync_api.expect(page.locator("#signed-in-as")).to_contain_text("ops (admin)")
    sync_api.expect(page.locator("#cases")).to_contain_text("No open cases")
    kept = page.evaluate("JSON.stringify(sessionStorage)")
    assert KEY not in kept

    page.get_by_text("Signed-in devices").click()  # FL-104
    sync_api.expect(page.locator("#device-list")).to_contain_text("Chrome on")
    sync_api.expect(page.locator("#device-list")).to_contain_text("This device")

    page.goto(url + "/")  # the session also scores, in this tab
    page.click("#submit")
    sync_api.expect(page.locator("#risk")).to_have_text(re.compile(r"%$"))
    page.goto(url + "/dashboard")
    page.get_by_role("button", name="Sign out").click()
    sync_api.expect(page.locator("#cases")).to_contain_text("Enter your API key")
    assert "fls_" not in page.evaluate("JSON.stringify(sessionStorage)")
    assert page.evaluate("sessionStorage.getItem('fraudlens-place')") is None  # FL-103
    page.close()


# ---------------------------------------------------------------- FL-96: error tracking


def test_a_script_error_reaches_the_admins_list(browser: Any, make_service: ServiceFactory) -> None:
    redis = fakeredis.FakeRedis(decode_responses=True)
    app = create_app(
        _factory(make_service),
        cases=RedisCaseStore(redis, "t"),
        errors=RedisErrorTracker(redis, "t"),
    )
    for url in _serve(app):
        page = browser.new_page()
        page.goto(url + "/")
        with page.expect_response("**/v1/client-errors") as sent:
            page.evaluate("setTimeout(() => { null.amount; })")
        assert sent.value.status == 204
        with page.expect_response("**/v1/client-errors"):
            page.evaluate("void Promise.reject(new RangeError('too many'))")

        page.goto(url + "/dashboard")
        errors = page.locator("#error-list")
        page.locator("#errors summary").first.click()
        sync_api.expect(errors.locator(".fault")).to_have_count(2)
        sync_api.expect(errors).to_contain_text("RangeError: too many")
        sync_api.expect(errors).to_contain_text("TypeError")
        errors.get_by_role("button", name="Mark as fixed").first.click()
        sync_api.expect(errors.locator(".fault")).to_have_count(1)
        page.close()


def test_an_admin_turns_a_feature_flag_and_undoes_it(
    browser: Any, make_service: ServiceFactory
) -> None:
    redis = fakeredis.FakeRedis(decode_responses=True)
    flags = FeatureFlags(catalogue(direct_reasons=False), RedisFlagStore(redis, "t"))
    app = create_app(_factory(make_service), cases=RedisCaseStore(redis, "t"), flags=flags)
    for url in _serve(app):
        page = browser.new_page()
        page.goto(url + "/dashboard")
        page.locator("#flags summary").click()
        choice = page.get_by_label(DIRECT_REASONS)
        sync_api.expect(choice).to_have_value("0")
        choice.select_option("25")
        sync_api.expect(page.locator("#flag-list")).to_contain_text("Default: Off")
        assert flags.share(DIRECT_REASONS) == 0.25

        page.get_by_role("button", name="Undo").click()
        sync_api.expect(page.get_by_role("button", name="Back to the default")).to_have_count(0)
        sync_api.expect(choice).to_have_value("0")
        assert flags.change(DIRECT_REASONS) is None
        page.close()


# ---------------------------------------------------------------- FL-102: asking again


def test_a_page_asks_again_while_the_api_restarts(browser: Any, open_url: str) -> None:
    """A lost connection, a proxy's 502 and a full instance pass without a word to the user."""
    page = browser.new_page()
    _score(page, open_url, 1)
    asked: list[float] = []

    def restarting(route: Any) -> None:
        asked.append(time.monotonic())
        if len(asked) == 1:
            route.abort()
        elif len(asked) == 2:
            route.fulfill(status=502, body="Bad gateway")
        elif len(asked) == 3:
            route.fulfill(status=503, headers={"retry-after": "1"}, body="{}")
        else:
            route.continue_()

    page.route("**/v1/transactions*", restarting)
    page.goto(open_url + "/dashboard")
    sync_api.expect(page.get_by_role("button", name="Open case")).to_have_count(1)
    assert len(asked) == 4
    assert asked[3] - asked[2] >= 0.95  # as long as Retry-After said
    assert page.locator("#error").count() == 0
    page.close()


def test_a_page_repeats_only_what_is_safe_to_repeat(browser: Any, open_url: str) -> None:
    page = browser.new_page()
    page.goto(open_url + "/dashboard")
    sync_api.expect(page.locator("#results")).to_have_attribute("aria-busy", "false")
    sent: list[str] = []

    answer: dict[str, Any] = {"status": 503}

    def reply(route: Any) -> None:
        sent.append(route.request.headers.get("idempotency-key", ""))
        route.fulfill(body="{}", **answer)

    page.route("**/v1/try", reply)
    asking = """options => ask("/v1/try", options).then(r => r.status)"""
    assert page.evaluate(asking, {"method": "POST"}) == 503
    assert sent == [""]
    sent.clear()
    keyed = {"method": "POST", "headers": {"idempotency-key": "k1"}}
    assert page.evaluate(asking, keyed) == 503
    assert sent == ["k1"] * 4
    # A long Retry-After is told to the user, not waited out; a refusal is final.
    for final in ({"status": 429, "headers": {"retry-after": "30"}}, {"status": 409}):
        sent.clear()
        answer.clear()
        answer.update(final)
        assert page.evaluate(asking, {}) == final["status"]
        assert len(sent) == 1
    page.close()


# ---------------------------------------------------------------- FL-103: contrast, keys, place

CONTRAST = """([front, behind]) => {
  const light = color => {
    const c = document.createElement("canvas").getContext("2d");
    c.fillStyle = color;
    c.fillRect(0, 0, 1, 1);
    const [r, g, b] = [...c.getImageData(0, 0, 1, 1).data].slice(0, 3)
      .map(v => v / 255).map(v => v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  };
  const probe = document.createElement("span");
  document.body.append(probe);
  const [high, low] = [front, behind].map(name => {
    probe.style.color = "var(" + name + ")";
    return light(getComputedStyle(probe).color);
  }).sort((a, b) => b - a);
  probe.remove();
  return (high + 0.05) / (low + 0.05);
}"""


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_colors_stand_out_from_what_they_are_on(browser: Any, open_url: str, scheme: str) -> None:
    """WCAG 2.2: 4.5 to 1 for words, 3 to 1 for edges, the focus ring and the chart."""
    page = browser.new_page(color_scheme=scheme)
    page.goto(open_url + "/dashboard")
    pairs = [("--ink", "--surface", 4.5), ("--muted", "--surface", 4.5), ("--muted", "--page", 4.5)]
    pairs += [("--link", "--surface", 4.5), ("--link", "--quiet", 4.5), ("--ink", "--quiet", 4.5)]
    pairs += [(f"--{tone}", f"--{tone}-bg", 4.5) for tone in ("good", "warn", "bad")]
    pairs += [(name, "--surface", 3) for name in ("--field-edge", "--focus")]
    pairs += [("--focus", "--page", 3), ("--focus", "--quiet", 3)]
    pairs += [("--chart-review", "--sunken", 3), ("--chart-block", "--sunken", 3)]
    for front, behind, least in pairs:
        found = page.evaluate(CONTRAST, [front, behind])
        assert found >= least, f"{front} on {behind} is {found:.2f} to 1"
    page.close()


def test_the_dashboard_works_from_the_keyboard(browser: Any, open_url: str) -> None:
    page = browser.new_page()
    _score(page, open_url, 1)
    # Someone who was here before; a new visitor has the offer of the tour first (FL-108).
    page.add_init_script("localStorage.setItem('fraudlens-tour', 'done')")
    page.goto(open_url + "/dashboard")
    page.keyboard.press("Tab")
    skip = page.get_by_role("link", name="Skip to the content")
    sync_api.expect(skip).to_be_focused()
    sync_api.expect(skip).to_be_in_viewport()
    page.keyboard.press("Enter")
    sync_api.expect(page.locator("main")).to_be_focused()
    page.keyboard.press("Tab")
    sync_api.expect(page.locator("#hours")).to_be_focused()

    title = page.locator("#detail-title")
    page.get_by_role("button", name="Open case for transaction 1000").press("Enter")
    sync_api.expect(title).to_be_focused()
    page.locator("#hours").focus()
    page.get_by_role("button", name=re.compile("^View case ")).press("Enter")
    sync_api.expect(title).to_be_focused()
    # Its buttons go off while the change waits; the focus stays by the case.
    page.locator("[data-resolve=legitimate]").press("Enter")
    sync_api.expect(title).to_be_focused()
    page.close()


def test_buttons_answer_the_pointer(browser: Any, open_url: str) -> None:
    page = browser.new_page()
    page.goto(open_url + "/dashboard")
    search = page.get_by_role("button", name="Search")
    look = "e => { const s = getComputedStyle(e); return [s.backgroundColor, s.filter]; }"
    rest = search.evaluate(look)
    search.hover()
    over = search.evaluate(look)
    page.mouse.down()
    pressed = search.evaluate(look)
    page.mouse.up()
    assert rest[0] != over[0]
    assert over[1] != pressed[1]
    page.close()


def test_a_reload_comes_back_to_the_same_place(browser: Any, open_url: str) -> None:
    page = browser.new_page(viewport={"width": 1280, "height": 500})
    _score(page, open_url, 60)
    page.goto(open_url + "/dashboard")
    rows = page.locator("#results tr")
    page.fill("#f-user", "cust-1")
    page.click("#search button")
    page.click("#results-more")
    sync_api.expect(rows).to_have_count(60)
    page.get_by_role("button", name="Open case for transaction 1050").click()
    title = page.locator("#detail-title")
    sync_api.expect(title).to_contain_text("1050")
    page.select_option("#hours", "168")
    page.locator(".table.fixed").evaluate("e => { e.scrollTop = 900; }")
    page.evaluate("scrollTo({top: 640, behavior: 'instant'})")

    page.reload()
    sync_api.expect(rows).to_have_count(60)
    sync_api.expect(title).to_contain_text("1050")
    page.wait_for_function("keepPlace")
    assert page.input_value("#f-user") == "cust-1"
    assert page.input_value("#hours") == "168"
    assert page.locator(".table.fixed").evaluate("e => e.scrollTop") == 900
    assert page.evaluate("scrollY") == pytest.approx(640, abs=1)

    page.goto(open_url + "/")
    page.go_back()
    sync_api.expect(rows).to_have_count(60)
    page.goto(open_url + "/")
    page.goto(open_url + "/dashboard")  # a new visit starts clean
    sync_api.expect(rows).to_have_count(50)
    assert page.input_value("#f-user") == ""
    page.close()


# ---------------------------------------------------------------- FL-107: quick pages


def _dashboard(browser: Any, url: str, **context: Any) -> Any:
    page = browser.new_context(viewport={"width": 1280, "height": 900}, **context).new_page()
    _score(page, url, 3)
    page.goto(url + "/dashboard")
    sync_api.expect(page.locator("#results tr")).to_have_count(3)
    return page


def test_the_command_palette_finds_and_runs(browser: Any, open_url: str) -> None:
    page = _dashboard(browser, open_url)
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    palette = page.locator("#palette")
    page.keyboard.press("Control+k")
    sync_api.expect(page.locator("#palette-input")).to_be_focused()
    page.keyboard.type("blocked")
    sync_api.expect(palette.get_by_role("option")).to_have_count(1)
    page.keyboard.press("Enter")
    sync_api.expect(palette).to_be_hidden()
    assert page.input_value("#f-decision") == "block"

    page.keyboard.press("Control+k")
    page.keyboard.type("1001")  # a transaction's number is a command of its own
    page.keyboard.press("Enter")
    sync_api.expect(page.locator("#results tr")).to_have_count(1)
    assert page.input_value("#f-decision") == ""

    page.click("#commands")
    page.keyboard.type("nothing like this")
    sync_api.expect(palette).to_contain_text("No command like that")
    page.keyboard.press("Escape")
    page.click("#commands")
    page.keyboard.press("ArrowDown")
    page.keyboard.press("ArrowUp")
    page.keyboard.press("ArrowUp")  # from the first to the last
    sync_api.expect(palette.locator("[aria-selected=true]")).to_contain_text("light and dark")
    page.keyboard.press("Control+k")
    sync_api.expect(palette).to_be_hidden()

    page.goto(open_url + "/")
    page.keyboard.press("Control+k")
    page.keyboard.type("score")
    page.keyboard.press("Enter")
    sync_api.expect(page.locator("#risk")).to_have_text(re.compile(r"%$"))
    assert errors == []
    page.context.close()


def test_a_tip_shows_for_the_pointer_and_the_keyboard(browser: Any, open_url: str) -> None:
    page = _dashboard(browser, open_url)
    tip = page.locator("#tip")
    page.hover("#commands")
    sync_api.expect(tip).to_contain_text("K)")
    page.mouse.move(5, 500)
    sync_api.expect(tip).to_be_hidden()
    page.focus("nav a:last-of-type")
    page.keyboard.press("Tab")
    page.keyboard.press("Tab")
    sync_api.expect(tip).to_have_text("Light or dark")
    assert page.locator("#theme").get_attribute("aria-describedby") == "tip"
    page.keyboard.press("Escape")
    sync_api.expect(tip).to_be_hidden()
    page.context.close()


def test_a_link_opens_the_same_view(browser: Any, open_url: str) -> None:
    page = _dashboard(browser, open_url, permissions=["clipboard-read", "clipboard-write"])
    page.get_by_role("button", name="Open case for transaction 1001").click()
    title = page.locator("#detail-title")
    sync_api.expect(title).to_contain_text("1001")
    page.select_option("#hours", "168")
    page.fill("#f-user", "cust-1")
    page.click("#more-filters summary")
    page.fill("#f-min", "0.01")
    page.fill("#f-since", "2020-01-02T03:04")
    page.click("#search > button")
    page.click("#copy-case")
    sync_api.expect(page.locator("#messages")).to_contain_text("Link copied")
    link = page.evaluate("navigator.clipboard.readText()")
    asked: list[str] = []

    other = browser.new_page()
    other.on("request", lambda r: asked.append(r.url))
    other.goto(link)
    sync_api.expect(other.locator("#detail-title")).to_contain_text("1001")
    kept = {"#hours": "168", "#f-user": "cust-1", "#f-min": "0.01", "#f-since": "2020-01-02T03:04"}
    assert {field: other.input_value(field) for field in kept} == kept
    sync_api.expect(other.locator("#more-count")).to_have_text("2")
    assert "cust-1" not in asked[0].partition("#")[0]  # the part a server sees
    other.evaluate("location.hash = '#status=closed&open=flags&hours=nonsense'")
    sync_api.expect(other.locator("#cases")).to_contain_text("No closed cases")
    sync_api.expect(other.locator("#flag-list")).to_contain_text("page-error-reports")
    sync_api.expect(other.locator("#detail")).to_be_hidden()
    assert other.input_value("#hours") == "6"
    other.close()
    page.context.close()


def test_a_draft_survives_another_case_and_a_reload(browser: Any, open_url: str) -> None:
    page = _dashboard(browser, open_url)
    title = page.locator("#detail-title")
    for number in (1001, 1002):
        page.get_by_role("button", name=f"Open case for transaction {number}").click()
        sync_api.expect(title).to_contain_text(str(number))
        if number == 1001:
            page.fill("#c-note", "called the")
    assert page.input_value("#c-note") == ""
    sync_api.expect(page.locator("#draft")).to_be_hidden()
    page.locator("#cases tr", has_text="1001").get_by_role("button").click()
    sync_api.expect(page.locator("#draft")).to_be_visible()
    assert page.input_value("#c-note") == "called the"
    page.fill("#c-note", "called the bank")
    page.reload()
    sync_api.expect(title).to_contain_text("1001")
    assert page.input_value("#c-note") == "called the bank"
    page.get_by_role("button", name="Save note").click()
    sync_api.expect(page.locator("#notes")).to_contain_text("called the bank")
    assert page.evaluate("sessionStorage.getItem('fraudlens-drafts')") == "{}"
    page.fill("#c-note", "not this")
    page.locator("#cases tr", has_text="1001").get_by_role("button").click()
    page.click("#drop-draft")
    assert page.input_value("#c-note") == ""
    page.context.close()


@pytest.mark.parametrize(
    ("locale", "amount"), [("en-US", "$49.99"), ("de-DE", "49,99\u00a0$"), ("en-IN", "$49.99")]
)
def test_amounts_follow_the_country(browser: Any, open_url: str, locale: str, amount: str) -> None:
    page = browser.new_context(locale=locale, timezone_id="Asia/Kolkata").new_page()
    page.goto(open_url + "/")
    page.click("#submit")
    sync_api.expect(page.locator("#recent")).to_contain_text(amount)
    page.goto(open_url + "/dashboard")
    sync_api.expect(page.locator("#results")).to_contain_text(amount)
    sync_api.expect(page.locator("#zone")).to_contain_text("Asia/")
    page.context.close()


def test_the_admin_panels_show_only_to_admins(browser: Any, make_service: ServiceFactory) -> None:
    key = generate_key()
    policy = AccessPolicy(
        required=True, keyring=KeyRing.parse(f"{SPEC},ana:analyst:{hash_key(key)}")
    )
    redis = fakeredis.FakeRedis(decode_responses=True)
    app = create_app(_factory(make_service), access=policy, cases=RedisCaseStore(redis, "t"))
    for url in _serve(app):
        for used, visible in ((key, False), (KEY, True)):
            page = browser.new_page()
            page.goto(url + "/dashboard#open=flags")
            assert page.locator("#flags").is_hidden()
            page.fill("#api-key", used)
            page.locator("#api-key").blur()
            sync_api.expect(page.locator("#cases")).to_contain_text("No open cases")
            sync_api.expect(page.locator("#flags")).to_be_visible(visible=visible)
            assert page.locator(".toast").count() == 0
            page.close()


# ---------------------------------------------------------------- FL-108: many cases, the tour


def _open_cases(page: Any, numbers: range) -> None:
    for number in numbers:
        page.get_by_role("button", name=f"Open case for transaction {number}").click()
        sync_api.expect(page.locator("#detail-title")).to_contain_text(str(number))


@pytest.mark.parametrize("width", [320, 1280])
def test_many_cases_are_assigned_and_closed_at_once(
    browser: Any, open_url: str, width: int
) -> None:
    page = _dashboard(browser, open_url)
    _open_cases(page, range(1000, 1003))
    page.set_viewport_size({"width": width, "height": 900})
    bulk, rows = page.locator("#bulk"), page.locator("#cases tr")
    sync_api.expect(bulk).to_be_hidden()
    page.locator("#cases tr", has_text="1000").get_by_role("checkbox").check()
    sync_api.expect(page.locator("#picked")).to_have_text("1 selected")
    assert page.locator("#pick-all").evaluate("box => box.indeterminate")
    page.check("#pick-all")
    sync_api.expect(page.locator("#picked")).to_have_text("3 selected")
    _no_horizontal_scroll(page)
    bulk.get_by_role("button", name="Assign").click()
    sync_api.expect(page.locator("#bulk-assignee-error")).to_have_text("Name someone.")
    page.fill("#bulk-assignee", "bob")
    page.keyboard.press("Enter")
    # Assigned cases are under investigation, so they leave the list of open ones.
    sync_api.expect(page.locator("#cases")).to_contain_text("No open cases")
    sync_api.expect(bulk).to_be_hidden()

    page.select_option("#case-status", "")
    sync_api.expect(rows).to_have_count(3)
    page.check("#pick-all")
    page.locator("#cases tr", has_text="1002").get_by_role("checkbox").uncheck()
    bulk.get_by_role("button", name="Confirm fraud").click()
    sync_api.expect(bulk).to_be_hidden()  # on their way: they cannot be picked now
    page.get_by_role("button", name="Undo").click()
    sync_api.expect(page.locator("#picked")).to_have_text("2 selected")
    bulk.get_by_role("button", name="Confirm fraud").click()
    _go_ahead(page)
    sync_api.expect(page.locator("#cases")).to_contain_text("closed (fraud)")
    assert page.locator("#cases tr", has_text="closed (fraud)").count() == 2
    assert page.locator("#cases input:disabled").count() == 2
    page.context.close()


@pytest.mark.parametrize("width", [320, 1280])
def test_the_tour_is_offered_once(browser: Any, open_url: str, width: int) -> None:
    page = browser.new_context(viewport={"width": width, "height": 700}).new_page()
    page.goto(open_url + "/dashboard")
    page.click("#start-tour")
    tour = page.locator("#tour")
    sync_api.expect(tour).to_contain_text("1 of 4")  # no key is needed here
    sync_api.expect(tour).to_be_focused()
    for step in (2, 3, 4):
        tour.get_by_role("button", name="Next").click()
        sync_api.expect(tour).to_contain_text(f"{step} of 4")
        box = tour.bounding_box()
        assert box["y"] >= 0
        assert box["y"] + box["height"] <= 700
        assert box["x"] + box["width"] <= width
    tour.get_by_role("button", name="Back").click()
    page.keyboard.press("ArrowRight")
    tour.get_by_role("button", name="Done").click()
    sync_api.expect(tour).to_have_count(0)
    assert page.locator(".touring").count() == 0
    page.reload()
    sync_api.expect(page.locator("#cases")).to_contain_text("No open cases")
    assert page.locator("#welcome").is_hidden()
    page.keyboard.press("Control+k")
    page.keyboard.type("tour")
    page.keyboard.press("Enter")
    sync_api.expect(tour).to_be_visible()
    page.keyboard.press("Escape")
    sync_api.expect(tour).to_have_count(0)
    page.context.close()
