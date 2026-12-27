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
from fraudlens.adapters.redis_idempotency import RedisIdempotencyStore
from fraudlens.adapters.redis_score_log import RedisScoreLog
from fraudlens.api.app import create_app
from fraudlens.api.assets import ASSETS
from fraudlens.core.access import AccessPolicy, KeyRing, generate_key, hash_key
from fraudlens.core.scoring import ScoringService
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
    sync_api.expect(page.locator("#detail-title")).to_contain_text("open")
    waiting.pop().continue_()
    sync_api.expect(page.locator("#detail-title")).to_contain_text("closed")
    sync_api.expect(page.locator("#cases")).to_contain_text("No open cases")
    page.close()


def test_pages_cross_fade_only_when_motion_is_welcome(browser: Any, open_url: str) -> None:
    for path in ("/", "/dashboard"):
        page = browser.new_page()
        page.goto(open_url + path)
        address = page.locator("link[rel=stylesheet]").get_attribute("href")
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
