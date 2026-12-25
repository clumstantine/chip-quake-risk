"""Reading pages, and saving a list of links. The server is a stand-in: nothing goes online."""

import json

import httpx
import pytest
from examples import ENGLISH, OTHER_SITE, THIRD_SITE, A

from chipquake import fetch
from chipquake.cli import main
from chipquake.fetch import NoAnswer, fetch_page
from chipquake.store import ArticleStore


def answer(request):
    """Tavily says 200 even when it can't read a page. The reason is in `failed_results`."""
    [url] = json.loads(request.content)["urls"]
    if url == OTHER_SITE:
        failed = [{"url": url, "error": "Failed to retrieve content"}]
        return httpx.Response(200, json={"results": [], "failed_results": failed})
    page = {"url": url, "title": "An update on Fab 1", "raw_content": ENGLISH + url}
    return httpx.Response(200, json={"results": [page], "failed_results": []})


def client(answer=answer):
    return httpx.Client(base_url="https://api.example.com", transport=httpx.MockTransport(answer))


def always(response):
    return client(lambda request: response)


@pytest.fixture
def save_links(monkeypatch, tmp_path):
    def run(rows, client=client):
        links = tmp_path / "links.csv"
        links.write_text(rows, encoding="utf-8")
        monkeypatch.setattr(fetch, "connect", client)
        return main(["save-links", str(links), "--private", str(tmp_path)])

    run.store = ArticleStore(tmp_path / "articles")
    return run


def test_a_page_has_its_title_its_text_and_exactly_what_was_sent():
    page = fetch_page(A, client())
    assert (page.title, page.text) == ("An update on Fab 1", ENGLISH + A)
    assert json.loads(page.raw)["results"][0]["url"] == A


def test_a_page_is_read_as_plain_text():
    asked = []
    fetch_page(
        A, client(lambda request: asked.append(json.loads(request.content)) or answer(request))
    )
    assert asked == [{"urls": [A], "format": "text"}]


def test_a_page_without_a_title_is_still_read():
    page = {"url": A, "title": None, "raw_content": ENGLISH}
    response = httpx.Response(200, json={"results": [page], "failed_results": []})
    assert fetch_page(A, always(response)).title == ""


def test_a_page_that_cannot_be_read_says_why():
    with pytest.raises(NoAnswer, match="Failed to retrieve content"):
        fetch_page(OTHER_SITE, client())


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        (
            httpx.Response(401, json={"detail": {"error": "invalid API key"}}),
            "401: invalid API key",
        ),
        (httpx.Response(401, json={"detail": "Not authenticated"}), "401: Not authenticated"),
        (httpx.Response(200, json=["a list"]), "isn't what we expected"),
        (httpx.Response(200, json={"results": [{"url": A}]}), "nothing came back"),
        (httpx.Response(502, text="<html>Bad gateway</html>"), "502"),
        (httpx.Response(200, text="<html>Please log in</html>"), "isn't JSON"),
        (httpx.Response(200, json={"results": [], "failed_results": []}), "nothing came back"),
    ],
)
def test_a_service_that_fails_says_why(response, reason):
    with pytest.raises(NoAnswer, match=reason):
        fetch_page(A, always(response))


def test_a_lost_connection_says_why():
    def cut_off(request):
        raise httpx.ConnectError("connection reset")

    with pytest.raises(NoAnswer, match="connection reset"):
        fetch_page(A, client(cut_off))


def test_one_bad_link_does_not_stop_the_rest(save_links, capsys):
    rows = f"company,url\nExample,{A}\nExample,{OTHER_SITE}\nExample,{THIRD_SITE}\n"
    assert save_links(rows) == 1
    assert {article.url for article in save_links.store.all()} == {A, THIRD_SITE}
    printed = capsys.readouterr().out
    assert f"not saved: {OTHER_SITE} (Failed to retrieve content)" in printed
    assert "2 saved, 1 not saved" in printed


def test_a_date_in_the_list_is_kept_and_a_missing_one_stays_empty(save_links):
    rows = f"url,published\n{A},2026-07-29\n{THIRD_SITE},\n"
    assert save_links(rows) == 0
    dates = {article.url: article.published for article in save_links.store.all()}
    assert str(dates[A]) == "2026-07-29"
    assert dates[THIRD_SITE] is None


def test_a_row_without_a_link_is_skipped(save_links):
    assert save_links(f"company,url\nExample,{A}\nStill to find,\n") == 0
    assert [article.url for article in save_links.store.all()] == [A]


def test_a_page_with_no_real_text_is_reported(save_links, capsys):
    page = {"url": A, "title": "", "raw_content": "Please turn on JavaScript"}
    response = httpx.Response(200, json={"results": [page], "failed_results": []})
    assert save_links(f"url\n{A}\n", lambda: always(response)) == 1
    assert f"unreadable: {A}" in capsys.readouterr().out


def test_no_key_says_how_to_get_one(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="TAVILY_API_KEY"):
        fetch.connect()


def test_the_key_goes_only_in_the_header(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "made-up-key")
    with fetch.connect() as client:
        assert client.headers["Authorization"] == "Bearer made-up-key"
        assert str(client.base_url) == "https://api.tavily.com"
