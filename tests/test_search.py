"""Searching in four languages. The search service is a stand-in: nothing goes online."""

import json
from pathlib import Path

import httpx
import pytest
from examples import ENGLISH, JAPANESE, KOREAN, OTHER_SITE, A, article

from chipquake import fetch
from chipquake.cli import main
from chipquake.search import (
    LANGUAGES,
    Query,
    collect,
    in_reading_pool,
    plain_queries,
    read_rows,
    read_words,
    targeted_queries,
)
from chipquake.store import ArticleStore

DATA = Path(__file__).parent.parent / "data"
TERMS = read_rows(DATA / "search_terms.csv")
WORDS = read_words(DATA / "shutdown_words.csv")
EVERY_PLANT_IN_EVERY_LANGUAGE = [
    {"plant": row["plant"], "language": language, "start": "2020-01-01", "end": "2020-01-31"}
    for row in TERMS
    for language in LANGUAGES
]
B = "https://example.com/news/9"
WHOLE = KOREAN * 60
PART = WHOLE.encode()[:10_240].decode(errors="ignore")


def query(kind="plain", text="Example Chips Fab 1"):
    window = {"plant": "Fab 1", "language": "en", "start": "2020-01-10", "end": "2020-01-31"}
    return Query(text=text, kind=kind, **window)


PLAIN, TARGETED = query(), query("targeted", "Example Chips Fab 1 shutdown")


def result(url=A, text=ENGLISH, date="Mon, 20 Jan 2020 01:30:00 GMT"):
    return {"url": url, "title": "An update", "raw_content": text, "published_date": date}


class FakeSearch(httpx.Client):
    """Gives each search the next answer in the list, and the last one from then on."""

    def __init__(self, *answers, pages=None):
        self.asked = []
        answers = [a if isinstance(a, httpx.Response) else self.found(*a) for a in answers]

        def answer(request):
            question = json.loads(request.content)
            if request.url.path == "/extract":
                [url] = question["urls"]
                results = [{"url": url, "raw_content": pages[url]}] if pages else []
                return httpx.Response(200, json={"results": results, "failed_results": []})
            self.asked.append(question)
            return answers[min(len(self.asked), len(answers)) - 1]

        transport = httpx.MockTransport(answer)
        super().__init__(base_url="https://api.example.com", transport=transport)

    @staticmethod
    def found(*results, credits=1):
        return httpx.Response(200, json={"results": list(results), "usage": {"credits": credits}})


@pytest.fixture
def store(tmp_path):
    return ArticleStore(tmp_path / "articles")


def test_every_plant_can_be_searched_in_every_language():
    assert all(row[language] for row in TERMS for language in LANGUAGES)
    assert len({row["plant"] for row in TERMS}) == len(TERMS)


def test_plain_searches_never_use_shutdown_words():
    for plain in plain_queries(TERMS, EVERY_PLANT_IN_EVERY_LANGUAGE):
        words = [word for language in WORDS for word in WORDS[language]]
        assert not any(word.lower() in plain.text.lower() for word in words), plain.text


def test_a_targeted_search_adds_words_in_the_same_script():
    window = {"plant": "TSMC Tainan", "language": "zh_hans", "start": "2025-01-21"}
    [plain] = plain_queries(TERMS, [window | {"end": "2025-02-28"}])
    [targeted] = targeted_queries(TERMS, WORDS, [window | {"end": "2025-02-28"}])
    assert (plain.kind, plain.text) == ("plain", "台积电 南科厂")
    assert (targeted.kind, targeted.text) == ("targeted", "台积电 南科厂 停工 停产 复工")


def test_a_plant_without_search_terms_is_named():
    with pytest.raises(ValueError, match="Atlantis"):
        plain_queries(TERMS, [{"plant": "Atlantis", "language": "en"}])


def test_every_window_in_the_project_can_be_searched():
    windows = read_rows(DATA / "search_windows.csv")
    assert len(plain_queries(TERMS, windows)) == len(windows) > 0


def test_a_search_keeps_to_its_dates(store):
    search = FakeSearch([result()])
    collect([PLAIN], store, search)
    [asked] = search.asked
    assert asked["query"] == "Example Chips Fab 1"
    assert (asked["start_date"], asked["end_date"]) == ("2020-01-10", "2020-01-31")
    assert asked["filter_by_published_date"] is True


def test_a_search_asks_for_plain_text_without_menus_of_links(store):
    search = FakeSearch([result()])
    collect([PLAIN], store, search)
    assert search.asked[0]["include_raw_content"] == "text"


def test_a_page_the_search_cut_off_is_read_in_full(store):
    collect([PLAIN], store, FakeSearch([result(text=PART)], pages={A: WHOLE}))
    [saved] = store.all()
    assert (saved.text, saved.status) == (WHOLE, "ok")


def test_part_of_a_page_is_kept_when_the_rest_is_gone(store):
    report = collect([PLAIN], store, FakeSearch([result(text=PART)]))
    [saved] = store.all()
    assert (saved.text, saved.status) == (PART, "cut short")
    assert (report.saved, report.cut_short, report.failed) == (0, 1, 0)


def test_an_article_found_twice_is_saved_once(store):
    report = collect([PLAIN, TARGETED], store, FakeSearch([result()]))
    [saved] = store.all()
    assert [finding.kind for finding in saved.found_by] == ["plain", "targeted"]
    assert report.saved == 1


def test_the_date_is_marked_as_the_search_engines_guess(store):
    collect([PLAIN], store, FakeSearch([result(), result(B, date=None)]))
    saved = {found.url: found for found in store.all()}
    assert saved[A].published.isoformat() == "2020-01-20T01:30:00+00:00"
    assert saved[A].published_from == "search engine"
    assert saved[B].published is None


@pytest.mark.parametrize(
    ("sent", "kept"),
    [
        ("2020-01-20", "2020-01-20"),
        ("2020-01-20T01:30:00Z", "2020-01-20 01:30:00+00:00"),
        ("2020-01-20T01:30:00", "2020-01-20"),  # no time zone, so only the day is sure
        ("Mon, 20 Jan 2020 01:30:00 -0000", "2020-01-20"),
        ("last Monday", "None"),
        ("2020-13-45", "None"),
        (20200120, "None"),
    ],
)
def test_a_date_in_another_format_does_not_stop_the_run(store, sent, kept):
    search = FakeSearch([result(date=sent)], [result(B, text=JAPANESE)])
    report = collect([PLAIN, TARGETED], store, search)
    saved = {found.url: found for found in store.all()}
    assert str(saved[A].published) == kept
    assert (report.saved, report.failed) == (2, 0)


def test_the_place_in_the_results_is_kept(store):
    collect([PLAIN], store, FakeSearch([result(B), result()]))
    assert {found.url: found.found_by[0].rank for found in store.all()} == {B: 1, A: 2}


def test_stops_at_the_credit_limit(store):
    report = collect([PLAIN] * 10, store, FakeSearch([result()]), max_credits=3)
    assert (report.credits, report.not_run) == (3, 7)


def test_reading_whole_pages_keeps_to_the_credit_limit_too(store):
    """A search can send back twenty pages that were cut short, and reading five costs a credit."""
    cut = [result(f"https://example.com/news/{number}", text=PART) for number in range(20)]
    whole = {page["url"]: WHOLE for page in cut}
    report = collect([PLAIN] * 3, store, FakeSearch(cut, pages=whole), max_credits=2)
    assert report.credits == pytest.approx(2)
    assert report.not_run == 2
    statuses = [saved.status for saved in store.all()]
    assert (statuses.count("ok"), statuses.count("cut short")) == (5, 15)


def test_a_page_we_cannot_afford_to_read_is_named(store):
    search = FakeSearch([result(text=None)], pages={A: ENGLISH})
    report = collect([PLAIN], store, search, max_credits=1)
    assert report.credits == 1
    assert report.problems == [f"{A}: the credit limit was reached"]


def test_uses_the_credits_the_service_reports(store):
    search = FakeSearch(FakeSearch.found(result(), credits=2))
    assert collect([PLAIN], store, search).credits == 2


def test_a_page_missing_from_the_results_is_read_on_its_own(store):
    collect([PLAIN], store, FakeSearch([result(text=None)], pages={A: ENGLISH}))
    [saved] = store.all()
    assert saved.text == ENGLISH


def test_one_bad_page_does_not_stop_the_run(store):
    report = collect([PLAIN, TARGETED], store, FakeSearch([result(text=None)], [result(B)]))
    assert (report.saved, report.failed) == (1, 1)
    assert A in report.problems[0]


def test_a_failed_search_does_not_stop_the_run(store):
    broken = httpx.Response(500, json={"detail": {"error": "Internal server error"}})
    report = collect([PLAIN, TARGETED], store, FakeSearch(broken, [result()]))
    assert (report.saved, report.failed) == (1, 1)
    assert "Example Chips Fab 1: 500: Internal server error" in report.problems


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        (httpx.Response(200, json={"query": "Fab 1"}), "no list of results"),
        (httpx.Response(200, json={"results": None}), "no list of results"),
        (httpx.Response(200, json=["Fab 1"]), "isn't what we expected"),
        (httpx.Response(429, json={"detail": "Too many requests"}), "429: Too many requests"),
        (httpx.Response(432, json={"error": "Plan limit reached"}), "432: Plan limit reached"),
        (httpx.Response(400, json={"detail": [{"msg": "query is too long"}]}), "query is too long"),
        (httpx.Response(503, json={}), "503"),
        (httpx.Response(500, json="Internal server error"), "500: Internal server error"),
    ],
)
def test_an_odd_answer_is_noted_and_the_run_goes_on(store, answer, reason):
    report = collect([PLAIN, TARGETED], store, FakeSearch(answer, [result()]))
    assert (report.saved, report.failed) == (1, 1)
    assert reason in report.problems[0]


def test_an_answer_that_leaves_out_its_credits_counts_as_one(store):
    answer = httpx.Response(200, json={"results": [result()], "usage": None})
    assert collect([PLAIN], store, FakeSearch(answer)).credits == 1


def test_a_result_without_a_link_is_passed_over(store):
    report = collect([PLAIN], store, FakeSearch([{"title": "No link"}, result()]))
    assert (report.saved, report.failed) == (1, 1)


def test_counts_copies_and_unreadable_pages_apart(store):
    pages = [result(), result(OTHER_SITE), result(B, text="Page not found")]
    report = collect([PLAIN], store, FakeSearch(pages))
    assert (report.saved, report.copies, report.unreadable) == (1, 1, 1)


def test_pages_we_already_have_are_not_counted_again(store):
    store.save(article(), b"{}")
    report = collect([PLAIN], store, FakeSearch([result(), result(B, text=JAPANESE)]))
    assert report.saved == 1


def test_only_plain_readable_originals_can_be_test_articles():
    assert in_reading_pool(article(kinds=["plain", "targeted"]))
    assert not in_reading_pool(article(kinds=["targeted"]))
    assert not in_reading_pool(article(kinds=["plain"], status="unreadable"))
    assert not in_reading_pool(article(kinds=["plain"], status="cut short"))
    assert not in_reading_pool(article(kinds=["plain"], duplicate_of="abc"))
    assert not in_reading_pool(article(kinds=["plain"], published=None))


def test_the_command_runs_every_window_twice_and_says_what_it_found(monkeypatch, tmp_path, capsys):
    search = FakeSearch([result()])
    monkeypatch.setattr(fetch, "connect", lambda: search)
    monkeypatch.chdir(DATA.parent)
    assert main(["collect", "--private", str(tmp_path), "--max-credits", "1000"]) == 0
    assert len(search.asked) == 2 * len(read_rows(DATA / "search_windows.csv"))
    assert "1 saved, 0 copies, 0 cut short, 0 unreadable, 0 failed" in capsys.readouterr().out


def test_the_command_says_when_it_stopped_early(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(fetch, "connect", lambda: FakeSearch([result()]))
    monkeypatch.chdir(DATA.parent)
    assert main(["collect", "--private", str(tmp_path), "--max-credits", "2"]) == 1
    assert "searches not run" in capsys.readouterr().out
