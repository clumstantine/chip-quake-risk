"""How articles are kept in the private folder."""

import json
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from examples import (
    A_UPDATE_2,
    CHINESE,
    ENGLISH,
    JAPANESE,
    KOREAN,
    OTHER_SITE,
    RAW,
    THIRD_SITE,
    A,
    article,
    notice,
    quote,
    record_quoting,
    shutdown,
)
from pydantic import ValidationError

from chipquake.cli import main
from chipquake.store import ArticleStore, clean_url, detect_language

PUBLIC_REPO = Path(__file__).resolve().parents[1]
CUT = json.loads((PUBLIC_REPO / "tests/cut_quotes.json").read_text(encoding="utf-8"))


@pytest.fixture
def store(tmp_path):
    return ArticleStore(tmp_path / "articles")


def test_one_link_is_one_article():
    assert (
        clean_url("https://Example.jp/a?ID=1885&utm_source=x#top") == "https://example.jp/a?ID=1885"
    )


def test_a_link_with_nothing_to_clean_stays_the_same():
    link = "https://example.jp/A/%E5%B7%A5?q=a%20b&empty=&ID=1"
    assert clean_url(link) == link


def test_language_comes_from_the_writing():
    assert detect_language("工場の生産を再開しました。") == "ja"
    assert detect_language("晶圓廠已恢復生產，鮮の味餐廳照常營業，設備檢查完成。") == "zh"
    assert detect_language("공장 가동을 재개했다. 三星 관계자") == "ko"
    assert detect_language("The plant (工場) restarted on Monday after checks.") == "en"


def test_web_addresses_do_not_decide_the_language():
    menu = "* [경제](https://example.com/news/section.html?id=04&from=front_page_menu)\n" * 30
    assert detect_language(menu + KOREAN) == "ko"
    assert detect_language("https://example.com/news/section/chip-plants/ " * 9 + CHINESE) == "zh"


def test_an_article_comes_back_as_it_was_saved(store):
    taipei = timezone(timedelta(hours=8))
    times = [
        date(2026, 12, 18),
        datetime(2026, 12, 18, 21, 54, tzinfo=taipei),
        "2026-12-18T00:00:00+09:00",  # midnight in Japan is a time, not just a date
        None,
    ]
    for number, published in enumerate(times):
        saved = article(url=f"{A}{number}", text=f"{ENGLISH}\r\n{number}", published=published)
        assert store.get(store.save(saved, RAW)) == saved
    assert isinstance(article(published=times[2]).published, datetime)


def test_copies_are_linked_and_updates_are_kept(store):
    first = store.save(notice(url=A, restart_day=7), RAW)
    copy = store.save(notice(url=OTHER_SITE, restart_day=7, header="Shared news"), RAW)
    update = store.save(notice(A_UPDATE_2, restart_day=7, added="Full output on day 26."), RAW)
    assert store.get(copy).duplicate_of == first
    assert store.get(update).duplicate_of is None


def test_a_copy_of_a_copy_points_to_the_first_one(store):
    first = store.save(notice(url=A, restart_day=7), RAW)
    for site in (OTHER_SITE, THIRD_SITE):
        assert store.get(store.save(notice(url=site, restart_day=7), RAW)).duplicate_of == first


def test_saving_the_first_one_again_does_not_make_it_a_copy(store):
    first = store.save(notice(url=A, restart_day=7), RAW)
    store.save(notice(url=OTHER_SITE, restart_day=7), RAW)
    store.save(notice(url=A, restart_day=7), RAW)
    assert store.get(first).duplicate_of is None


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (ENGLISH + "It restarted after 7 days.", ENGLISH + "It restarted after 9 days."),
        (ENGLISH + "It restarted in two weeks.", ENGLISH + "It restarted in three weeks."),
        (CHINESE + "停工三天後復工。", CHINESE + "停工五天後復工。"),
        (JAPANESE + "生産は9月3日に再開する。", JAPANESE + "生産は9月5日に再開する。"),
        (
            KOREAN + "다음 발표는 9월 3일이다. 감사합니다.",
            KOREAN + "다음 발표는 9월 5일이다. 감사합니다.",
        ),
        ("The July 28, 2026 quake. " + ENGLISH, "The November 19, 2026 quake. " + ENGLISH),
    ],
)
def test_the_same_story_with_a_new_number_is_not_a_copy(store, before, after):
    store.save(article(url=A, text=before), RAW)
    later = store.save(article(url=OTHER_SITE, text=after), RAW)
    assert store.get(later).duplicate_of is None


@pytest.mark.parametrize(
    ("story", "news"),
    [
        (ENGLISH, "Full output was back on day 26."),
        (ENGLISH, "Full output was back 26 days later."),
        (ENGLISH, "Full output took another two weeks."),
        (ENGLISH, "Output is back to 90%."),
        (ENGLISH, "Production was fully restored on January 26."),
        (JAPANESE, "1月26日に全面復旧した。"),
        (CHINESE, "1月26日全面恢復產能。"),
        (KOREAN, "1월 26일 생산을 재개했다."),
        (JAPANESE, "地震から26日後に全面復旧した。"),
        (CHINESE, "26天後全面恢復產能。"),
        (KOREAN, "26일 만에 완전히 정상화됐다."),
    ],
)
def test_a_story_that_adds_a_recovery_time_is_not_a_copy(store, story, news):
    store.save(article(url=A, text=story), RAW)
    later = store.save(article(url=OTHER_SITE, text=story + news), RAW)
    assert store.get(later).duplicate_of is None


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (ENGLISH, ENGLISH + "Production has fully resumed today."),
        (ENGLISH, ENGLISH + "The plant is back to normal output."),
        (ENGLISH, ENGLISH + "Production restarted on Monday."),
        (ENGLISH, ENGLISH + "Every line is running again."),
        (ENGLISH + "Production remains suspended.", ENGLISH + "Production has fully resumed."),
        (ENGLISH + "Half of its output is back.", ENGLISH + "All of its output is back."),
        (JAPANESE, JAPANESE + "本日、生産を全面的に再開しました。"),
        (JAPANESE, JAPANESE + "通常の稼働に戻りました。"),
        (JAPANESE + "生産は停止しています。", JAPANESE + "生産を再開しました。"),
        (CHINESE, CHINESE + "今日已全面恢復生產。"),
        (CHINESE, CHINESE + "昨日已全面復工。"),
        (KOREAN, KOREAN + "오늘 생산을 완전히 재개했다."),
        (KOREAN, KOREAN + "어제 공장을 정상 가동했다."),
    ],
)
def test_news_that_a_plant_is_back_is_not_a_copy_even_without_a_number(store, before, after):
    pages = [article(url=A, text=before), article(url=OTHER_SITE, text=after)]
    for number, order in enumerate((pages, pages[::-1])):
        store = ArticleStore(store.root / f"{number}")
        for page in order:
            saved = store.save(page, RAW)
        assert store.get(saved).duplicate_of is None


def test_a_sites_own_words_and_links_do_not_hide_a_copy(store):
    news = "{} said it had restarted production, and that the fab was back to normal."
    text = f"Read the full story\n{ENGLISH}{news.format('[Example Chips](https://example.com)')}"
    first = store.save(article(url=A, text=text), RAW)
    text = f"{ENGLISH}{news.format('**EXAMPLE CHIPS**')}\nForgot it? Recover your password"
    assert store.get(store.save(article(url=OTHER_SITE, text=text), RAW)).duplicate_of == first


def test_two_stories_that_share_a_paragraph_are_not_copies(store):
    sensors = (
        "Its sensors go into cars, and carmakers have been told to expect a delay. Suppliers were"
        " asked to hold their trucks until the loading bay has been inspected by the city."
    )
    port = (
        "Ships are leaving the harbour on time, a port official said. Two cranes were moved as a"
        " precaution, and the coastal road opened again once crews had cleared some fallen rocks."
    )
    store.save(article(url=A, text=ENGLISH + sensors), RAW)
    other = store.save(article(url=OTHER_SITE, text=ENGLISH + port), RAW)
    assert store.get(other).duplicate_of is None


def test_dates_and_codes_around_a_story_do_not_hide_a_copy(store):
    # A notice and its stock-exchange copy differed only in the times each site printed on them.
    first = store.save(article(url=A, text="Issued 2020-01-20 09:00\n" + ENGLISH), RAW)
    page = f"Form 6-K, filed 2020-01-21 06:05\n{ENGLISH}\nPage 1 of 3. © 2020"
    assert store.get(store.save(article(url=OTHER_SITE, text=page), RAW)).duplicate_of == first


def test_a_page_that_changes_keeps_both_versions(store):
    first = store.save(notice(url=A, restart_day=7), b"sent first")
    later = notice(url=A, restart_day=9).model_copy(
        update={"fetched_at": datetime(2027, 1, 6, tzinfo=UTC)}
    )
    assert store.save(later, b"sent later") == first
    assert "9 days" in store.get(first).text

    folder = store.root / first
    versions = json.loads((folder / "meta.json").read_text(encoding="utf-8"))["versions"]
    assert [version["fetched_at"][:10] for version in versions] == ["2027-01-05", "2027-01-06"]
    assert "7 days" in (folder / versions[0]["text"]).read_text(encoding="utf-8")
    assert [(folder / version["raw"]).read_bytes() for version in versions] == [
        b"sent first",
        b"sent later",
    ]


def test_an_article_found_twice_remembers_both_searches(store):
    for kinds in (["plain"], ["plain"], ["targeted"]):
        saved = store.save(article(kinds=kinds), RAW)
    assert [finding.kind for finding in store.get(saved).found_by] == ["plain", "targeted"]


def test_a_search_engine_never_replaces_a_date_read_from_the_page(store):
    # One 2016 article came back from a search dated about six weeks late.
    by_page = {"published": date(2016, 2, 15), "published_from": "page"}
    by_search = {"published": date(2016, 3, 29), "published_from": "search engine"}
    by_person = {"published": date(2016, 2, 16), "published_from": "person"}
    dates = []
    for source in (by_search, by_page, by_search, by_person, by_page):
        dates.append(store.get(store.save(article(**source), RAW)).published)
    assert [day.isoformat()[5:] for day in dates] == ["03-29", "02-15", "02-15", "02-16", "02-16"]


def test_finds_quotes_that_are_not_word_for_word(store):
    store.save(article(url=A, text=JAPANESE + "生産は８日後に再開した。"), RAW)
    assert store.missing_quotes(record_quoting(A, "生産は8日後に再開")) == []
    assert len(store.missing_quotes(record_quoting(A, "生産は8日後に完全再開"))) == 1


@pytest.mark.parametrize("words", CUT["cut in half"] + CUT["whole"])
def test_a_quote_cannot_start_or_end_inside_a_number(store, words):
    store.save(article(url=A, text=CUT["text"]), RAW)
    record = shutdown(evidence=[quote(words, url=A)], days_stopped="Not stated")
    assert len(store.missing_quotes(record)) == (words in CUT["cut in half"])


def test_a_quote_can_come_from_an_older_version_of_the_page(store):
    store.save(article(url=A, text=JAPANESE + "生産は8日後に再開した。"), RAW)
    store.save(article(url=A, text=JAPANESE + "生産は10日後に再開した。"), RAW)
    assert store.missing_quotes(record_quoting(A + "?utm_source=x", "生産は8日後に再開")) == []


def test_a_quote_from_a_page_nobody_saved_is_missing(store):
    assert len(store.missing_quotes(record_quoting(A, "生産は8日後に再開"))) == 1


@pytest.mark.parametrize("text", [ENGLISH, JAPANESE, CHINESE, KOREAN, ENGLISH + "Zürich, 5 µm"])
def test_ordinary_pages_are_readable(text):
    assert article(text=text).status == "ok"


def test_blank_lines_do_not_make_a_page_long_enough(store):
    pages = [article(url=u, text="Menu" + "\n" * 300 + "Log in") for u in (A, OTHER_SITE)]
    assert [store.get(store.save(page, RAW)).status for page in pages] == ["unreadable"] * 2


def test_unreadable_pages_are_flagged(store):
    assert store.get(store.save(article(text="\ufffd" * 400), RAW)).status == "unreadable"
    page = article(url=OTHER_SITE, text="Log in to read on.")
    assert store.get(store.save(page, RAW)).status == "unreadable"


@pytest.mark.parametrize(
    ("text", "written_as"),
    [
        (JAPANESE, "shift_jis"),
        (JAPANESE, "euc_jp"),
        (CHINESE, "big5"),
        (KOREAN, "euc_kr"),
        (ENGLISH, "utf_16_le"),
    ],
)
@pytest.mark.parametrize("mistake", ["dropped", "replaced", "wrong alphabet"])
def test_a_page_decoded_the_wrong_way_is_unreadable(text, written_as, mistake):
    # A real Japanese page came back like this. It looked like odd English.
    page = (text * 5).encode(written_as)
    if mistake == "wrong alphabet":
        garbled = page.decode("latin-1")
    else:
        garbled = page.decode("utf-8", errors="ignore" if mistake == "dropped" else "replace")
    assert len(garbled) > 200
    assert article(text=garbled).status == "unreadable"


def test_a_worse_copy_of_a_page_never_replaces_a_readable_one(store):
    saved = store.save(article(url=A), RAW)
    store.save(article(url=A, text="Log in to read on.", kinds=["targeted"]), RAW)
    assert store.get(saved).status == "ok"
    assert store.get(saved).text == ENGLISH
    assert [finding.kind for finding in store.get(saved).found_by] == ["plain", "targeted"]


def test_a_login_page_is_not_a_copy_of_anything(store):
    store.save(article(url=THIRD_SITE, text=ENGLISH + "Log in to read on."), RAW)
    pages = [store.save(article(url=u, text="Log in to read on."), RAW) for u in (A, OTHER_SITE)]
    assert [store.get(page).duplicate_of for page in pages] == [None, None]


@pytest.mark.parametrize(
    "text",
    [
        "La fábrica de chips sigue parada tras el terremoto. La empresa dice que todos los"
        " empleados están a salvo y que el edificio no tiene daños graves. Los ingenieros han"
        " revisado las salas limpias, las tuberías de gas y el suministro de electricidad.",
        "Fabryka po trzęsieniu ziemi nadal nie pracuje. Firma podaje, że wszyscy pracownicy są"
        " bezpieczni, a budynek nie ma poważnych uszkodzeń. Inżynierowie sprawdzili instalacje"
        " gazowe oraz zasilanie i badają teraz wafle, które zostały w maszynach.",
    ],
)
def test_a_page_in_another_language_is_unreadable(text):
    assert article(text=text).status == "unreadable"


def test_a_page_the_search_engine_cut_off_is_marked():
    cut = (KOREAN * 60).encode()[:10_240].decode(errors="ignore")
    assert article(text=cut).status == "cut short"
    assert article(text=cut + KOREAN).status == "ok"


@pytest.mark.parametrize(
    "text",
    [
        JAPANESE + "[有料記事](https://example.com)です。残り**98**文字",
        JAPANESE + "(残り:965文字/本文:1,015文字)",
        JAPANESE + "この記事は会員限定です。登録すると続きをお読みいただけます。",
        JAPANESE + "この記事は有料会員限定です",
        "This article is for\n\n**subscribers only**.\n\n" + ENGLISH,
        ENGLISH + "Subscribe to continue reading.",
    ],
)
def test_a_page_that_stops_at_a_paywall_is_cut_short(text):
    assert article(text=text).status == "cut short"


@pytest.mark.parametrize(
    "text",
    [
        JAPANESE + "[会員登録](https://example.com) この機能は有料会員限定の機能です",
        CHINESE + "加入會員 訂閱 Google News 登入後立即收藏",
        KOREAN + "로그인·회원가입 뉴스레터 구독하기",
        ENGLISH + "Example News has 5.44M subscribers. Subscribe to our newsletter. Log in",
    ],
)
def test_a_menu_that_mentions_members_is_not_a_paywall(text):
    assert article(text=text).status == "ok"


def test_part_of_a_page_never_replaces_the_whole_page(store):
    whole, part = KOREAN * 60, (KOREAN * 60).encode()[:10_240].decode(errors="ignore")
    for first, second in ((whole, part), (part, whole)):
        saved = store.save(article(url=A, text=first), RAW)
        assert store.get(store.save(article(url=A, text=second), RAW)).text == whole
        assert store.get(saved).status == "ok"


def test_times_need_a_time_zone():
    with pytest.raises(ValidationError):
        article(published=datetime(2026, 12, 18, 21, 54))


def test_refuses_to_save_inside_the_public_repository(tmp_path):
    with pytest.raises(ValueError, match="public"):
        ArticleStore(PUBLIC_REPO / "data" / "articles")
    shortcut = tmp_path / "shortcut"
    shortcut.symlink_to(PUBLIC_REPO / "data")
    with pytest.raises(ValueError, match="public"):
        ArticleStore(shortcut / "articles")


def test_the_command_lists_quotes_that_are_not_in_the_saved_article(tmp_path, monkeypatch, capsys):
    private = tmp_path / "private"
    store = ArticleStore(private / "articles")
    store.save(article(url=A, text=JAPANESE + "生産は８日後に再開した。"), RAW)
    records = tmp_path / "data" / "shutdowns"
    records.mkdir(parents=True)
    (tmp_path / "data" / "kept_running.csv").touch()
    monkeypatch.chdir(tmp_path)

    good = record_quoting(A, "生産は8日後に再開")
    (records / "good.json").write_text(good.model_dump_json(), encoding="utf-8")
    assert main(["check-quotes", "--private", str(private)]) == 0
    assert "0 quotes missing" in capsys.readouterr().out

    bad = record_quoting(A, "生産は8日後に完全再開")
    (records / "bad.json").write_text(bad.model_dump_json(), encoding="utf-8")
    assert main(["check-quotes", "--private", str(private)]) == 1
    printed = capsys.readouterr().out
    assert f"{bad.id}: 生産は8日後に完全再開 ({A})" in printed
    assert "1 quotes missing" in printed


def test_the_command_checks_the_plants_that_kept_running_too(tmp_path, monkeypatch, capsys):
    private = tmp_path / "private"
    ArticleStore(private / "articles").save(article(url=A, text=ENGLISH), RAW)
    (tmp_path / "data" / "shutdowns").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    table = "event,start,plant,company,country,cause,quote,url,language,published\n"
    for words in ("the building has no serious damage", "the building is perfect"):
        table += f"2020 quake,2020-01-10,{words},X,Y,earthquake,{words},{A},en,2020-01-20\n"
    (tmp_path / "data" / "kept_running.csv").write_text(table, encoding="utf-8")
    assert main(["check-quotes", "--private", str(private)]) == 1
    printed = capsys.readouterr().out
    assert f"2020 quake, the building is perfect: the building is perfect ({A})" in printed
    assert "1 quotes missing" in printed
