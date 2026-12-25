"""Made-up quotes, shutdowns and articles for the tests. None of them is real."""

from chipquake.record import Check, Days, Forecast, KeptRunning, Quote, Shutdown
from chipquake.store import Article, Finding

A = "https://example.com/news/1"
A_UPDATE_2 = "https://example.com/news/2"
OTHER_SITE = "https://example.org/copied/1"
THIRD_SITE = "https://example.net/copied/1"
RAW = b'{"made up": true}'

ENGLISH = (
    "Example Chips today gave an update on Fab 1 after the earthquake. Everyone who works there is"
    " safe, and the building has no serious damage. Engineers have checked the clean rooms, the gas"
    " lines and the power supply, and are now testing the wafers that were inside the tools when"
    " the shaking began. "
)
JAPANESE = (
    "架空半導体は本日、地震の影響について次のとおりお知らせします。従業員は全員無事で、建物に大きな"
    "被害はありません。クリーンルームとガス配管、電源の点検を終え、装置の中に残っていたウエハーの"
    "検査を進めています。お客様にはご心配をおかけし、心よりおわび申し上げます。"
)
CHINESE = (
    "虛構半導體今日說明地震後的狀況。全體員工平安，廠房結構沒有嚴重損壞。工程師已檢查無塵室、氣體"
    "管線與供電系統，並逐一測試地震發生時仍在機台內的晶圓。公司將持續與客戶聯繫，並在確認影響後"
    "另行公告，感謝各界的關心與支持，也感謝所有同仁的努力。"
)
KOREAN = (
    "가상반도체는 오늘 지진 이후 상황을 설명했다. 직원은 모두 무사하며 건물에 큰 피해는 없다."
    " 기술진은 클린룸과 가스 배관, 전력 설비 점검을 마쳤고, 지진 당시 장비 안에 있던 웨이퍼를"
    " 검사하고 있다. 회사는 고객과 계속 연락하며 영향을 확인하는 대로 다시 알리겠다고 밝혔다."
)


def quote(text="restarted after 6 days", **changes):
    example = {
        "text": text,
        "url": "https://example.com/notice",
        "language": "en",
        "published": "2026-01-31",
    }
    return Quote(**example | changes)


def days(low, high, **changes):
    return Days(**{"low": low, "high": high, "measures": "output", "quotes": [quote()]} | changes)


def forecast(low, high, **changes):
    example = {"milestone": "days_to_full", "made_by": "press", "quotes": [quote("in 3 weeks")]}
    return Forecast(**{"low": low, "high": high} | example | changes)


def agrees(**changes):
    return Check(**{"by": "student", "on": "2027-02-10", "result": "agrees"} | changes)


def shutdown(**changes):
    example = {
        "id": "2020-01-10_example_fab-1",
        "plant": "Fab 1",
        "company": "Example Chips",
        "country": "Taiwan",
        "event": "2020 example quake",
        "start": "2020-01-10",
        "start_precision": "day",
        "cause": "earthquake",
        "evidence": [quote("A quake stopped Fab 1 on 10 January 2020.")],
        "days_stopped": days(6, 6),
        "days_to_50": "Not stated",
        "days_to_90": "Not stated",
        "days_to_full": "Not stated",
    }
    return Shutdown(**example | changes)


def kept_running(**changes):
    example = {
        "event": "2020 example quake",
        "start": "2020-01-10",
        "plant": "Fab 2",
        "company": "Example Chips",
        "country": "Taiwan",
        "cause": "earthquake",
        "quote": quote("Fab 2 ran as usual."),
    }
    return KeptRunning(**example | changes)


def article(url=A, text=ENGLISH, kinds=("plain",), **changes):
    example = {
        "title": "An update on Fab 1",
        "published": "2020-01-20",
        "published_from": "page",
        "fetched_at": "2027-01-05T09:00:00+08:00",
        "found_by": [finding(kind) for kind in kinds],
    }
    return Article(**{"url": url, "text": text} | example | changes)


def finding(kind="plain", **changes):
    example = {
        "engine": "tavily",
        "kind": kind,
        "query": "Example Chips",
        "rank": 1,
        "found_at": "2027-01-05T09:00:00+08:00",
    }
    return Finding(**example | changes)


def notice(url, restart_day, header="", added=""):
    text = f"{header}\n{ENGLISH}Production restarted {restart_day} days after the quake. {added}"
    return article(url=url, text=text)


def record_quoting(url, text, language="ja"):
    words = quote(text, url=url, language=language)
    return shutdown(evidence=[words], days_stopped=days(8, 8, quotes=[words]))
