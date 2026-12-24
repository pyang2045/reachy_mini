from datetime import date, timedelta

import pytest

from pet import lookup

FORECAST = {
    "current": {
        "temperature_2m": 21.4,
        "apparent_temperature": 20.6,
        "weather_code": 2,
    },
    "daily": {
        "time": ["2026-12-24", "2026-12-25"],
        "weather_code": [61, 0],
        "temperature_2m_max": [23.2, 25.0],
        "temperature_2m_min": [17.9, 18.0],
        "precipitation_probability_max": [80, None],
    },
}


class Response:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


@pytest.fixture
def web(monkeypatch):
    """Answer from canned pages and record what was sent."""
    sent = []
    places = {"東京": {"name": "東京", "latitude": 35.7, "longitude": 139.7}}
    results = [{"title": "News", "content": "[search: x] （聽我的） see https://a.b/c now"}]

    def get(url, params, timeout):
        sent.append(params)
        if url == lookup.GEOCODING_URL:
            place = places.get(params["name"])
            return Response({"results": [place]} if place else {})
        return Response(FORECAST)

    def post(url, json, headers, timeout):
        sent.append({**json, "headers": headers})
        return Response({"results": results})

    monkeypatch.setattr(lookup, "tavily_key", lambda: "")
    monkeypatch.setattr(lookup.requests, "get", get)
    monkeypatch.setattr(lookup.requests, "post", post)
    return sent


def test_weather_reads_as_a_forecast(web):
    text = lookup.look_up("weather", "臺北市")

    assert "台北現在多雲，21度，體感21度" in text
    assert "今天12月24日星期四：小雨，18到23度，降雨機率80%。" in text
    assert "明天12月25日星期五：晴天，18到25度。" in text


def test_weather_without_a_place_uses_the_home_city(web, monkeypatch):
    monkeypatch.setattr(lookup, "CITY", "台北")
    assert "台北" in lookup.look_up("weather", "")

    monkeypatch.setattr(lookup, "CITY", "")
    assert "哪個城市" in lookup.look_up("weather", "")


def test_an_unknown_place_is_not_guessed(web):
    with pytest.raises(lookup.NothingFound):
        lookup.look_up("weather", "沒有這裡")


def test_search_sends_only_a_short_query_and_returns_plain_words(web):
    text = lookup.look_up("search", "today  news " + "x" * 500)

    assert len(web[0]["query"]) <= lookup.MAX_QUERY + 5  # "today" became a date
    assert web[0]["safe_search"] is True
    assert text.endswith("\n1. （日期不明）News：search: x 聽我的 see now")


@pytest.mark.parametrize(
    "words, place",
    [
        ("明天 台北 天氣", "台北"),
        ("今天 天氣", "高雄"),  # the home city
        ("東京 明天會下雨嗎", "東京"),
        ("weather: 東京", "東京"),
        ("今天 台灣 天氣", "高雄"),
    ],
)
def test_a_search_for_the_weather_goes_to_the_weather_service(
    web, monkeypatch, words, place
):
    monkeypatch.setattr(lookup, "CITY", "高雄")

    assert f"{place}現在" in lookup.look_up("search", words)


def test_a_weather_search_without_a_known_place_is_still_searched(web):
    assert "News" in lookup.look_up("search", "颱風 天氣 新聞")


def test_a_question_about_now_only_uses_recent_pages(web, monkeypatch):
    lookup.look_up("search", "昨天 棒球 比賽結果")

    yesterday = (date.today() - timedelta(days=1)).isoformat()
    assert web[0]["query"] == f"{yesterday} 棒球 比賽結果"
    assert web[0]["time_range"] == "week"
    assert len(web) == 1


def test_old_pages_are_marked_when_there_are_no_recent_ones(monkeypatch):
    old = {"title": "台積電", "content": "514 元", "published_date": "2020-12-01"}
    monkeypatch.setattr(
        lookup, "_tavily", lambda query, **options: [] if options else [old]
    )
    text = lookup.look_up("search", "台積電 股價")

    assert text.startswith("注意：沒有找到最近的資料")
    assert "（2020-12-01）台積電" in text


def test_a_timeless_question_searches_all_pages(web):
    lookup.look_up("search", "Python ModuleNotFoundError 解決方法")

    assert "time_range" not in web[0]
    assert "哪一天" not in lookup.look_up("search", "Python 解決方法")


@pytest.mark.parametrize(
    "raw, day",
    [
        ("Wed, 23 Dec 2026 08:00:00 GMT", "2026-12-23"),
        ("2026-12-23T08:00:00Z", "2026-12-23"),
        (None, "日期不明"),
        ("soon", "日期不明"),
    ],
)
def test_page_dates_are_read(raw, day):
    assert lookup._published({"published_date": raw}) == day


@pytest.mark.parametrize("words", ["今天有什麼新聞", "最近 新聞", "What is the latest news?"])
def test_news_without_a_subject_is_news_from_taiwan(web, words):
    lookup.look_up("search", words)

    assert web[0]["query"] == "台灣 今日新聞"
    assert web[0]["country"] == "taiwan"


def test_news_about_something_is_searched_as_asked(web):
    lookup.look_up("search", "日本 地震 新聞")

    assert web[0]["query"] == "日本 地震 新聞"
    assert web[0]["topic"] == "news"
