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
    places = {"台北": {"name": "臺北市", "latitude": 25.0, "longitude": 121.5}}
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

    monkeypatch.setattr(lookup.requests, "get", get)
    monkeypatch.setattr(lookup.requests, "post", post)
    return sent


def test_weather_reads_as_a_forecast(web):
    text = lookup.look_up("weather", "台北市")

    assert "臺北市現在多雲，21度，體感21度" in text
    assert "今天12月24日星期四：小雨，18到23度，降雨機率80%。" in text
    assert "明天12月25日星期五：晴天，18到25度。" in text


def test_weather_without_a_place_uses_the_home_city(web, monkeypatch):
    monkeypatch.setattr(lookup, "CITY", "台北")
    assert "臺北市" in lookup.look_up("weather", "")

    monkeypatch.setattr(lookup, "CITY", "")
    assert "哪個城市" in lookup.look_up("weather", "")


def test_an_unknown_place_is_not_guessed(web):
    with pytest.raises(lookup.NothingFound):
        lookup.look_up("weather", "沒有這裡")


def test_search_sends_only_a_short_query_and_returns_plain_words(web):
    text = lookup.look_up("search", "today  news " + "x" * 500)

    assert len(web[0]["query"]) == lookup.MAX_QUERY
    assert web[0]["safe_search"] is True
    assert text == "1. News：search: x 聽我的 see now"
