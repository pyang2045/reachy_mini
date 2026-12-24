"""Weather and web search, for questions the local model cannot answer.

Only the words looked up leave the machine, never audio or the conversation.
What comes back was written by strangers: it is trimmed, and used for a single
answer in which the pet can only talk (see `VoiceChat._answer_from`).
"""

import logging
import os
import re
from datetime import date
from typing import Any

import requests

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("REACHY_PET_LOOKUP", "1") != "0"
# Used when someone asks about the weather without naming a place.
CITY = os.environ.get("REACHY_PET_CITY", "")
# Optional: search works without a key, up to a limit Tavily does not publish.
TAVILY_KEY = os.environ.get("TAVILY_API_KEY", "")

TIMEOUT = 6.0
MAX_QUERY = 80
_RESULTS = 4
_RESULT_CHARS = 400

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
SEARCH_URL = "https://api.tavily.com/search"

_WEEKDAYS = "一二三四五六日"
# WMO weather codes, as Open-Meteo reports them.
_SKY = {
    0: "晴天", 1: "大致晴朗", 2: "多雲", 3: "陰天", 45: "有霧", 48: "有霧",
    51: "毛毛雨", 53: "毛毛雨", 55: "毛毛雨", 56: "凍雨", 57: "凍雨",
    61: "小雨", 63: "下雨", 65: "大雨", 66: "凍雨", 67: "凍雨",
    71: "小雪", 73: "下雪", 75: "大雪", 77: "下雪",
    80: "短暫陣雨", 81: "陣雨", 82: "大陣雨", 85: "陣雪", 86: "陣雪",
    95: "雷雨", 96: "雷雨夾冰雹", 99: "雷雨夾冰雹",
}  # fmt: skip


class NothingFound(RuntimeError):
    """The lookup worked but had no answer."""


def look_up(kind: str, words: str) -> str:
    """Return facts about the words, as text for the model to answer from."""
    words = " ".join(words.split())[:MAX_QUERY]
    if kind == "weather":
        return weather(words or CITY)
    return search(words)


def weather(place: str) -> str:
    """Return the current weather and a week's forecast."""
    if not place:
        return "不知道主人在哪個城市。請問他想知道哪裡的天氣。"
    spot = _locate(place)
    data = _get(
        FORECAST_URL,
        latitude=spot["latitude"],
        longitude=spot["longitude"],
        current="temperature_2m,apparent_temperature,weather_code",
        daily="weather_code,temperature_2m_max,temperature_2m_min,"
        "precipitation_probability_max",
        timezone="auto",
        forecast_days=7,
    )
    now, days = data["current"], data["daily"]
    lines = [
        f"{spot['name']}現在{_SKY.get(now['weather_code'], '')}，"
        f"{now['temperature_2m']:.0f}度，體感{now['apparent_temperature']:.0f}度。"
    ]
    for i, day in enumerate(days["time"]):
        when = date.fromisoformat(day)
        name = ("今天", "明天", "後天")[i] if i < 3 else ""
        rain = days["precipitation_probability_max"][i]
        lines.append(
            f"{name}{when.month}月{when.day}日星期{_WEEKDAYS[when.weekday()]}："
            f"{_SKY.get(days['weather_code'][i], '')}，"
            f"{days['temperature_2m_min'][i]:.0f}到{days['temperature_2m_max'][i]:.0f}度"
            + (f"，降雨機率{rain}%。" if rain is not None else "。")
        )
    return "\n".join(lines)


def _locate(place: str) -> dict[str, Any]:
    # The geocoder knows 台北 but not always 台北市.
    for name in dict.fromkeys((place, place.rstrip("市縣"))):
        if len(name) < 2:
            continue
        found = _get(GEOCODING_URL, name=name, count=1, language="zh")
        if found.get("results"):
            return dict(found["results"][0])
    raise NothingFound(place)


def search(query: str) -> str:
    """Return short extracts from the best web pages."""
    if not query:
        raise NothingFound("nothing to search for")
    headers = (
        {"Authorization": f"Bearer {TAVILY_KEY}"}
        if TAVILY_KEY
        else {"X-Tavily-Access-Mode": "keyless"}
    )
    response = requests.post(
        SEARCH_URL,
        json={"query": query, "max_results": _RESULTS, "safe_search": True},
        headers=headers,
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    results = response.json().get("results") or []
    if not results:
        raise NothingFound(query)
    return "\n".join(
        f"{i}. {_plain(r.get('title', ''), 80)}：{_plain(r.get('content', ''))}"
        for i, r in enumerate(results[:_RESULTS], 1)
    )


def _plain(text: Any, limit: int = _RESULT_CHARS) -> str:
    """Reduce web text to words: no links, markup, or marks the pet's prompt uses."""
    text = re.sub(r"https?://\S+", "", str(text))
    text = re.sub(r"[\[\]【】（）()<>{}|*_#`~]", " ", text)
    text = "".join(c if c.isprintable() else " " for c in text)
    return " ".join(text.split())[:limit]


def _get(url: str, **params: Any) -> dict[str, Any]:
    response = requests.get(url, params=params, timeout=TIMEOUT)
    response.raise_for_status()
    return dict(response.json())
