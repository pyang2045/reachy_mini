"""Weather and web search, for questions the local model cannot answer.

Only the words looked up leave the machine, never audio or the conversation.
What comes back was written by strangers: it is trimmed, and used for a single
answer in which the pet can only talk (see `VoiceChat._answer_from`).
"""

import logging
import os
import re
import subprocess
from datetime import date
from functools import cache
from typing import Any

import requests

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("REACHY_PET_LOOKUP", "1") != "0"
# Used when someone asks about the weather without naming a place.
CITY = os.environ.get("REACHY_PET_CITY", "")
# Where the Tavily key is kept in the macOS keychain. Searching without a key is
# possible, but Tavily refuses it after very few searches.
KEYCHAIN_ITEM = "reachy-pet-tavily"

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


# The geocoder does not know these by their everyday names, or puts them in the
# wrong country.
_TAIWAN = {
    "台北": (25.04, 121.56), "新北": (25.01, 121.46), "桃園": (24.99, 121.30),
    "台中": (24.15, 120.67), "台南": (22.99, 120.21), "高雄": (22.63, 120.30),
    "基隆": (25.13, 121.74), "新竹": (24.80, 120.97), "嘉義": (23.48, 120.45),
    "苗栗": (24.56, 120.82), "彰化": (24.08, 120.54), "南投": (23.91, 120.68),
    "雲林": (23.71, 120.54), "屏東": (22.67, 120.49), "宜蘭": (24.76, 121.75),
    "花蓮": (23.98, 121.60), "台東": (22.76, 121.14), "澎湖": (23.57, 119.58),
    "金門": (24.43, 118.32), "馬祖": (26.16, 119.95),
}  # fmt: skip
_WEATHER = re.compile(
    r"天氣|天气|氣象|气象|氣溫|气温|溫度|温度|下雨|降雨|\b(?:weather|forecast)\b", re.I
)
_NOT_A_PLACE = re.compile(
    r"預報|预报|今天|明天|後天|后天|現在|现在|今晚|明早|這週|本週|週末|周末|一週|會不會|會|嗎|的"
    r"|\b(?:today|tomorrow|tonight|now|current|this|week|weekend|in|for|the|at)\b"
    r"|\d+月\d+日|[\d/\-?？,，。]+",
    re.I,
)


class NothingFound(RuntimeError):
    """The lookup worked but had no answer."""


def look_up(kind: str, words: str) -> str:
    """Return facts about the words, as text for the model to answer from."""
    words = " ".join(words.split())[:MAX_QUERY]
    if kind == "weather":
        return weather(words or CITY)
    if _WEATHER.search(words):
        # The model often asks for a search when the weather service knows better.
        place = " ".join(_NOT_A_PLACE.sub(" ", _WEATHER.sub(" ", words)).split())
        try:
            return weather(place or CITY)
        except NothingFound:
            pass  # not a place: "typhoon forecast", say
    return search(words)


@cache
def tavily_key() -> str:
    """Return the user's Tavily key from the environment or keychain, or ""."""
    if key := os.environ.get("TAVILY_API_KEY", ""):
        return key
    try:
        found = subprocess.run(
            ["security", "find-generic-password", "-s", KEYCHAIN_ITEM, "-w"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""  # not a Mac, or the keychain is locked
    return found.stdout.strip() if found.returncode == 0 else ""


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
    place = place.replace("臺", "台")
    short = place.rstrip("市縣县")
    if short in _TAIWAN:
        latitude, longitude = _TAIWAN[short]
        return {"name": short, "latitude": latitude, "longitude": longitude}
    for name in dict.fromkeys((place, short, f"{short}市")):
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
    key = tavily_key()
    headers = (
        {"Authorization": f"Bearer {key}"}
        if key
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
