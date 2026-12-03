"""Weather tool using Open-Meteo (free, no API key required).

Two-step lookup:
  1. Geocode the city name -> latitude/longitude
  2. Fetch the current weather for those coordinates
"""

import json
import urllib.parse
import urllib.request

from .registry import tool

_GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
_WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

# WMO weather interpretation codes -> human-readable text
_WMO = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


def _get(url):
    with urllib.request.urlopen(url, timeout=10) as resp:
        return json.loads(resp.read().decode())


@tool()
def get_weather(city: str) -> str:
    """Get the current weather for a city (e.g. 'London', 'Tokyo', 'New York')."""
    geo = _get(_GEO_URL + "?" + urllib.parse.urlencode({"name": city, "count": 1}))
    results = geo.get("results") or []
    if not results:
        return f"Could not find a city named '{city}'."

    loc = results[0]
    lat, lon = loc["latitude"], loc["longitude"]

    w = _get(_WEATHER_URL + "?" + urllib.parse.urlencode({
        "latitude": lat,
        "longitude": lon,
        "current_weather": "true",
    }))
    cur = w.get("current_weather", {})

    temp = cur.get("temperature")
    wind = cur.get("windspeed")
    desc = _WMO.get(cur.get("weathercode"), "Unknown conditions")
    name = loc.get("name", city)
    country = loc.get("country", "")

    return (
        f"Weather in {name}, {country}: {desc}, {temp}°C, "
        f"wind {wind} km/h."
    )
