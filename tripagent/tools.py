"""Mock flight, hotel and weather tools.

Everything here is deterministic: the same arguments always return the same
data (seeded with sha256, never Python's salted ``hash``). That is what makes
the regression suite meaningful: if a case's result changes, the agent changed,
not the world.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import date, datetime, timedelta

# canonical name -> (IATA code, lat, lon, utc offset hours, price level 1-5, rainy-ness 0-1)
CITIES: dict[str, tuple[str, float, float, int, int, float]] = {
    "New York": ("JFK", 40.64, -73.78, -5, 5, 0.30),
    "San Francisco": ("SFO", 37.62, -122.38, -8, 5, 0.20),
    "Chicago": ("ORD", 41.98, -87.90, -6, 4, 0.30),
    "Seattle": ("SEA", 47.45, -122.31, -8, 4, 0.55),
    "Miami": ("MIA", 25.79, -80.29, -5, 3, 0.35),
    "Cancun": ("CUN", 21.04, -86.87, -5, 2, 0.25),
    "London": ("LHR", 51.47, -0.45, 0, 5, 0.50),
    "Paris": ("CDG", 49.01, 2.55, 1, 5, 0.40),
    "Rome": ("FCO", 41.80, 12.25, 1, 3, 0.25),
    "Barcelona": ("BCN", 41.30, 2.08, 1, 3, 0.20),
    "Lisbon": ("LIS", 38.77, -9.13, 0, 2, 0.25),
    "Berlin": ("BER", 52.37, 13.50, 1, 3, 0.40),
    "Reykjavik": ("KEF", 63.99, -22.62, 0, 4, 0.60),
    "Dubai": ("DXB", 25.25, 55.36, 4, 4, 0.05),
    "Tokyo": ("HND", 35.55, 139.78, 9, 4, 0.35),
    "Sydney": ("SYD", -33.94, 151.18, 10, 4, 0.30),
}

ALIASES = {
    "nyc": "New York", "new york city": "New York", "sf": "San Francisco",
    "barca": "Barcelona", "roma": "Rome", "lisboa": "Lisbon",
}
_BY_CODE = {v[0]: k for k, v in CITIES.items()}
_BY_NAME = {k.lower(): k for k in CITIES}


class ToolError(Exception):
    """Raised for bad input; the agent sees it as an is_error tool_result."""


def canonical_city(value: str) -> str:
    """Map a city name, alias or IATA code to its canonical name."""
    if not isinstance(value, str) or not value.strip():
        raise ToolError("city must be a non-empty string")
    v = value.strip()
    if v.upper() in _BY_CODE:
        return _BY_CODE[v.upper()]
    key = v.lower().split(",")[0].strip()
    if key in _BY_NAME:
        return _BY_NAME[key]
    if key in ALIASES:
        return ALIASES[key]
    raise ToolError(
        f"Unknown city '{value}'. Supported cities: {', '.join(sorted(CITIES))}."
    )


def _parse_date(value: str, field: str) -> date:
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except (TypeError, ValueError):
        raise ToolError(f"{field} must be a date in YYYY-MM-DD format, got {value!r}")


def _seed(*parts: object) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest(), 16)


def _distance_km(a: str, b: str) -> float:
    _, lat1, lon1, *_ = CITIES[a]
    _, lat2, lon2, *_ = CITIES[b]
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


# --------------------------------------------------------------------------- weather

_CONDITIONS = ["sunny", "partly cloudy", "cloudy", "rain", "thunderstorms"]


def get_weather(city: str, date: str) -> dict:
    name = canonical_city(city)
    d = _parse_date(date, "date")
    _, lat, _, _, _, rainy = CITIES[name]
    s = _seed("weather", name, d.isoformat())
    # crude climate: warmer near the equator, seasonal swing flipped in the south
    base = 34 - abs(lat) * 0.42
    swing = 0.0 if abs(lat) < 23 else 10.0
    season = math.cos((d.timetuple().tm_yday - 196) / 365 * 2 * math.pi)
    if lat < 0:
        season = -season
    high = round(base + swing * season + (s % 7) - 3)
    low = high - 6 - (s >> 8) % 4
    roll = ((s >> 16) % 1000) / 1000
    if roll < rainy * 0.75:
        condition = "rain"
    elif roll < rainy:
        condition = "thunderstorms" if high > 22 else "cloudy"
    else:
        condition = _CONDITIONS[(s >> 24) % 2]  # sunny / partly cloudy
    if condition == "rain" and high <= 1:
        condition = "snow"
    precip = {"sunny": 0, "partly cloudy": 10, "cloudy": 25, "rain": 80,
              "thunderstorms": 70, "snow": 85}[condition]
    return {
        "city": name,
        "date": d.isoformat(),
        "condition": condition,
        "high_c": high,
        "low_c": low,
        "precipitation_chance_pct": precip,
    }


# --------------------------------------------------------------------------- flights

_AIRLINES = ["SkyBridge", "Meridian Air", "Polar Wings", "Atlas Airways", "Coastline"]


def search_flights(origin: str, destination: str, date: str) -> dict:
    o, dst = canonical_city(origin), canonical_city(destination)
    if o == dst:
        raise ToolError("origin and destination must be different cities")
    d = _parse_date(date, "date")
    km = _distance_km(o, dst)
    duration_min = int(km / 820 * 60 + 40)
    tz_shift = CITIES[dst][3] - CITIES[o][3]
    flights = []
    for i in range(3):
        s = _seed("flight", o, dst, d.isoformat(), i)
        dep_min = 6 * 60 + (s % 15) * 60 + ((s >> 4) % 4) * 15  # 06:00 - 20:45
        stops = 0 if km < 9000 and i < 2 else 1
        dur = duration_min + stops * (90 + (s >> 9) % 120)
        dep = datetime.combine(d, datetime.min.time()) + timedelta(minutes=dep_min)
        arr = dep + timedelta(minutes=dur, hours=tz_shift)
        price = int((70 + km * 0.085) * (0.75 + ((s >> 12) % 60) / 100) * (0.85 if stops else 1))
        flights.append({
            "flight_id": f"{_AIRLINES[s % 5][:2].upper()}{100 + (s >> 20) % 900}",
            "airline": _AIRLINES[s % 5],
            "origin": CITIES[o][0],
            "destination": CITIES[dst][0],
            "departure": dep.strftime("%Y-%m-%dT%H:%M"),
            "arrival": arr.strftime("%Y-%m-%dT%H:%M"),
            "duration_minutes": dur,
            "stops": stops,
            "price_usd": price,
        })
    flights.sort(key=lambda f: f["price_usd"])
    return {"origin": o, "destination": dst, "date": d.isoformat(), "flights": flights}


# --------------------------------------------------------------------------- hotels

_HOTEL_PREFIX = ["The Grand", "Hotel", "Harbor View", "Old Town Inn", "Skyline Suites",
                 "Garden House", "The Lantern", "Riverside Lodge"]


def search_hotels(city: str, check_in: str, check_out: str) -> dict:
    name = canonical_city(city)
    cin, cout = _parse_date(check_in, "check_in"), _parse_date(check_out, "check_out")
    nights = (cout - cin).days
    if nights <= 0:
        raise ToolError("check_out must be after check_in")
    if nights > 30:
        raise ToolError("stays longer than 30 nights are not supported")
    level = CITIES[name][4]
    hotels = []
    for i in range(3):
        s = _seed("hotel", name, i)  # hotel identity is stable per city
        p = _seed("hotel-price", name, i, cin.isoformat())
        nightly = int((40 + level * 35) * (0.7 + (s % 90) / 100) * (0.9 + (p % 25) / 100))
        hotels.append({
            "hotel_id": f"H-{CITIES[name][0]}-{i + 1}",
            "name": f"{_HOTEL_PREFIX[s % len(_HOTEL_PREFIX)]} {name}"
                    if s % 2 else f"{name} {_HOTEL_PREFIX[s % len(_HOTEL_PREFIX)].split()[-1]}",
            "stars": 3 + (s >> 6) % 3,
            "rating": round(7 + ((s >> 10) % 30) / 10, 1),
            "nightly_usd": nightly,
            "total_usd": nightly * nights,
        })
    hotels.sort(key=lambda h: h["nightly_usd"])
    return {"city": name, "check_in": cin.isoformat(), "check_out": cout.isoformat(),
            "nights": nights, "hotels": hotels}


# --------------------------------------------------------------------------- registry

TOOL_FUNCS = {
    "get_weather": get_weather,
    "search_flights": search_flights,
    "search_hotels": search_hotels,
}

TOOL_SCHEMAS = [
    {
        "name": "get_weather",
        "description": "Get the weather forecast for one city on one date. Returns condition "
                       "(sunny, partly cloudy, cloudy, rain, thunderstorms, snow) and high/low in Celsius.",
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name or IATA airport code"},
                "date": {"type": "string", "description": "YYYY-MM-DD"},
            },
            "required": ["city", "date"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_flights",
        "description": "Search one-way flights between two cities on a date. Returns up to 3 "
                       "flights sorted by price, with local departure/arrival times.",
        "input_schema": {
            "type": "object",
            "properties": {
                "origin": {"type": "string", "description": "City name or IATA code"},
                "destination": {"type": "string", "description": "City name or IATA code"},
                "date": {"type": "string", "description": "Departure date, YYYY-MM-DD"},
            },
            "required": ["origin", "destination", "date"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_hotels",
        "description": "Search hotels in a city for a stay. Returns up to 3 hotels sorted by "
                       "nightly price, with the total for the stay.",
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name or IATA code"},
                "check_in": {"type": "string", "description": "YYYY-MM-DD"},
                "check_out": {"type": "string", "description": "YYYY-MM-DD, after check_in"},
            },
            "required": ["city", "check_in", "check_out"],
            "additionalProperties": False,
        },
    },
]


def execute_tool(name: str, args: dict) -> tuple[str, bool]:
    """Run a mock tool. Returns (json_text, is_error)."""
    func = TOOL_FUNCS.get(name)
    if func is None:
        return json.dumps({"error": f"unknown tool {name}"}), True
    expected = set(next(t for t in TOOL_SCHEMAS if t["name"] == name)["input_schema"]["required"])
    if not isinstance(args, dict) or set(args) != expected:
        return json.dumps({"error": f"{name} takes exactly these arguments: {sorted(expected)}"}), True
    try:
        return json.dumps(func(**args)), False
    except ToolError as e:
        return json.dumps({"error": str(e)}), True
