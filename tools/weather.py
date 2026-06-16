"""
Open-Meteo weather API integration for FarmerCopilot.

Provides current conditions, multi-day forecasts, and agriculture-specific
weather advisories. Open-Meteo is free and requires no API key.

Docs: https://open-meteo.com/en/docs
"""

import logging
from datetime import datetime, timezone
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_BASE_URL = "https://api.open-meteo.com/v1/forecast"
_TIMEOUT = 30.0


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------

async def get_weather_forecast(
    latitude: float,
    longitude: float,
    days: int = 7,
) -> dict[str, Any]:
    """Fetch a multi-day weather forecast for a given location.

    Args:
        latitude: Location latitude (e.g. 28.6139 for Delhi).
        longitude: Location longitude (e.g. 77.2090 for Delhi).
        days: Number of forecast days (1–16, default 7).

    Returns:
        Structured dict with keys:
        - ``location``: ``{latitude, longitude}``
        - ``daily``: list of dicts per day with temperature_min, temperature_max,
          precipitation_probability, humidity_mean, wind_speed_max, weather_description.
        - ``units``: unit labels.
    """
    params: dict[str, Any] = {
        "latitude": latitude,
        "longitude": longitude,
        "daily": ",".join([
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_probability_max",
            "relative_humidity_2m_mean",  
            "wind_speed_10m_max",
            "weather_code",
        ]),
        "timezone": "Asia/Kolkata",
        "forecast_days": min(days, 16),
    }

    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            resp = await client.get(_BASE_URL, params=params)
            resp.raise_for_status()
            data = resp.json()

        daily_raw = data.get("daily", {})
        dates = daily_raw.get("time", [])
        forecasts: list[dict[str, Any]] = []

        for i, date in enumerate(dates):
            forecasts.append({
                "date": date,
                "temperature_max_c": _safe_index(daily_raw.get("temperature_2m_max"), i),
                "temperature_min_c": _safe_index(daily_raw.get("temperature_2m_min"), i),
                "precipitation_probability_pct": _safe_index(daily_raw.get("precipitation_probability_max"), i),
                "humidity_mean_pct": _safe_index(daily_raw.get("relative_humidity_2m_mean"), i),
                "wind_speed_max_kmh": _safe_index(daily_raw.get("wind_speed_10m_max"), i),
                "weather_description": _weather_code_to_text(
                    _safe_index(daily_raw.get("weather_code"), i)
                ),
            })

        result = {
            "location": {"latitude": latitude, "longitude": longitude},
            "daily": forecasts,
            "units": {
                "temperature": "°C",
                "precipitation_probability": "%",
                "humidity": "%",
                "wind_speed": "km/h",
            },
        }
        logger.info("Weather forecast fetched: %d days for (%.4f, %.4f)", len(forecasts), latitude, longitude)
        return result

    except httpx.HTTPStatusError as exc:
        logger.error("Open-Meteo HTTP error %s: %s", exc.response.status_code, exc.response.text)
        return _mock_forecast(latitude, longitude, days)
    except Exception as exc:
        logger.error("Weather forecast failed: %s", exc)
        return _mock_forecast(latitude, longitude, days)


async def get_current_weather(latitude: float, longitude: float) -> dict[str, Any]:
    """Fetch current weather conditions for a given location.

    Args:
        latitude: Location latitude.
        longitude: Location longitude.

    Returns:
        Dict with keys: temperature_c, humidity_pct, wind_speed_kmh,
        precipitation_mm, weather_description, observation_time.
    """
    params: dict[str, Any] = {
        "latitude": latitude,
        "longitude": longitude,
        "current": ",".join([
            "temperature_2m",
            "relative_humidity_2m",
            "wind_speed_10m",
            "precipitation",
            "weather_code",
        ]),
        "timezone": "Asia/Kolkata",
    }

    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            resp = await client.get(_BASE_URL, params=params)
            resp.raise_for_status()
            data = resp.json()

        current = data.get("current", {})
        result = {
            "location": {"latitude": latitude, "longitude": longitude},
            "temperature_c": current.get("temperature_2m"),
            "humidity_pct": current.get("relative_humidity_2m"),
            "wind_speed_kmh": current.get("wind_speed_10m"),
            "precipitation_mm": current.get("precipitation"),
            "weather_description": _weather_code_to_text(current.get("weather_code")),
            "observation_time": current.get("time", ""),
        }
        logger.info("Current weather fetched for (%.4f, %.4f): %.1f°C", latitude, longitude, result["temperature_c"] or 0)
        return result

    except httpx.HTTPStatusError as exc:
        logger.error("Open-Meteo current weather HTTP error %s: %s", exc.response.status_code, exc.response.text)
        return _mock_current(latitude, longitude)
    except Exception as exc:
        logger.error("Current weather failed: %s", exc)
        return _mock_current(latitude, longitude)


async def get_agricultural_advisory(latitude: float, longitude: float) -> str:
    """Generate an agriculture-specific weather advisory.

    Analyses current and forecast weather to produce actionable advice on:
    - Sowing / planting conditions
    - Spraying conditions (wind, rain)
    - Irrigation needs
    - Frost / heat warnings
    - General farming recommendations

    Args:
        latitude: Location latitude.
        longitude: Location longitude.

    Returns:
        Human-readable advisory string (in English; translate downstream as needed).
    """
    try:
        current = await get_current_weather(latitude, longitude)
        forecast = await get_weather_forecast(latitude, longitude, days=5)
    except Exception as exc:
        logger.error("Failed to fetch weather for advisory: %s", exc)
        return "Weather data unavailable. Please try again later."

    advisories: list[str] = []

    # --- Temperature analysis ---
    temp = current.get("temperature_c")
    if temp is not None:
        if temp >= 42:
            advisories.append(
                f"🔴 HEAT ALERT: Temperature is {temp}°C. Avoid fieldwork between 11 AM–4 PM. "
                "Ensure livestock have shade and water. Consider emergency irrigation."
            )
        elif temp >= 38:
            advisories.append(
                f"🟠 Heat advisory: Temperature is {temp}°C. Limit outdoor work to early morning/evening. "
                "Ensure adequate irrigation for standing crops."
            )
        elif temp <= 4:
            advisories.append(
                f"🔵 FROST WARNING: Temperature is {temp}°C. Cover sensitive crops and seedlings. "
                "Apply light irrigation to protect roots. Avoid pruning."
            )
        elif temp <= 10:
            advisories.append(
                f"🟡 Cold advisory: Temperature is {temp}°C. Monitor crops for frost damage, "
                "especially vegetables and young saplings."
            )

    # --- Wind analysis (spraying conditions) ---
    wind = current.get("wind_speed_kmh")
    if wind is not None:
        if wind > 20:
            advisories.append(
                f"💨 High wind ({wind} km/h): Do NOT spray pesticides or herbicides today. "
                "Spray drift will reduce effectiveness and may damage neighbouring crops."
            )
        elif wind > 12:
            advisories.append(
                f"💨 Moderate wind ({wind} km/h): Spraying conditions are marginal. "
                "If spraying, use coarse droplets and low boom height."
            )
        else:
            advisories.append(
                f"✅ Wind speed ({wind} km/h) is suitable for spraying operations."
            )

    # --- Precipitation analysis ---
    daily = forecast.get("daily", [])
    rain_days: list[str] = []
    for day in daily[:5]:
        prob = day.get("precipitation_probability_pct")
        if prob is not None and prob >= 60:
            rain_days.append(f"{day['date']} ({prob}%)")

    if rain_days:
        advisories.append(
            f"🌧️ Rain expected on: {', '.join(rain_days)}. "
            "Postpone fertiliser application and harvesting if possible. "
            "Ensure field drainage channels are clear."
        )
    else:
        advisories.append(
            "☀️ No significant rain expected in the next 5 days. "
            "Plan irrigation accordingly — check soil moisture levels."
        )

    # --- Sowing conditions ---
    humidity = current.get("humidity_pct")
    if temp is not None and humidity is not None:
        if 20 <= temp <= 35 and 40 <= humidity <= 80 and (wind or 0) <= 15:
            advisories.append("🌱 Sowing conditions are GOOD. Suitable for planting and transplanting.")
        elif temp is not None and (temp < 10 or temp > 40):
            advisories.append("⚠️ Sowing conditions are POOR due to extreme temperature. Delay planting.")

    # --- Irrigation needs ---
    if humidity is not None and temp is not None:
        if humidity < 40 and temp > 30:
            advisories.append(
                "💧 Low humidity and high temperature — crops may be under moisture stress. "
                "Irrigate if soil moisture is below field capacity."
            )

    if not advisories:
        advisories.append("Conditions appear normal. Continue regular farming operations.")

    header = f"🌾 Agricultural Weather Advisory — ({latitude:.2f}°N, {longitude:.2f}°E)\n"
    return header + "\n".join(f"• {a}" for a in advisories)


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------

def _safe_index(lst: list | None, idx: int, default: Any = None) -> Any:
    """Safely index a list, returning *default* if out of bounds or None."""
    if lst is None:
        return default
    try:
        return lst[idx]
    except (IndexError, TypeError):
        return default


def _weather_code_to_text(code: int | None) -> str:
    """Convert WMO weather interpretation code to human-readable text.

    Reference: https://open-meteo.com/en/docs (WMO Weather interpretation codes)
    """
    if code is None:
        return "Unknown"

    wmo_codes: dict[int, str] = {
        0: "Clear sky",
        1: "Mainly clear",
        2: "Partly cloudy",
        3: "Overcast",
        45: "Fog",
        48: "Depositing rime fog",
        51: "Light drizzle",
        53: "Moderate drizzle",
        55: "Dense drizzle",
        56: "Light freezing drizzle",
        57: "Dense freezing drizzle",
        61: "Slight rain",
        63: "Moderate rain",
        65: "Heavy rain",
        66: "Light freezing rain",
        67: "Heavy freezing rain",
        71: "Slight snowfall",
        73: "Moderate snowfall",
        75: "Heavy snowfall",
        77: "Snow grains",
        80: "Slight rain showers",
        81: "Moderate rain showers",
        82: "Violent rain showers",
        85: "Slight snow showers",
        86: "Heavy snow showers",
        95: "Thunderstorm",
        96: "Thunderstorm with slight hail",
        99: "Thunderstorm with heavy hail",
    }
    return wmo_codes.get(code, f"Weather code {code}")


# ------------------------------------------------------------------
# Mock / fallback data
# ------------------------------------------------------------------

def _mock_forecast(latitude: float, longitude: float, days: int) -> dict[str, Any]:
    """Return realistic mock forecast data for development/testing."""
    from datetime import timedelta

    today = datetime.now(tz=timezone.utc).date()
    daily: list[dict[str, Any]] = []
    for i in range(min(days, 7)):
        date = today + timedelta(days=i)
        daily.append({
            "date": date.isoformat(),
            "temperature_max_c": 34.0 + (i % 3),
            "temperature_min_c": 22.0 + (i % 2),
            "precipitation_probability_pct": [10, 20, 60, 80, 30, 15, 5][i % 7],
            "humidity_mean_pct": 55 + (i * 3) % 20,
            "wind_speed_max_kmh": 8.0 + (i * 2),
            "weather_description": ["Clear sky", "Partly cloudy", "Slight rain",
                                     "Moderate rain", "Mainly clear", "Overcast", "Clear sky"][i % 7],
        })

    return {
        "location": {"latitude": latitude, "longitude": longitude},
        "daily": daily,
        "units": {
            "temperature": "°C",
            "precipitation_probability": "%",
            "humidity": "%",
            "wind_speed": "km/h",
        },
        "_mock": True,
    }


def _mock_current(latitude: float, longitude: float) -> dict[str, Any]:
    """Return realistic mock current weather for development/testing."""
    return {
        "location": {"latitude": latitude, "longitude": longitude},
        "temperature_c": 32.5,
        "humidity_pct": 58,
        "wind_speed_kmh": 12.0,
        "precipitation_mm": 0.0,
        "weather_description": "Partly cloudy",
        "observation_time": datetime.now(tz=timezone.utc).isoformat(),
        "_mock": True,
    }
