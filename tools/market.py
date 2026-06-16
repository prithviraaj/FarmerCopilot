"""
Agmarknet mandi/commodity price integration for FarmerCopilot.

Provides real-time and historical commodity prices from Indian agricultural
markets (mandis) via the Agmarknet API. Falls back to realistic mock data
when the API is unavailable.

Reference: https://agmarknet.gov.in
"""

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_AGMARKNET_BASE_URL = "https://api.data.gov.in/resource/9ef84268-d588-465a-a308-a864a43d0070"
_TIMEOUT = 30.0

# ---------------------------------------------------------------------------
# Realistic mock data for common Indian crops
# ---------------------------------------------------------------------------

_MOCK_PRICES: dict[str, dict[str, Any]] = {
    "wheat": {
        "commodity": "Wheat",
        "variety": "Lokwan",
        "markets": [
            {"market": "Indore", "state": "Madhya Pradesh", "min_price": 2050, "max_price": 2300, "modal_price": 2150},
            {"market": "Delhi", "state": "Delhi", "min_price": 2100, "max_price": 2350, "modal_price": 2200},
            {"market": "Lucknow", "state": "Uttar Pradesh", "min_price": 2000, "max_price": 2250, "modal_price": 2100},
        ],
    },
    "rice": {
        "commodity": "Rice",
        "variety": "Basmati",
        "markets": [
            {"market": "Karnal", "state": "Haryana", "min_price": 3200, "max_price": 4500, "modal_price": 3800},
            {"market": "Amritsar", "state": "Punjab", "min_price": 3100, "max_price": 4200, "modal_price": 3600},
            {"market": "Dehradun", "state": "Uttarakhand", "min_price": 3000, "max_price": 4000, "modal_price": 3500},
        ],
    },
    "tomato": {
        "commodity": "Tomato",
        "variety": "Local",
        "markets": [
            {"market": "Azadpur", "state": "Delhi", "min_price": 800, "max_price": 2500, "modal_price": 1500},
            {"market": "Kolar", "state": "Karnataka", "min_price": 600, "max_price": 2000, "modal_price": 1200},
            {"market": "Nashik", "state": "Maharashtra", "min_price": 700, "max_price": 2200, "modal_price": 1400},
        ],
    },
    "onion": {
        "commodity": "Onion",
        "variety": "Red",
        "markets": [
            {"market": "Lasalgaon", "state": "Maharashtra", "min_price": 1000, "max_price": 2200, "modal_price": 1800},
            {"market": "Azadpur", "state": "Delhi", "min_price": 1200, "max_price": 2400, "modal_price": 1900},
            {"market": "Bangalore", "state": "Karnataka", "min_price": 1100, "max_price": 2300, "modal_price": 1700},
        ],
    },
    "potato": {
        "commodity": "Potato",
        "variety": "Jyoti",
        "markets": [
            {"market": "Agra", "state": "Uttar Pradesh", "min_price": 600, "max_price": 1200, "modal_price": 900},
            {"market": "Indore", "state": "Madhya Pradesh", "min_price": 650, "max_price": 1300, "modal_price": 950},
            {"market": "Kolkata", "state": "West Bengal", "min_price": 550, "max_price": 1100, "modal_price": 850},
        ],
    },
    "soybean": {
        "commodity": "Soybean",
        "variety": "Yellow",
        "markets": [
            {"market": "Indore", "state": "Madhya Pradesh", "min_price": 4200, "max_price": 4800, "modal_price": 4500},
            {"market": "Nagpur", "state": "Maharashtra", "min_price": 4100, "max_price": 4700, "modal_price": 4400},
        ],
    },
    "cotton": {
        "commodity": "Cotton",
        "variety": "Medium Staple",
        "markets": [
            {"market": "Rajkot", "state": "Gujarat", "min_price": 5800, "max_price": 6500, "modal_price": 6200},
            {"market": "Nagpur", "state": "Maharashtra", "min_price": 5700, "max_price": 6400, "modal_price": 6100},
        ],
    },
    "sugarcane": {
        "commodity": "Sugarcane",
        "variety": "Local",
        "markets": [
            {"market": "Muzaffarnagar", "state": "Uttar Pradesh", "min_price": 315, "max_price": 350, "modal_price": 340},
            {"market": "Kolhapur", "state": "Maharashtra", "min_price": 300, "max_price": 340, "modal_price": 320},
        ],
    },
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def get_mandi_price(
    commodity: str,
    market: str = "",
    state: str = "",
) -> dict[str, Any]:
    """Fetch the latest mandi price for a commodity.

    Args:
        commodity: Crop/commodity name (e.g. ``wheat``, ``tomato``).
        market: Optional market/mandi name filter.
        state: Optional state name filter.

    Returns:
        Dict with keys: commodity, variety, market, state, min_price,
        max_price, modal_price, unit (₹/quintal), date.
    """
    # Try live API first
    result = await _fetch_live_price(commodity, market, state)
    if result:
        return result

    # Fallback to mock
    logger.info("Using mock mandi price for '%s'", commodity)
    return _mock_mandi_price(commodity, market, state)


async def get_price_trend(
    commodity: str,
    market: str = "",
    days: int = 7,
) -> list[dict[str, Any]]:
    """Fetch price trend for a commodity over recent days.

    Args:
        commodity: Crop/commodity name.
        market: Optional market name.
        days: Number of historical days (default 7).

    Returns:
        List of dicts, each with: date, min_price, max_price, modal_price.
        Ordered chronologically (oldest first).
    """
    # Try live API
    trend = await _fetch_live_trend(commodity, market, days)
    if trend:
        return trend

    # Fallback to mock trend
    logger.info("Using mock price trend for '%s'", commodity)
    return _mock_price_trend(commodity, market, days)


async def get_nearby_markets(
    state: str,
    commodity: str = "",
) -> list[dict[str, Any]]:
    """List agricultural markets in a state, optionally filtered by commodity.

    Args:
        state: Indian state name (e.g. ``Maharashtra``, ``Uttar Pradesh``).
        commodity: Optional commodity filter.

    Returns:
        List of dicts with: market, state, district, commodities_traded.
    """
    # Try live API
    markets = await _fetch_live_markets(state, commodity)
    if markets:
        return markets

    # Fallback to mock
    logger.info("Using mock market list for state '%s'", state)
    return _mock_nearby_markets(state, commodity)


# ---------------------------------------------------------------------------
# Live API calls
# ---------------------------------------------------------------------------

async def _fetch_live_price(
    commodity: str,
    market: str,
    state: str,
) -> dict[str, Any] | None:
    """Attempt to fetch price from Agmarknet / data.gov.in API."""
    try:
        params: dict[str, Any] = {
            "api-key": "579b464db66ec23bdd000001cdd3946e44ce4aad7209ff7b23ac571b",  # Public demo key
            "format": "json",
            "limit": 5,
            "filters[commodity]": commodity.title(),
        }
        if market:
            params["filters[market]"] = market.title()
        if state:
            params["filters[state]"] = state.title()

        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            resp = await client.get(_AGMARKNET_BASE_URL, params=params)
            resp.raise_for_status()
            data = resp.json()

        records = data.get("records", [])
        if not records:
            return None

        rec = records[0]
        result = {
            "commodity": rec.get("commodity", commodity.title()),
            "variety": rec.get("variety", ""),
            "market": rec.get("market", market),
            "state": rec.get("state", state),
            "district": rec.get("district", ""),
            "min_price": _to_float(rec.get("min_price")),
            "max_price": _to_float(rec.get("max_price")),
            "modal_price": _to_float(rec.get("modal_price")),
            "unit": "₹/quintal",
            "date": rec.get("arrival_date", ""),
        }
        logger.info("Live mandi price: %s @ %s = ₹%s/q", result["commodity"], result["market"], result["modal_price"])
        return result

    except httpx.HTTPStatusError as exc:
        logger.warning("Agmarknet API HTTP error %s", exc.response.status_code)
        return None
    except Exception as exc:
        logger.warning("Agmarknet API error: %s", exc)
        return None


async def _fetch_live_trend(
    commodity: str,
    market: str,
    days: int,
) -> list[dict[str, Any]] | None:
    """Attempt to fetch historical prices from the API."""
    try:
        params: dict[str, Any] = {
            "api-key": "579b464db66ec23bdd000001cdd3946e44ce4aad7209ff7b23ac571b",
            "format": "json",
            "limit": days * 3,
            "filters[commodity]": commodity.title(),
        }
        if market:
            params["filters[market]"] = market.title()

        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            resp = await client.get(_AGMARKNET_BASE_URL, params=params)
            resp.raise_for_status()
            data = resp.json()

        records = data.get("records", [])
        if not records:
            return None

        trend: list[dict[str, Any]] = []
        seen_dates: set[str] = set()
        for rec in records:
            date = rec.get("arrival_date", "")
            if date and date not in seen_dates:
                seen_dates.add(date)
                trend.append({
                    "date": date,
                    "market": rec.get("market", market),
                    "min_price": _to_float(rec.get("min_price")),
                    "max_price": _to_float(rec.get("max_price")),
                    "modal_price": _to_float(rec.get("modal_price")),
                    "unit": "₹/quintal",
                })

        # Sort by date
        trend.sort(key=lambda x: x["date"])
        logger.info("Live price trend: %d data points for %s", len(trend), commodity)
        return trend if trend else None

    except Exception as exc:
        logger.warning("Agmarknet trend API error: %s", exc)
        return None


async def _fetch_live_markets(state: str, commodity: str) -> list[dict[str, Any]] | None:
    """Attempt to fetch market list from the API."""
    try:
        params: dict[str, Any] = {
            "api-key": "579b464db66ec23bdd000001cdd3946e44ce4aad7209ff7b23ac571b",
            "format": "json",
            "limit": 20,
            "filters[state]": state.title(),
        }
        if commodity:
            params["filters[commodity]"] = commodity.title()

        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            resp = await client.get(_AGMARKNET_BASE_URL, params=params)
            resp.raise_for_status()
            data = resp.json()

        records = data.get("records", [])
        if not records:
            return None

        markets: list[dict[str, Any]] = []
        seen: set[str] = set()
        for rec in records:
            mkt = rec.get("market", "")
            if mkt and mkt not in seen:
                seen.add(mkt)
                markets.append({
                    "market": mkt,
                    "state": rec.get("state", state),
                    "district": rec.get("district", ""),
                    "commodity_available": rec.get("commodity", ""),
                })

        logger.info("Live markets: found %d markets in %s", len(markets), state)
        return markets if markets else None

    except Exception as exc:
        logger.warning("Agmarknet markets API error: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Mock implementations
# ---------------------------------------------------------------------------

def _mock_mandi_price(commodity: str, market: str, state: str) -> dict[str, Any]:
    """Return realistic mock mandi price data."""
    key = commodity.lower().strip()
    crop_data = _MOCK_PRICES.get(key)

    if not crop_data:
        # Generic fallback for unknown commodities
        return {
            "commodity": commodity.title(),
            "variety": "Local",
            "market": market or "Local Mandi",
            "state": state or "Madhya Pradesh",
            "district": "",
            "min_price": 1500.0,
            "max_price": 2500.0,
            "modal_price": 2000.0,
            "unit": "₹/quintal",
            "date": datetime.now(tz=timezone.utc).strftime("%Y-%m-%d"),
            "_mock": True,
        }

    # Find matching market or return first
    market_data = crop_data["markets"][0]
    for m in crop_data["markets"]:
        if market and market.lower() in m["market"].lower():
            market_data = m
            break
        if state and state.lower() in m["state"].lower():
            market_data = m
            break

    return {
        "commodity": crop_data["commodity"],
        "variety": crop_data["variety"],
        "market": market_data["market"],
        "state": market_data["state"],
        "district": "",
        "min_price": float(market_data["min_price"]),
        "max_price": float(market_data["max_price"]),
        "modal_price": float(market_data["modal_price"]),
        "unit": "₹/quintal",
        "date": datetime.now(tz=timezone.utc).strftime("%Y-%m-%d"),
        "_mock": True,
    }


def _mock_price_trend(commodity: str, market: str, days: int) -> list[dict[str, Any]]:
    """Generate a realistic mock price trend with daily variation."""
    key = commodity.lower().strip()
    crop_data = _MOCK_PRICES.get(key)
    base_price = 2000.0

    if crop_data:
        market_data = crop_data["markets"][0]
        for m in crop_data["markets"]:
            if market and market.lower() in m["market"].lower():
                market_data = m
                break
        base_price = float(market_data["modal_price"])

    today = datetime.now(tz=timezone.utc).date()
    trend: list[dict[str, Any]] = []

    for i in range(days, 0, -1):
        date = today - timedelta(days=i)
        # Simulate small daily fluctuations (±3%)
        variation = ((hash(f"{commodity}{date}") % 60) - 30) / 1000.0  # ±3%
        modal = round(base_price * (1 + variation), 2)
        trend.append({
            "date": date.isoformat(),
            "market": market or (crop_data["markets"][0]["market"] if crop_data else "Local Mandi"),
            "min_price": round(modal * 0.92, 2),
            "max_price": round(modal * 1.08, 2),
            "modal_price": modal,
            "unit": "₹/quintal",
            "_mock": True,
        })

    return trend


def _mock_nearby_markets(state: str, commodity: str) -> list[dict[str, Any]]:
    """Return mock market list for a state."""
    state_markets: dict[str, list[dict[str, str]]] = {
        "maharashtra": [
            {"market": "Lasalgaon", "district": "Nashik", "commodities": "Onion, Tomato, Grapes"},
            {"market": "Pune", "district": "Pune", "commodities": "Wheat, Rice, Vegetables"},
            {"market": "Nagpur", "district": "Nagpur", "commodities": "Cotton, Soybean, Oranges"},
            {"market": "Solapur", "district": "Solapur", "commodities": "Pomegranate, Onion, Jowar"},
            {"market": "Sangli", "district": "Sangli", "commodities": "Turmeric, Sugarcane, Grapes"},
        ],
        "uttar pradesh": [
            {"market": "Agra", "district": "Agra", "commodities": "Potato, Wheat, Mustard"},
            {"market": "Lucknow", "district": "Lucknow", "commodities": "Wheat, Rice, Vegetables"},
            {"market": "Muzaffarnagar", "district": "Muzaffarnagar", "commodities": "Sugarcane, Wheat, Rice"},
            {"market": "Varanasi", "district": "Varanasi", "commodities": "Vegetables, Fruits, Grains"},
        ],
        "madhya pradesh": [
            {"market": "Indore", "district": "Indore", "commodities": "Wheat, Soybean, Cotton"},
            {"market": "Bhopal", "district": "Bhopal", "commodities": "Wheat, Gram, Vegetables"},
            {"market": "Neemuch", "district": "Neemuch", "commodities": "Garlic, Coriander, Wheat"},
        ],
        "karnataka": [
            {"market": "Bangalore", "district": "Bangalore", "commodities": "Vegetables, Fruits, Flowers"},
            {"market": "Kolar", "district": "Kolar", "commodities": "Tomato, Mango, Ragi"},
            {"market": "Hubli", "district": "Dharwad", "commodities": "Cotton, Jowar, Groundnut"},
        ],
        "punjab": [
            {"market": "Amritsar", "district": "Amritsar", "commodities": "Wheat, Rice, Basmati"},
            {"market": "Ludhiana", "district": "Ludhiana", "commodities": "Wheat, Rice, Vegetables"},
            {"market": "Jalandhar", "district": "Jalandhar", "commodities": "Wheat, Potato, Vegetables"},
        ],
        "haryana": [
            {"market": "Karnal", "district": "Karnal", "commodities": "Basmati Rice, Wheat"},
            {"market": "Hisar", "district": "Hisar", "commodities": "Cotton, Mustard, Wheat"},
        ],
    }

    key = state.lower().strip()
    markets = state_markets.get(key, [
        {"market": f"{state} Main Mandi", "district": state, "commodities": "Various crops"},
        {"market": f"{state} City Market", "district": state, "commodities": "Vegetables, Grains"},
    ])

    result: list[dict[str, Any]] = []
    for m in markets:
        if commodity and commodity.lower() not in m["commodities"].lower():
            continue
        result.append({
            "market": m["market"],
            "state": state.title(),
            "district": m["district"],
            "commodities_traded": m["commodities"],
            "_mock": True,
        })

    return result if result else [{
        "market": f"{state.title()} Main Mandi",
        "state": state.title(),
        "district": "",
        "commodities_traded": commodity.title() if commodity else "Various crops",
        "_mock": True,
    }]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_float(val: Any) -> float:
    """Safely convert a value to float."""
    if val is None:
        return 0.0
    try:
        return float(val)
    except (ValueError, TypeError):
        return 0.0
