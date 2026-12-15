"""Live outside weather fetcher (strictly separate from forecasting/detection models)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import requests

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


def _load_cached_weather(cache_path: Path, location_label: str) -> dict[str, Any]:
    if not cache_path.exists():
        return {
            "location": location_label,
            "temperature_c": None,
            "humidity_pct": None,
            "observed_at": "unavailable",
            "is_cached": True,
            "status_badge": "CACHED (offline; cache missing)",
            "source": "none",
            "separate_from_model": True,
        }
    with cache_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    hourly = raw.get("hourly", {})
    times = hourly.get("time", [])
    temps = hourly.get("temperature_2m", [])
    rhs = hourly.get("relative_humidity_2m", [])
    # Walk backwards to find last non-null observation in the offline archive cache
    for i in range(len(times) - 1, -1, -1):
        t_val = temps[i] if i < len(temps) else None
        if t_val is not None:
            rh_val = rhs[i] if i < len(rhs) else None
            return {
                "location": location_label,
                "temperature_c": round(float(t_val), 1),
                "humidity_pct": round(float(rh_val), 1) if rh_val is not None else None,
                "observed_at": str(times[i]),
                "is_cached": True,
                "status_badge": "CACHED (offline fallback)",
                "source": str(cache_path),
                "separate_from_model": True,
            }
    return {
        "location": location_label,
        "temperature_c": None,
        "humidity_pct": None,
        "observed_at": "empty_cache",
        "is_cached": True,
        "status_badge": "CACHED (offline; empty)",
        "source": str(cache_path),
        "separate_from_model": True,
    }


def fetch_live_outside_temperature(
    lat: float,
    lon: float,
    cache_path: str | Path,
    location_label: str = "Bangkok (Chulalongkorn)",
    timeout_sec: float = 4.0,
    force_offline: bool = False,
) -> dict[str, Any]:
    """Fetch live Open-Meteo current temperature; mark 'CACHED' cleanly when offline."""
    cache_file = Path(cache_path)
    if force_offline:
        return _load_cached_weather(cache_file, location_label)

    try:
        resp = requests.get(
            OPEN_METEO_FORECAST_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m",
                "timezone": "auto",
            },
            timeout=timeout_sec,
        )
        resp.raise_for_status()
        data = resp.json()
        cur = data.get("current", {})
        temp = cur.get("temperature_2m")
        if temp is None:
            return _load_cached_weather(cache_file, location_label)
        rh = cur.get("relative_humidity_2m")
        return {
            "location": location_label,
            "temperature_c": round(float(temp), 1),
            "humidity_pct": round(float(rh), 1) if rh is not None else None,
            "observed_at": str(cur.get("time", "")),
            "is_cached": False,
            "status_badge": "LIVE (Open-Meteo)",
            "source": OPEN_METEO_FORECAST_URL,
            "separate_from_model": True,
        }
    except Exception:
        return _load_cached_weather(cache_file, location_label)
