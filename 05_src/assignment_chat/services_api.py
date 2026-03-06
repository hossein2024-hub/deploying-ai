import requests


WEATHER_CODE_MAP = {
    0: "clear sky",
    1: "mostly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "foggy",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    61: "slight rain",
    63: "moderate rain",
    65: "heavy rain",
    71: "slight snow",
    73: "moderate snow",
    75: "heavy snow",
    80: "rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    95: "thunderstorm",
}


def weather_brief(city: str) -> str:
    """API-backed service using Open-Meteo geocoding + forecast endpoints."""
    geo = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1, "language": "en", "format": "json"},
        timeout=15,
    )
    geo.raise_for_status()
    geo_data = geo.json().get("results", [])
    if not geo_data:
        return f"I could not find '{city}'. Try a nearby major city name."

    place = geo_data[0]
    lat, lon = place["latitude"], place["longitude"]
    place_name = f"{place['name']}, {place.get('country', '')}".strip(", ")

    forecast = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,apparent_temperature,precipitation,weather_code,wind_speed_10m",
            "timezone": "auto",
        },
        timeout=15,
    )
    forecast.raise_for_status()
    current = forecast.json().get("current", {})

    code = current.get("weather_code")
    condition = WEATHER_CODE_MAP.get(code, "mixed conditions")
    temp = current.get("temperature_2m")
    feels_like = current.get("apparent_temperature")
    wind = current.get("wind_speed_10m")
    precip = current.get("precipitation")

    # Transform structured API output into a natural-language summary.
    return (
        f"Weather check for {place_name}: {condition}, {temp}C (feels like {feels_like}C), "
        f"wind around {wind} km/h, and current precipitation {precip} mm."
    )

