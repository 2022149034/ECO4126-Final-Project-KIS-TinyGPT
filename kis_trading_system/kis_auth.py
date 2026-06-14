"""Configuration and authentication helpers for the KIS Open API."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import requests
import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "app_key": "",
    "app_secret": "",
    "account_no": "",
    "account_product_code": "01",
    "base_url": "https://openapivts.koreainvestment.com:29443",
    "paper_trading": True,
    "enable_live_orders": False,
    "symbol": "005930",
    "initial_cash": 1_000_000,
    "initial_position": 0,
    "initial_average_price": 0,
    "mock_current_price": 73_500,
    "simulation_seed": 42,
    "short_window": 5,
    "long_window": 20,
    "max_position_ratio": 0.20,
    "stop_loss_pct": 0.05,
    "take_profit_pct": 0.10,
    "max_daily_trades": 3,
}


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load non-secret YAML settings and overlay credentials from the environment."""
    config = dict(DEFAULT_CONFIG)
    config_path = Path(path) if path else Path(__file__).with_name("config.example.yaml")
    if config_path.is_file():
        with config_path.open(encoding="utf-8") as file:
            loaded = yaml.safe_load(file) or {}
        if not isinstance(loaded, dict):
            raise ValueError("KIS configuration must be a YAML mapping.")
        config.update(loaded)

    # Real KIS credentials belong in environment variables, never source control.
    environment_values = {
        "app_key": os.getenv("KIS_APP_KEY"),
        "app_secret": os.getenv("KIS_APP_SECRET"),
        "account_no": os.getenv("KIS_ACCOUNT_NO"),
        "account_product_code": os.getenv("KIS_ACCOUNT_PRODUCT_CODE"),
    }
    config.update({key: value for key, value in environment_values.items() if value})
    return config


def missing_credentials(config: dict[str, Any]) -> list[str]:
    """Return credential fields required for authenticated KIS requests."""
    required = ("app_key", "app_secret", "account_no")
    return [name for name in required if not config.get(name)]


def get_access_token(config: dict[str, Any], timeout: float = 10.0) -> str | None:
    """Retrieve a KIS OAuth token, or return None safely when unavailable.

    Simulation mode never requests a token. In real mode, app_key and app_secret
    are sent only to the official-style OAuth endpoint configured by base_url.
    """
    if bool(config.get("paper_trading", True)):
        return None
    missing = missing_credentials(config)
    if missing:
        print("KIS authentication skipped; missing: " + ", ".join(missing))
        return None

    response = requests.post(
        f"{str(config['base_url']).rstrip('/')}/oauth2/tokenP",
        json={
            "grant_type": "client_credentials",
            "appkey": config["app_key"],
            "appsecret": config["app_secret"],
        },
        timeout=timeout,
    )
    response.raise_for_status()
    token = response.json().get("access_token")
    if not token:
        raise RuntimeError("KIS token response did not contain access_token.")
    return str(token)

