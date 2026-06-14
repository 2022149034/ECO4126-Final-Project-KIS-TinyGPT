"""Convenience functions for obtaining and presenting market data."""

from __future__ import annotations

from kis_client import KISClient


def fetch_current_price(client: KISClient, symbol: str) -> int:
    return client.get_current_price(symbol)


def fetch_historical_prices(
    client: KISClient, symbol: str, count: int = 30
) -> list[int]:
    return client.get_daily_prices(symbol, count)


def print_market_summary(symbol: str, current_price: int, prices: list[int]) -> None:
    print(f"Current symbol: {symbol}")
    print(f"Current price: {current_price:,} KRW")
    print(f"Historical observations: {len(prices)}")
    print(f"Historical range: {min(prices):,} - {max(prices):,} KRW")

