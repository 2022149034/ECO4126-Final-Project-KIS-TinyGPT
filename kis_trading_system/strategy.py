"""Moving-average crossover strategy used by the educational trader."""

from __future__ import annotations

BUY = "BUY"
SELL = "SELL"
HOLD = "HOLD"


def generate_signal(
    prices: list[int | float], short_window: int = 5, long_window: int = 20
) -> str:
    """Return BUY, SELL, or HOLD from short and long simple moving averages.

    The short moving average represents recent price momentum. The long moving
    average represents the broader trend. A short average above the long average
    produces a BUY signal; below it produces a SELL signal. Equal averages or
    insufficient observations produce a HOLD signal.
    """
    if not 0 < short_window < long_window:
        raise ValueError("Require 0 < short_window < long_window.")
    if len(prices) < long_window:
        return HOLD

    short_average = sum(prices[-short_window:]) / short_window
    long_average = sum(prices[-long_window:]) / long_window
    if short_average > long_average:
        return BUY
    if short_average < long_average:
        return SELL
    return HOLD

