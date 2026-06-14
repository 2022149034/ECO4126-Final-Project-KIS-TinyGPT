"""Risk controls applied before every proposed order."""

from __future__ import annotations

from typing import Any


class RiskManager:
    """Check position exposure, trade frequency, stop loss, and take profit."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.max_position_ratio = float(config["max_position_ratio"])
        self.stop_loss_pct = float(config["stop_loss_pct"])
        self.take_profit_pct = float(config["take_profit_pct"])
        self.max_daily_trades = int(config["max_daily_trades"])
        self.daily_trades = 0

    def exit_rule(
        self, current_price: float, average_price: float, position_quantity: int
    ) -> str | None:
        """Return STOP_LOSS or TAKE_PROFIT when an existing position must exit."""
        if position_quantity <= 0 or average_price <= 0:
            return None
        return_pct = (current_price - average_price) / average_price
        if return_pct <= -self.stop_loss_pct:
            return "STOP_LOSS"
        if return_pct >= self.take_profit_pct:
            return "TAKE_PROFIT"
        return None

    def validate_order(
        self,
        side: str,
        quantity: int,
        price: float,
        cash: float,
        position_quantity: int,
    ) -> dict[str, Any]:
        """Validate a proposed order and return a structured risk decision."""
        side = side.upper()
        reasons: list[str] = []
        portfolio_value = cash + position_quantity * price

        if self.daily_trades >= self.max_daily_trades:
            reasons.append("maximum daily trades reached")
        if quantity <= 0 or price <= 0:
            reasons.append("quantity and price must be positive")
        if side == "BUY":
            order_value = quantity * price
            resulting_position_value = (position_quantity + quantity) * price
            if order_value > cash:
                reasons.append("insufficient simulated cash")
            if resulting_position_value > portfolio_value * self.max_position_ratio:
                reasons.append("maximum position ratio exceeded")
        elif side == "SELL":
            if quantity > position_quantity:
                reasons.append("sell quantity exceeds current position")
        else:
            reasons.append("side must be BUY or SELL")

        return {"passed": not reasons, "reasons": reasons or ["all checks passed"]}

    def record_trade(self) -> None:
        self.daily_trades += 1

