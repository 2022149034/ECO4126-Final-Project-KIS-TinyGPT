"""One-cycle automated trader coordinating data, strategy, risk, and execution."""

from __future__ import annotations

from typing import Any

from kis_client import KISClient
from market_data import fetch_current_price, fetch_historical_prices
from risk_manager import RiskManager
from strategy import BUY, HOLD, SELL, generate_signal


class AutoTrader:
    """Run a safe trading cycle and maintain a small simulated portfolio."""

    def __init__(
        self, client: KISClient, risk_manager: RiskManager, config: dict[str, Any]
    ) -> None:
        self.client = client
        self.risk_manager = risk_manager
        self.config = config
        self.cash = float(config.get("initial_cash", 1_000_000))
        self.position_quantity = int(config.get("initial_position", 0))
        self.average_price = float(config.get("initial_average_price", 0))

    def run_trading_cycle(self) -> dict[str, Any]:
        symbol = str(self.config["symbol"])
        current_price = fetch_current_price(self.client, symbol)
        prices = fetch_historical_prices(
            self.client, symbol, int(self.config.get("long_window", 20)) + 10
        )
        signal = generate_signal(
            prices,
            int(self.config.get("short_window", 5)),
            int(self.config.get("long_window", 20)),
        )

        exit_rule = self.risk_manager.exit_rule(
            current_price, self.average_price, self.position_quantity
        )
        if exit_rule:
            signal = SELL

        quantity = self._proposed_quantity(signal, current_price)
        if signal == HOLD or quantity == 0:
            risk_result = {"passed": True, "reasons": ["no order required"]}
            order_result = {
                "status": "NO_ORDER",
                "mode": self.client.mode,
                "message": "No order placed because the strategy signal is HOLD.",
            }
        else:
            risk_result = self.risk_manager.validate_order(
                signal, quantity, current_price, self.cash, self.position_quantity
            )
            order_result = (
                self.client.place_order(symbol, signal, quantity, current_price)
                if risk_result["passed"]
                else {
                    "status": "REJECTED",
                    "mode": self.client.mode,
                    "message": "; ".join(risk_result["reasons"]),
                }
            )
            if order_result["status"] in {"SIMULATED", "SUBMITTED"}:
                self.risk_manager.record_trade()
                if self.client.paper_trading:
                    self._update_simulated_portfolio(signal, quantity, current_price)

        result = {
            "symbol": symbol,
            "current_price": current_price,
            "signal": signal,
            "exit_rule": exit_rule,
            "risk": risk_result,
            "order": order_result,
            "position_quantity": self.position_quantity,
            "cash": self.cash,
        }
        self._log_result(result)
        return result

    def _proposed_quantity(self, signal: str, price: int) -> int:
        if signal == BUY:
            portfolio_value = self.cash + self.position_quantity * price
            position_limit = portfolio_value * self.risk_manager.max_position_ratio
            available_limit = max(0.0, position_limit - self.position_quantity * price)
            # The educational demo intentionally proposes at most one share,
            # while still respecting both the exposure limit and available cash.
            return max(0, min(1, int(available_limit // price), int(self.cash // price)))
        if signal == SELL:
            return self.position_quantity
        return 0

    def _update_simulated_portfolio(self, side: str, quantity: int, price: int) -> None:
        if side == BUY:
            old_value = self.position_quantity * self.average_price
            self.cash -= quantity * price
            self.position_quantity += quantity
            self.average_price = (old_value + quantity * price) / self.position_quantity
        elif side == SELL:
            self.cash += quantity * price
            self.position_quantity -= quantity
            if self.position_quantity == 0:
                self.average_price = 0.0

    @staticmethod
    def _log_result(result: dict[str, Any]) -> None:
        print(f"Current symbol: {result['symbol']}")
        print(f"Current price: {result['current_price']:,} KRW")
        print(f"Strategy signal: {result['signal']}")
        print(f"Risk check: {'PASSED' if result['risk']['passed'] else 'REJECTED'}")
        print(f"Order mode: {result['order']['mode']}")
        print(result["order"]["message"])
