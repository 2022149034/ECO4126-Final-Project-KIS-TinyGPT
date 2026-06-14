"""Safe simulation-first client compatible with selected KIS Open API patterns."""

from __future__ import annotations

import random
from datetime import date, timedelta
from typing import Any

import requests

from kis_auth import get_access_token, missing_credentials


class KISClient:
    """Provide mock market data by default and optional guarded KIS requests."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.paper_trading = bool(config.get("paper_trading", True))
        self.base_url = str(config.get("base_url", "")).rstrip("/")
        self.timeout = 10.0
        self._token: str | None = None
        self._random = random.Random(int(config.get("simulation_seed", 42)))

    @property
    def mode(self) -> str:
        return "SIMULATION" if self.paper_trading else "KIS API"

    def _headers(self, transaction_id: str) -> dict[str, str]:
        if missing_credentials(self.config):
            raise RuntimeError(
                "Real KIS request blocked because credentials are missing. "
                "Set KIS_APP_KEY, KIS_APP_SECRET, and KIS_ACCOUNT_NO."
            )
        if not self._token:
            self._token = get_access_token(self.config)
        if not self._token:
            raise RuntimeError("Real KIS request blocked because no access token exists.")
        return {
            "authorization": f"Bearer {self._token}",
            "appkey": str(self.config["app_key"]),
            "appsecret": str(self.config["app_secret"]),
            "tr_id": transaction_id,
            "content-type": "application/json; charset=utf-8",
        }

    def get_current_price(self, symbol: str) -> int:
        """Return a realistic mock price or query the KIS domestic-price endpoint."""
        if self.paper_trading:
            base_price = int(self.config.get("mock_current_price", 73_500))
            return max(1, base_price + self._random.choice([-100, 0, 0, 0, 100]))

        response = requests.get(
            f"{self.base_url}/uapi/domestic-stock/v1/quotations/inquire-price",
            headers=self._headers("FHKST01010100"),
            params={"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": symbol},
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("rt_cd") != "0":
            raise RuntimeError(f"KIS price request failed: {payload.get('msg1', payload)}")
        return int(payload["output"]["stck_prpr"])

    def get_daily_prices(self, symbol: str, count: int = 30) -> list[int]:
        """Return oldest-to-newest closing prices for strategy calculation."""
        if count < 2:
            raise ValueError("count must be at least 2")
        if self.paper_trading:
            current = int(self.config.get("mock_current_price", 73_500))
            # A gentle upward trend makes the default demo's crossover easy to inspect.
            prices = [
                current - (count - index) * 110 + self._random.randint(-90, 90)
                for index in range(count)
            ]
            prices[-1] = current
            return prices

        end_date = date.today()
        start_date = end_date - timedelta(days=max(60, count * 3))
        response = requests.get(
            f"{self.base_url}/uapi/domestic-stock/v1/quotations/inquire-daily-itemchartprice",
            headers=self._headers("FHKST03010100"),
            params={
                "FID_COND_MRKT_DIV_CODE": "J",
                "FID_INPUT_ISCD": symbol,
                "FID_INPUT_DATE_1": start_date.strftime("%Y%m%d"),
                "FID_INPUT_DATE_2": end_date.strftime("%Y%m%d"),
                "FID_PERIOD_DIV_CODE": "D",
                "FID_ORG_ADJ_PRC": "0",
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("rt_cd") != "0":
            raise RuntimeError(f"KIS history request failed: {payload.get('msg1', payload)}")
        newest_first = [int(item["stck_clpr"]) for item in payload.get("output2", [])]
        return list(reversed(newest_first[:count]))

    def place_order(
        self, symbol: str, side: str, quantity: int, price: int | None = None
    ) -> dict[str, Any]:
        """Simulate an order or submit one only after explicit live-order opt-in."""
        side = side.upper()
        if side not in {"BUY", "SELL"}:
            raise ValueError("side must be BUY or SELL")
        if quantity <= 0:
            raise ValueError("quantity must be positive")
        order_price = int(price or self.get_current_price(symbol))

        if self.paper_trading:
            return {
                "status": "SIMULATED",
                "mode": self.mode,
                "symbol": symbol,
                "side": side,
                "quantity": quantity,
                "price": order_price,
                "message": f"Simulated order: {side} {quantity} share of {symbol}",
            }
        if not bool(self.config.get("enable_live_orders", False)):
            return {
                "status": "BLOCKED",
                "mode": self.mode,
                "message": "Live order blocked. Set enable_live_orders only after review.",
            }

        # KIS uses different transaction IDs for virtual and real environments.
        # This selection happens only after both live-mode safety gates pass.
        is_virtual = "openapivts" in self.base_url
        transaction_ids = {
            ("BUY", True): "VTTC0802U",
            ("SELL", True): "VTTC0801U",
            ("BUY", False): "TTTC0802U",
            ("SELL", False): "TTTC0801U",
        }
        body = {
            "CANO": str(self.config["account_no"]),
            "ACNT_PRDT_CD": str(self.config.get("account_product_code", "01")),
            "PDNO": symbol,
            "ORD_DVSN": "00",
            "ORD_QTY": str(quantity),
            "ORD_UNPR": str(order_price),
        }
        response = requests.post(
            f"{self.base_url}/uapi/domestic-stock/v1/trading/order-cash",
            headers=self._headers(transaction_ids[(side, is_virtual)]),
            json=body,
            timeout=self.timeout,
        )
        response.raise_for_status()
        return {"status": "SUBMITTED", "mode": self.mode, "response": response.json()}
