"""Run one safe KIS-compatible automated trading demonstration cycle."""

from __future__ import annotations

import argparse

from kis_auth import load_config
from kis_client import KISClient
from risk_manager import RiskManager
from trader import AutoTrader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="optional local YAML configuration file")
    return parser.parse_args()


def main() -> None:
    config = load_config(parse_args().config)
    client = KISClient(config)
    risk_manager = RiskManager(config)
    trader = AutoTrader(client, risk_manager, config)

    # Execute one complete market-data, strategy, risk, and order cycle.
    result = trader.run_trading_cycle()
    print(f"Final position: {result['position_quantity']} share(s)")
    print(f"Simulated cash: {result['cash']:,.0f} KRW")


if __name__ == "__main__":
    main()
