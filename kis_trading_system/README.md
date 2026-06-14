# KIS Open API Automated Trading System

## Project Objective

This project demonstrates the architecture of an automated trading system that
is designed to be compatible with the Korea Investment & Securities Open API
(KIS). It combines market-data retrieval, a moving-average strategy,
risk management, and order execution in one clear educational example.

The default is simulation mode. No KIS account or credentials are needed to run
the demonstration.

## System Architecture

- `config.example.yaml`: non-secret example configuration and safe defaults.
- `kis_auth.py`: configuration loading and optional OAuth token retrieval.
- `kis_client.py`: simulation-first market data and guarded KIS request wrappers.
- `market_data.py`: market-data convenience and summary functions.
- `strategy.py`: moving-average crossover signal generation.
- `risk_manager.py`: position, trade-count, stop-loss, and take-profit controls.
- `trader.py`: coordinates one complete automated trading cycle.
- `main.py`: runnable demonstration entry point.

## Why Simulation Is the Default

Automated orders can create real financial losses. Simulation mode allows the
strategy and software structure to be studied without sending requests to a
brokerage account. The default configuration sets:

```yaml
paper_trading: true
enable_live_orders: false
```

Mock prices are deterministic for a fixed simulation seed. Simulated portfolio
cash and positions exist only in memory and reset each time the program starts.

## Connecting the KIS API

Copy `config.example.yaml` to an ignored local file named `config.yaml`, and
change `paper_trading` only after reviewing the current official KIS Open API
documentation. Never write credentials in the YAML file. Supply them with
environment variables:

```text
KIS_APP_KEY
KIS_APP_SECRET
KIS_ACCOUNT_NO
KIS_ACCOUNT_PRODUCT_CODE
```

Example PowerShell session:

```powershell
$env:KIS_APP_KEY="your-local-value"
$env:KIS_APP_SECRET="your-local-value"
$env:KIS_ACCOUNT_NO="your-local-value"
python kis_trading_system/main.py --config kis_trading_system/config.yaml
```

Real market-data requests are blocked safely when credentials are missing. Real
orders are additionally blocked unless `enable_live_orders: true`. Endpoint
transaction IDs and request fields must be checked against current KIS
documentation before any non-simulated use.

## Strategy

The moving-average crossover strategy compares:

- A short moving average representing recent momentum.
- A long moving average representing the broader trend.

It returns `BUY` when the short average is above the long average, `SELL` when
it is below, and `HOLD` when there is insufficient data or the averages are
equal.

## Risk Management

Before an order, `RiskManager` checks:

- Maximum position value as a ratio of portfolio value.
- Maximum number of trades allowed per day.
- Available simulated cash and current position quantity.
- Stop-loss and take-profit thresholds for an existing position.

An order is rejected when any applicable check fails.

## How to Run

From the repository root:

```bash
pip install -r requirements.txt
python kis_trading_system/main.py
```

Use a local configuration:

```bash
python kis_trading_system/main.py --config kis_trading_system/config.yaml
```

## Limitations

- Mock prices are educational and do not model full market behavior.
- The example maintains portfolio state only during one program execution.
- It does not include fees, taxes, slippage, partial fills, exchange schedules,
  or persistent databases.
- KIS endpoints and transaction identifiers may change.
- A crossover strategy does not guarantee profit.

## Educational Disclaimer

This software is for academic demonstration only. It is not investment advice
and is not production trading software. Users are responsible for independently
verifying all API behavior, market rules, and financial risks.
