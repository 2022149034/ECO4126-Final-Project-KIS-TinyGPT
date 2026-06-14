# ECO4126 Final Project

## Project Overview

This repository contains two applied software projects developed for the
ECO4126 Final Project:

1. An automated trading system designed around the Korea Investment &
   Securities Open API (KIS) concept.
2. A small GPT-2-style decoder-only Transformer language model called TinyGPT.

Together, the projects demonstrate financial API automation, systematic
decision-making, risk controls, neural-network implementation, and
autoregressive language generation. Both parts run locally and are documented
for academic review.

## Part 1: KIS API Automated Trading System

### Objective

The trading system demonstrates how an automated investment workflow can
retrieve market data, generate a strategy signal, apply risk-management rules,
and execute an order. It runs in simulation mode by default, while providing
guarded structures that could be connected to the KIS Open API after careful
review and configuration.

### System Architecture

```text
Market Data -> Strategy -> Risk Manager -> Order Executor -> Trading Log
```

Market prices are passed to a moving-average strategy. The resulting signal is
validated by the risk manager before the order executor simulates or safely
blocks an order. Each trading cycle returns and prints a structured result.

### Main Features

- API authentication structure using environment variables.
- Current and historical market-data retrieval interfaces.
- Moving-average crossover strategy producing `BUY`, `SELL`, or `HOLD`.
- Position-size, daily-trade, stop-loss, and take-profit risk controls.
- Safe simulated order execution and in-memory portfolio updates.
- Optional real KIS API connection design with explicit safeguards.

### Why Simulation Mode

Simulation mode avoids the financial risk of unintended real orders and allows
the system to run without exposing brokerage credentials. It also provides a
reproducible demonstration that instructors can execute during grading without
requiring access to a KIS account.

### How to Run

```bash
cd kis_trading_system
python main.py
```

### Example Output

```text
Current symbol: 005930
Current price: 73,400 KRW
Strategy signal: BUY
Risk check: PASSED
Order mode: SIMULATION
Simulated order: BUY 1 share of 005930
Final position: 1 share(s)
Simulated cash: 926,600 KRW
```

## Part 2: GPT 2.0 / TinyGPT Implementation

### Objective

The TinyGPT project implements a small GPT-2-style language model in PyTorch.
It focuses on the central ideas of a decoder-only Transformer and trains on
character-level next-token prediction. The implementation converts the
repository's notebook progression into reusable Python modules.

### Model Architecture

```text
Token Embedding -> Position Embedding -> Masked Multi-Head Self-Attention
-> FeedForward -> Transformer Blocks -> Language Modeling Head
```

The model processes a sequence through repeated Transformer blocks and produces
a probability distribution over the next character at every position.

### Main Components

- **Token embedding:** maps character IDs to learned vector representations.
- **Positional embedding:** adds sequence-order information.
- **Masked self-attention:** lets each token use only current and earlier tokens.
- **Multi-head attention:** learns several attention relationships in parallel.
- **Feedforward network:** applies nonlinear transformations at each position.
- **Residual connections:** improve information and gradient flow.
- **Layer normalization:** stabilizes activations during training.
- **Cross-entropy loss:** measures next-token prediction error.
- **Autoregressive generation:** repeatedly samples and appends the next token.

### How to Train

```bash
cd gpt2_implementation
python train.py
```

The script uses a small fallback text dataset when no external dataset is
provided and saves `tinygpt_checkpoint.pt`.

### How to Generate

```bash
python generate.py
```

### Example Output

```text
loaded checkpoint: tinygpt_checkpoint.pt
Economics studies how people allocate resources and compare expected return...
```

Generated text varies according to the dataset, training duration, model
settings, and random sampling.

## Repository Structure

```text
ECO4126-Final-Project/
|-- README.md
|-- requirements.txt
|-- .gitignore
|-- notebook_01.ipynb
|-- notebook_02.ipynb
|-- notebook_03.ipynb
|-- notebook_04.ipynb
|-- notebook_05.ipynb
|-- notebook_06.ipynb
|-- kis_trading_system/
|   |-- README.md
|   |-- config.example.yaml
|   |-- kis_auth.py
|   |-- kis_client.py
|   |-- market_data.py
|   |-- strategy.py
|   |-- risk_manager.py
|   |-- trader.py
|   |-- main.py
|   `-- demo_output.txt
|-- gpt2_implementation/
|   |-- README.md
|   |-- model.py
|   |-- data_loader.py
|   |-- train.py
|   |-- generate.py
|   |-- explanation.md
|   `-- demo_output.txt
`-- screenshots/
    `-- .gitkeep
```

## Installation

Python 3.10 or later is recommended.

```bash
pip install -r requirements.txt
```

## Security Notes

- No real API keys, app secrets, account numbers, access tokens, or passwords
  are committed to the repository.
- A local `config.yaml` file is ignored by Git.
- Only the non-secret `config.example.yaml` template is provided.
- Real credentials must be supplied through environment variables.
- The trading system is an educational demonstration and is not production
  trading software or investment advice.

## Limitations

- KIS real trading is not enabled by default and requires independent API review.
- The moving-average crossover strategy is intentionally simple and does not
  guarantee profitable results.
- TinyGPT is substantially smaller than the real GPT-2 architecture.
- Generated-text quality depends on training data, training time, and available
  computing resources.

## Conclusion

This project demonstrates two important applications of modern computational
methods: financial API automation with explicit risk controls and the
implementation of a Transformer-based language model. The repository emphasizes
safe defaults, modular software design, reproducibility, and clear academic
explanation.
