"""Train the notebook-06-style TinyGPT language model."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from data_loader import CharacterData, load_text
from model import GPTConfig, TinyGPTLanguageModel


DEFAULT_CHECKPOINT = Path(__file__).with_name("tinygpt_checkpoint.pt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="optional UTF-8 text dataset")
    parser.add_argument("--max-iters", "--steps", dest="max_iters", type=int, default=500)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--n-embd", type=int, default=64)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-layer", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--output", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


@torch.no_grad()
def estimate_loss(
    model: TinyGPTLanguageModel,
    data: CharacterData,
    config: GPTConfig,
    batch_size: int,
    eval_iters: int,
    device: torch.device,
) -> dict[str, float]:
    """Estimate average train and validation cross-entropy loss."""
    model.eval()
    losses: dict[str, float] = {}
    for split in ("train", "validation"):
        split_losses = torch.zeros(eval_iters)
        for index in range(eval_iters):
            x, y = data.get_batch(split, config.block_size, batch_size, device)
            _, loss = model(x, y)
            assert loss is not None
            split_losses[index] = loss.item()
        losses[split] = split_losses.mean().item()
    model.train()
    return losses


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = CharacterData.from_text(load_text(args.data))
    config = GPTConfig(
        vocab_size=len(data.characters),
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
        dropout=args.dropout,
    )
    model = TinyGPTLanguageModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"device={device} vocabulary={config.vocab_size} parameters={parameter_count:,}")
    model.train()
    for iteration in range(args.max_iters + 1):
        if iteration % args.eval_interval == 0 or iteration == args.max_iters:
            losses = estimate_loss(
                model, data, config, args.batch_size, args.eval_iters, device
            )
            print(
                f"step={iteration:>4} "
                f"train_loss={losses['train']:.4f} "
                f"validation_loss={losses['validation']:.4f}"
            )
        if iteration == args.max_iters:
            break

        x, y = data.get_batch("train", config.block_size, args.batch_size, device)
        _, loss = model(x, y)
        assert loss is not None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    checkpoint = {
        "model_state": model.state_dict(),
        "config": model.config_dict(),
        "characters": data.characters,
    }
    torch.save(checkpoint, args.output)
    print(f"saved checkpoint: {args.output}")


if __name__ == "__main__":
    main()
