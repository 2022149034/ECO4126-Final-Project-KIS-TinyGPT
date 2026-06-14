"""Generate text with a trained checkpoint or an untrained fallback model."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from data_loader import CharacterData, decode, encode, load_text
from model import GPTConfig, TinyGPTLanguageModel


DEFAULT_CHECKPOINT = Path(__file__).with_name("tinygpt_checkpoint.pt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--prompt", default="Economics ")
    parser.add_argument("--tokens", type=int, default=150)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_or_initialize(
    checkpoint_path: Path, device: torch.device
) -> tuple[TinyGPTLanguageModel, list[str]]:
    if checkpoint_path.is_file():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model = TinyGPTLanguageModel(GPTConfig(**checkpoint["config"])).to(device)
        model.load_state_dict(checkpoint["model_state"])
        print(f"loaded checkpoint: {checkpoint_path}")
        return model, checkpoint["characters"]

    data = CharacterData.from_text(load_text())
    config = GPTConfig(vocab_size=len(data.characters))
    print(f"checkpoint not found; using an untrained model: {checkpoint_path}")
    return TinyGPTLanguageModel(config).to(device), data.characters


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, characters = load_or_initialize(Path(args.checkpoint), device)
    stoi = {character: index for index, character in enumerate(characters)}
    itos = {index: character for character, index in stoi.items()}
    supported_prompt = "".join(character for character in args.prompt if character in stoi)
    if not supported_prompt:
        supported_prompt = characters[0]
        print("prompt had no known characters; using the first vocabulary token")

    context = torch.tensor(
        [encode(supported_prompt, stoi)], dtype=torch.long, device=device
    )
    model.eval()
    output = model.generate(context, args.tokens, args.temperature, args.top_k)
    print(decode(output[0].tolist(), itos))


if __name__ == "__main__":
    main()
