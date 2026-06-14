# TinyGPT: GPT-2-Style Language Model

## Overview

This directory converts the six project notebooks into a clean Python
implementation. The notebooks progress from bigram and MLP character models to
sequence datasets, masked self-attention, and finally a small decoder-only
Transformer. The final implementation focuses on the architecture in
`notebook_06.ipynb`.

The model predicts text one character at a time. It uses token embeddings,
learned positional embeddings, masked multi-head self-attention, feedforward
layers, residual connections, layer normalization, and a language-model head.

## File Structure

- `model.py`: `Head`, `MultiHeadAttention`, `FeedForward`, `Block`, and
  `TinyGPTLanguageModel`.
- `data_loader.py`: fallback text, vocabulary creation, encoding, decoding,
  train/validation splitting, and random next-token batches.
- `train.py`: AdamW training loop, periodic evaluation, and checkpoint saving.
- `generate.py`: checkpoint loading and autoregressive text generation.
- `explanation.md`: academic explanation of the model.
- `demo_output.txt`: example terminal output from a short run.

The original notebooks remain in the repository as evidence of the learning
progression.

## Installation

From the repository root:

```bash
pip install -r requirements.txt
```

## Training

Train with the included fallback economics text:

```bash
python gpt2_implementation/train.py
```

Run a short demonstration:

```bash
python gpt2_implementation/train.py --max-iters 20 --eval-interval 10 --eval-iters 5
```

Train with a local text file:

```bash
python gpt2_implementation/train.py --data input.txt --max-iters 500
```

The default checkpoint is saved to
`gpt2_implementation/tinygpt_checkpoint.pt`. Checkpoints are ignored by Git
because they are generated binary files.

## Text Generation

Generate after training:

```bash
python gpt2_implementation/generate.py --prompt "Economics " --tokens 150
```

Generation also works without a checkpoint. In that case, the script initializes
an untrained model and prints random text to demonstrate the full code path:

```bash
python gpt2_implementation/generate.py --checkpoint missing.pt --tokens 50
```

## Expected Output

Training prints the selected device, model size, and estimated train and
validation cross-entropy losses:

```text
device=cpu vocabulary=... parameters=...
step=   0 train_loss=... validation_loss=...
step=  20 train_loss=... validation_loss=...
saved checkpoint: ...tinygpt_checkpoint.pt
```

After sufficient training, generated text should imitate character patterns,
words, and sentence structure from the training data.

## Limitations

- The character vocabulary is simple but less efficient than GPT-2's subword
  tokenizer.
- The fallback dataset and model are intentionally small.
- Short training runs demonstrate learning but do not produce fluent language.
- This is an academic implementation, not a replacement for a production GPT-2
  model.

