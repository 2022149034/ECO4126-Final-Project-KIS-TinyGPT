# Academic Explanation of the TinyGPT Implementation

## From the Notebooks to TinyGPT

The six notebooks form a deliberate progression. The bigram model learns only
the relationship between adjacent characters. The MLP models learn richer fixed
contexts. The sequence-model notebook introduces blocks of input and target
tokens. The attention notebook allows each position to select information from
earlier positions. Finally, notebook 06 combines multiple attention heads,
feedforward layers, residual connections, and layer normalization into a small
GPT-style Transformer. The Python implementation preserves this final design.

## Language Modeling and Next-Token Prediction

Language modeling means assigning probabilities to sequences of tokens. An
autoregressive language model factorizes a sequence probability as:

`P(x_1, ..., x_T) = product_t P(x_t | x_1, ..., x_(t-1))`

The training target is therefore the input sequence shifted one position to the
left. For example, input `"econ"` has target `"cono"`. The model predicts the
next character at every position simultaneously during training. During
generation, it samples one prediction, appends it to the context, and repeats.

## Token Embeddings

Characters first become integer token IDs. These IDs have no useful geometric
meaning by themselves, so a learned token-embedding table maps each ID to a
dense vector. Training adjusts these vectors so characters used in similar
contexts can develop useful representations.

## Positional Embeddings

Self-attention treats its inputs as a set unless order information is added.
Learned positional embeddings represent where each token occurs in the context.
The model adds token and positional embeddings before the Transformer blocks,
allowing it to distinguish sequences that contain the same characters in
different orders.

## Masked Self-Attention and Causal Masking

Each attention `Head` projects its input into query, key, and value vectors.
Scaled dot-product attention is:

`Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V`

The query-key scores determine how much information each position collects from
other positions. A lower-triangular causal mask sets scores for future positions
to negative infinity before softmax. Consequently, token position `t` can use
positions up to `t`, but cannot inspect the correct future answers. This masking
is essential because GPT is trained and used as an autoregressive model.

## Multi-Head Attention

One attention head learns one set of query, key, and value projections.
`MultiHeadAttention` runs several heads in parallel and concatenates their
outputs. Different heads may learn different relationships, such as nearby
character patterns or longer-range dependencies. A final projection mixes the
combined head outputs back into the embedding dimension.

## Feedforward Layers

Attention exchanges information among positions. The feedforward network then
applies the same nonlinear transformation independently to each position. It
expands the embedding dimension, applies GELU activation, and projects back to
the original size. This gives every Transformer block additional capacity to
transform the information selected by attention.

## Residual Connections and Layer Normalization

Each block adds the attention output to its input and later adds the feedforward
output to the resulting representation. These residual connections preserve a
direct path through the network and improve gradient flow. Layer normalization
stabilizes activation scales. This implementation uses the GPT-2-style
pre-normalization pattern, applying layer normalization before attention and
before the feedforward network.

## Cross-Entropy Loss

The language-model head produces one logit for each possible next character.
Cross-entropy compares those logits with the correct target token. Minimizing
cross-entropy is equivalent to increasing the probability assigned to the
observed next tokens. It is appropriate because next-token prediction is a
multi-class classification problem at every sequence position.

## Training and Evaluation

Training samples batches of fixed-length character sequences from the training
split. AdamW updates the model parameters using gradients from cross-entropy
loss. At regular intervals, the program disables gradient calculation and
estimates average loss on both the training and validation splits. A decreasing
training loss indicates that the model is learning the dataset, while validation
loss provides evidence about how well the learned patterns generalize to held-out
text.

## Relationship to GPT-2

This TinyGPT is a decoder-only Transformer with the central mechanisms used by
GPT-2: learned token and positional embeddings, causal multi-head
self-attention, feedforward networks, residual connections, layer
normalization, and autoregressive generation.

It differs substantially in scale. GPT-2 uses a subword vocabulary, much larger
embedding dimensions, more Transformer layers, longer training, and a very
large text corpus. TinyGPT uses characters, a small context window, two layers,
and a small dataset so students can inspect and run the complete implementation
on a normal laptop.
