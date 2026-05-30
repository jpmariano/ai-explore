Casual Masking
Prevent attention to future tokens
mask = torch.triu(
    torch.ones(3, 3),
    diagonal=1
).bool()

This creates:

[[False,  True,  True],
 [False, False,  True],
 [False, False, False]]

Meaning:

block future positions

The Most Important Insight

Self-attention itself:
allows ALL tokens to see ALL tokens

Causal masking modifies self-attention so that:
tokens can only see previous tokens
That is what transforms:
Bidirectional attention
into:
Autoregressive GPT-style attention