inputs.shape              -> torch.Size([8, 4])
token_embeddings.shape    -> torch.Size([8, 4, 256])
pos_embeddings.shape      -> torch.Size([4, 256])
input_embeddings.shape    -> torch.Size([8, 4, 256])

1. inputs.shape -> torch.Size([8, 4])

This is your raw token IDs batch.

inputs.shape

Output:

torch.Size([8, 4])

Meaning:

Dimension	Meaning	Value
8	batch size	8 sequences
4	context length	4 tokens per sequence

So your tensor Token IDs looks conceptually like this:

[
  [464, 2068, 7586, 21831],
  [257, 1332,  286,   262],
  [1110, 257, 8379,   290],
  ...
]

You have:

8 rows
each row contains 4 token IDs

Think of it as:

8 training examples
each containing 4 tokens


2. Token Embeddings: token_embeddings.shape -> torch.Size([8, 4, 256])

This is after:

token_embeddings = token_embedding_layer(inputs)

Now each token ID becomes a 256-dimensional vector.

Before:

464

After:

[0.12, -0.44, 0.91, ..., 0.33]

(256 numbers)

So:
| Dimension | Meaning              |
| --------- | -------------------- |
| 8         | batch size           |
| 4         | tokens per sequence  |
| 256       | embedding dimensions |
Conceptually:
[
  [
    [256 numbers],   <- token 1 embedding
    [256 numbers],   <- token 2 embedding
    [256 numbers],   <- token 3 embedding
    [256 numbers]    <- token 4 embedding
  ],

  [
    [256 numbers],
    [256 numbers],
    [256 numbers],
    [256 numbers]
  ]
]

The LLM no longer sees integers.

It now sees dense mathematical vectors.

3. Positional Embeddings: pos_embeddings.shape -> torch.Size([4, 256])

This is:

pos_embeddings = pos_embedding_layer(pos_ids)

where:

pos_ids = torch.arange(context_length)

which becomes:

tensor([0, 1, 2, 3])

Meaning:

position 0
position 1
position 2
position 3

Each position gets its own learned 256-dimensional vector.

So:
| Dimension | Meaning              |
| --------- | -------------------- |
| 4         | positions            |
| 256       | embedding dimensions |
Conceptually:
[
  [256 numbers], <- position 0 embedding
  [256 numbers], <- position 1 embedding
  [256 numbers], <- position 2 embedding
  [256 numbers]  <- position 3 embedding
]

This gives the model positional awareness.

Without positional embeddings:

"The cat sat"

and

"Sat cat the"

would look nearly identical to the model.

4. Final Input Embeddings: input_embeddings.shape -> torch.Size([8, 4, 256])
This is the final input to the transformer.

Created by:

input_embeddings = token_embeddings + pos_embeddings

PyTorch automatically broadcasts:

[4,256]

across all 8 batches.

So every token embedding gets:

semantic meaning (token embedding)
PLUS
positional meaning (position embedding)

Final structure:
| Dimension | Meaning                |
| --------- | ---------------------- |
| 8         | batch size             |
| 4         | sequence length        |
| 256       | final embedding vector |


Sidenote:
The most important idea
LLMs never process words directly.
They process:
high-dimensional vectors
The embeddings convert language into geometry/math