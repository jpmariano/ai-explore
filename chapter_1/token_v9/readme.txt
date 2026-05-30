Tokens are the raw, broken-down pieces of text (words, characters, or subwords) processed by a language model, 
while Token IDs are the unique numerical representations of those tokens mapped in a vocabulary. 
Tokens are meant for human understanding (e.g., "apple"), while Token IDs are meant for machine processing.
---------------------------------------------

A tensor is the main data structure used by deep learning frameworks like PyTorch.

You can think of a tensor as a generalized version of:

a single number
a list
a table
or even higher-dimensional data

Here’s the progression:
| Data Type | Example                   | Dimensions |
| --------- | ------------------------- | ---------- |
| Scalar    | `5`                       | 0D         |
| Vector    | `[1, 2, 3]`               | 1D         |
| Matrix    | `[[1,2],[3,4]]`           | 2D         |
| Tensor    | Higher-dimensional arrays | 3D+        |

In your code:

input_ids = torch.tensor(token_ids)

you convert Python data:

[464, 2068, 7586, 21831]

into a PyTorch tensor:

tensor([  464,  2068,  7586, 21831])

Why?

Because neural networks operate on tensors, not normal Python lists.

LLMs need tensors because:

tensors are fast
tensors can run on GPUs
tensors support mathematical operations
tensors support automatic differentiation (backpropagation)

---------------------------------------------

on Step 5: Create token embedding layer 
This is the layer that defines the tensor size (how many dimensions)

tensor([ 464, 2068, 7586 ])
torch.Size([3])

Meaning:

1 dimension
containing 3 values

After embeddings:

token_embeddings = embedding_layer(input_ids)

You might get:

tensor([
  [0.12, -0.44, 0.91],
  [0.33,  0.82, 0.11],
  [-0.55, 0.19, 0.77]
])

torch.Size([3, 3])
Meaning:

3 tokens
each token represented by a 3-dimensional vector

This is the mathematical representation the LLM actually “understands.”