import torch
import torch.nn.functional as F

# -----------------------------------
# Tokens in our sentence
# -----------------------------------

tokens = ["The", "cat", "sat"]

# -----------------------------------
# Simple embeddings for each token
# (normally learned by the model)
# -----------------------------------

x = torch.tensor([
    [1.0, 0.0, 1.0, 0.0],  # "The"
    [0.0, 2.0, 0.0, 2.0],  # "cat"
    [1.0, 1.0, 1.0, 1.0],  # "sat"
])

print("Token embeddings:\n")

for token, embedding in zip(tokens, x):
    print(f"{token:>5} -> {embedding.tolist()}")

# -----------------------------------
# Use embeddings directly as Q, K, V
# (for learning purposes)
# -----------------------------------

Q = x
K = x
V = x

# -----------------------------------
# Compute attention scores
# -----------------------------------

scores = Q @ K.T

print("\nRaw Attention Scores:\n")
print(scores)

# -----------------------------------
# Scale scores
# -----------------------------------

d_k = K.shape[-1]

scaled_scores = scores / (d_k ** 0.5)

print("\nScaled Attention Scores:\n")
print(scaled_scores)

# -----------------------------------
# Convert to attention probabilities
# -----------------------------------
#This line is the heart of transformers:
attention_weights = F.softmax(scaled_scores, dim=-1)

print("\nAttention Weights:\n")

for i, token in enumerate(tokens):
    print(f"\nToken: {token}")

    for j, other_token in enumerate(tokens):
        weight = attention_weights[i][j].item()

        print(f"  attends to {other_token:>5}: {weight:.4f}")

# -----------------------------------
# Weighted sum of values
# -----------------------------------

output = attention_weights @ V

print("\nAttention Output:\n")

for token, out_vector in zip(tokens, output):
    print(f"{token:>5} -> {out_vector.tolist()}")