import torch
import torch.nn.functional as F

# 3 tokens, each represented by 4 numbers
x = torch.tensor([
    [1.0, 0.0, 1.0, 0.0],  # token 1: "The"
    [0.0, 2.0, 0.0, 2.0],  # token 2: "cat"
    [1.0, 1.0, 1.0, 1.0],  # token 3: "sat"
])

print("Input token embeddings:")
print(x)

# For learning, use x directly as Q, K, V
Q = x
K = x
V = x

# Step 1: compute attention scores
scores = Q @ K.T

print("\nRaw attention scores:")
print(scores)

# Step 2: scale scores
d_k = K.shape[-1]
scaled_scores = scores / (d_k ** 0.5)

print("\nScaled attention scores:")
print(scaled_scores)

# Step 3: softmax -> attention weights
attention_weights = F.softmax(scaled_scores, dim=-1)

print("\nAttention weights:")
print(attention_weights)

# Step 4: weighted sum of values
output = attention_weights @ V

print("\nAttention output:")
print(output)