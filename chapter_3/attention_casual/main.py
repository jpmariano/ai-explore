import torch
import torch.nn.functional as F

scores = torch.tensor([
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0],
    [7.0, 8.0, 9.0]
])

print("Original scores:")
print(scores)

# Create causal mask
mask = torch.triu(
    torch.ones(3, 3),
    diagonal=1
).bool()

# Apply mask
scores = scores.masked_fill(mask, float('-inf'))

print("\nMasked scores:")
print(scores)

# Softmax
attention_weights = F.softmax(scores, dim=-1)

print("\nAttention weights:")
print(attention_weights)