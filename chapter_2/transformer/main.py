import torch
import tiktoken

torch.manual_seed(123)

print("---- Transformer Neural Network Demo ----")

# --------------------------------------------------
# Step 1: Input text
# --------------------------------------------------

text = "The cat sat on the mat"

print("\nStep 1: Original text")
print(repr(text))

# --------------------------------------------------
# Step 2: Tokenize
# --------------------------------------------------

tokenizer = tiktoken.get_encoding("gpt2")

token_ids = tokenizer.encode(text)

tokens = [tokenizer.decode([tid]) for tid in token_ids]

print("\nStep 2: Tokens and token IDs")

for token, token_id in zip(tokens, token_ids):
    print(f"{repr(token):>10} -> {token_id}")

# --------------------------------------------------
# Step 3: Convert to tensor
# --------------------------------------------------

input_ids = torch.tensor(token_ids)

print("\nStep 3: Input tensor")
print(input_ids)
print("Shape:", input_ids.shape)

# --------------------------------------------------
# Step 4: Token embeddings
# --------------------------------------------------

vocab_size = tokenizer.n_vocab
embedding_dim = 8

embedding_layer = torch.nn.Embedding(vocab_size, embedding_dim)

token_embeddings = embedding_layer(input_ids)

print("\nStep 4: Token embeddings")
print("Shape:", token_embeddings.shape)

# --------------------------------------------------
# Step 5: Positional embeddings
# --------------------------------------------------

context_length = len(input_ids)

position_embedding_layer = torch.nn.Embedding(
    context_length,
    embedding_dim
)

position_ids = torch.arange(context_length)

position_embeddings = position_embedding_layer(position_ids)

print("\nStep 5: Positional embeddings")
print("Shape:", position_embeddings.shape)

# --------------------------------------------------
# Step 6: Final input embeddings
# --------------------------------------------------

input_embeddings = token_embeddings + position_embeddings

print("\nStep 6: Final input embeddings")
print("Shape:", input_embeddings.shape)

# --------------------------------------------------
# Step 7: Self-attention mechanism
# --------------------------------------------------

print("\nStep 7: Self-attention")

# Create query, key, value matrices
W_query = torch.nn.Linear(embedding_dim, embedding_dim, bias=False)
W_key = torch.nn.Linear(embedding_dim, embedding_dim, bias=False)
W_value = torch.nn.Linear(embedding_dim, embedding_dim, bias=False)

queries = W_query(input_embeddings)
keys = W_key(input_embeddings)
values = W_value(input_embeddings)

print("\nQueries shape:", queries.shape)
print("Keys shape:", keys.shape)
print("Values shape:", values.shape)

# --------------------------------------------------
# Step 8: Attention scores
# --------------------------------------------------

print("\nStep 8: Attention scores")

attention_scores = queries @ keys.T

print("Attention scores shape:")
print(attention_scores.shape)

print("\nAttention scores matrix:")
print(attention_scores)

# --------------------------------------------------
# Step 9: Attention weights
# --------------------------------------------------

print("\nStep 9: Attention weights")

d_k = keys.shape[-1]

scaled_attention_scores = attention_scores / (d_k ** 0.5)

attention_weights = torch.softmax(
    scaled_attention_scores,
    dim=-1
)

print("Attention weights shape:")
print(attention_weights.shape)

print("\nAttention weights:")
print(attention_weights)

# --------------------------------------------------
# Step 10: Context vectors
# --------------------------------------------------

print("\nStep 10: Context vectors")

context_vectors = attention_weights @ values

print("Context vectors shape:")
print(context_vectors.shape)

print("\nContext vectors:")
print(context_vectors)

# --------------------------------------------------
# Step 11: Feed-forward neural network
# --------------------------------------------------

print("\nStep 11: Feed-forward neural network")

ffn = torch.nn.Sequential(
    torch.nn.Linear(embedding_dim, embedding_dim * 4),
    torch.nn.ReLU(),
    torch.nn.Linear(embedding_dim * 4, embedding_dim)
)

transformer_output = ffn(context_vectors)

print("Transformer output shape:")
print(transformer_output.shape)

print("\nTransformer output:")
print(transformer_output)

print("\n---- End Transformer Demo ----")