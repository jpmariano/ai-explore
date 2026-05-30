import torch
import tiktoken

print("---- Token Embeddings + Positional Embeddings Demo ----")

# --------------------------------------------------
# Step 1: Text input
# --------------------------------------------------
text = "The quick brown fox jumps over the lazy dog."

print("\nStep 1: Original text")
print(repr(text))

# --------------------------------------------------
# Step 2: Tokenize text
# --------------------------------------------------
tokenizer = tiktoken.get_encoding("gpt2")

token_ids = tokenizer.encode(text)
tokens = [tokenizer.decode([token_id]) for token_id in token_ids]

print("\nStep 2: Tokens")
for i, token in enumerate(tokens):
    print(f"Position {i}: {repr(token)}")

print("\nStep 3: Token IDs")
for i, (token, token_id) in enumerate(zip(tokens, token_ids)):
    print(f"Position {i}: {repr(token)} -> {token_id}")

# --------------------------------------------------
# Step 4: Convert token IDs to tensor
# --------------------------------------------------
input_ids = torch.tensor(token_ids)

print("\nStep 4: Token IDs as tensor")
print(input_ids)
print("Shape:", input_ids.shape)

# --------------------------------------------------
# Step 5: Create token embedding layer
# --------------------------------------------------
vocab_size = tokenizer.n_vocab  # GPT-2 BPE vocabulary size: 50,257
output_dim = 256                # 256-dimensional embedding vectors

torch.manual_seed(123)

token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)

print("\nStep 5: Token embedding layer")
print("Vocabulary size:", vocab_size)
print("Embedding dimension:", output_dim)

# --------------------------------------------------
# Step 6: Convert token IDs into token embeddings
# --------------------------------------------------
token_embeddings = token_embedding_layer(input_ids)

print("\nStep 6: Token embeddings")
print("Token embeddings shape:", token_embeddings.shape)

for i, (token, token_id) in enumerate(zip(tokens, token_ids)):
    print(f"\nPosition {i}")
    print("Token:", repr(token))
    print("Token ID:", token_id)
    print("First 8 values of token embedding:")
    print(token_embeddings[i][:8].tolist())

# --------------------------------------------------
# Step 7: Same token ID gets same token embedding
# --------------------------------------------------
print("\nStep 7: Same token ID always gets same token embedding")

repeated_text = "hello hello"
repeated_token_ids = tokenizer.encode(repeated_text)
repeated_tokens = [tokenizer.decode([tid]) for tid in repeated_token_ids]

repeated_input_ids = torch.tensor(repeated_token_ids)
repeated_token_embeddings = token_embedding_layer(repeated_input_ids)

print("Repeated text:", repr(repeated_text))

for i, (token, token_id) in enumerate(zip(repeated_tokens, repeated_token_ids)):
    print(f"Position {i}: {repr(token)} -> ID {token_id}")
    print("First 8 embedding values:")
    print(repeated_token_embeddings[i][:8].tolist())

if repeated_token_ids[0] == repeated_token_ids[1]:
    same_embedding = torch.equal(
        repeated_token_embeddings[0],
        repeated_token_embeddings[1]
    )
    print("Are the two token embeddings identical?", same_embedding)
else:
    print("The tokenizer did not produce identical token IDs for both pieces.")

# --------------------------------------------------
# Step 8: Create positional embedding layer
# --------------------------------------------------
context_length = len(input_ids)

positional_embedding_layer = torch.nn.Embedding(context_length, output_dim)

position_ids = torch.arange(context_length)

print("\nStep 8: Positional embeddings")
print("Position IDs:")
print(position_ids)
print("Shape:", position_ids.shape)

positional_embeddings = positional_embedding_layer(position_ids)

print("Positional embeddings shape:", positional_embeddings.shape)

for i in range(context_length):
    print(f"\nPosition {i}")
    print("First 8 values of positional embedding:")
    print(positional_embeddings[i][:8].tolist())

# --------------------------------------------------
# Step 9: Add token embeddings + positional embeddings
# --------------------------------------------------
input_embeddings = token_embeddings + positional_embeddings

print("\nStep 9: Final input embeddings")
print("Formula:")
print("input embedding = token embedding + positional embedding")

print("\nInput embeddings shape:")
print(input_embeddings.shape)

for i, token in enumerate(tokens):
    print(f"\nPosition {i}")
    print("Token:", repr(token))
    print("First 8 values of token embedding:")
    print(token_embeddings[i][:8].tolist())
    print("First 8 values of positional embedding:")
    print(positional_embeddings[i][:8].tolist())
    print("First 8 values of final input embedding:")
    print(input_embeddings[i][:8].tolist())

print("\n---- End Demo ----")