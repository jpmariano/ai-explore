import torch
import tiktoken
from tokenizer import create_dataloader_v1
print("---- How an LLM processes text: text -> tokens -> token IDs -> embeddings ----")
# Initialize tokenizer
tokenizer = tiktoken.get_encoding("gpt2")

print("PyTorch version:", torch.__version__)

print("---- Step 1: Read the Text ----")
with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()
print(repr(raw_text))
print("---- End Step 1: Read the Text ----")

print("---- Step 2: Convert Text to Tokens ----")
token_ids = tokenizer.encode(raw_text)
tokens = [tokenizer.decode([token_id]) for token_id in token_ids]

for i, token in enumerate(tokens):
    print(f"Token {i}: {repr(token)}")
print("---- End Step 2: Convert Text to Tokens ----")

print("---- Step 3: Convert Tokens to Token IDs ----")
print("\n3. Token IDs:")
print(token_ids)
print("\nToken to ID mapping:")
for token, token_id in zip(tokens, token_ids):
    print(f"{repr(token):>12} -> {token_id}")
print("---- End Step 3: Convert Tokens to Token IDs ----")

print("---- Step 4: Convert token IDs to a tensor ----")
input_ids = torch.tensor(token_ids)
print(input_ids)
print("---- End Step 4: Convert token IDs to a tensor ----")

print("---- Step 5: Create token embedding layer ----")
vocab_size = tokenizer.n_vocab
output_dim = 3
torch.manual_seed(123)
embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
print("Vocabulary size:", vocab_size)
print("Embedding dimension:", output_dim)
print("---- End Step 5: Create token embedding layer ----")

print("---- Step 6: Convert token IDs into embeddings ----")
token_embeddings = embedding_layer(input_ids)
print(token_embeddings)
print("---- End Step 6: Convert token IDs into embeddings ----")

print("---- Step 7: Token, ID, and embedding togethers ----")
for token, token_id, embedding in zip(tokens, token_ids, token_embeddings):
    print(f"\nToken: {repr(token)}")
    print(f"Token ID: {token_id}")
    print(f"Embedding: {embedding.tolist()}")

print("\nFinal embedding tensor shape:")
print(token_embeddings.shape)
print("---- End Step 7: Token, ID, and embedding together ----")
print("---- End LLM processing demo ----")
