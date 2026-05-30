import torch
import tiktoken
from tokenizer import create_dataloader_v1

print("---- Token + Positional Embeddings Demo ----")

# Step 1: Read text
print("\nStep 1: Read the text file")

with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

print("Text length:", len(raw_text))


# Step 2: Create dataloader
print("\nStep 2: Create dataloader")

max_length = 4

dataloader = create_dataloader_v1(
    raw_text,
    batch_size=8,
    max_length=max_length,
    stride=max_length,
    shuffle=False
)

data_iter = iter(dataloader)
inputs, targets = next(data_iter)

print("Token IDs:\n", inputs)
print("\nInputs shape:\n", inputs.shape)


# Step 3: Create token embeddings
print("\nStep 3: Create token embedding layer")

tokenizer = tiktoken.get_encoding("gpt2")

vocab_size = tokenizer.n_vocab
output_dim = 256

torch.manual_seed(123)

token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)

print("Vocabulary size:", vocab_size)
print("Embedding dimension:", output_dim)


# Step 4: Convert token IDs into token embeddings
print("\nStep 4: Convert token IDs into token embeddings")

token_embeddings = token_embedding_layer(inputs)

print("Token embeddings shape:")
print(token_embeddings.shape)


# Step 5: Create positional embeddings
print("\nStep 5: Create positional embedding layer")

context_length = max_length

pos_embedding_layer = torch.nn.Embedding(context_length, output_dim)

pos_ids = torch.arange(context_length)

print("Position IDs:")
print(pos_ids)


# Step 6: Convert position IDs into positional embeddings
print("\nStep 6: Convert position IDs into positional embeddings")

pos_embeddings = pos_embedding_layer(pos_ids)

print("Positional embeddings shape:")
print(pos_embeddings.shape)


# Step 7: Add token embeddings and positional embeddings
print("\nStep 7: Add token embeddings + positional embeddings")

input_embeddings = token_embeddings + pos_embeddings

print("Input embeddings shape:")
print(input_embeddings.shape)


print("\n---- Summary ----")
print("Token IDs:\n", inputs)
print("\nInputs shape:\n", inputs.shape)
print("Token embeddings shape:", token_embeddings.shape)
print("Positional embeddings shape:", pos_embeddings.shape)
print("Input embeddings shape:", input_embeddings.shape)

print("\n---- End Demo ----")