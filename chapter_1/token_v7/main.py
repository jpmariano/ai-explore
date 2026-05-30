import torch
import tiktoken
from tokenizer import create_dataloader_v1

# Initialize tokenizer
tokenizer = tiktoken.get_encoding("gpt2")

print("PyTorch version:", torch.__version__)
with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()


print("----Sliding Window and Changing the Position by one ---------")
dataloader = create_dataloader_v1(
    raw_text,
    batch_size=1,
    max_length=4,
    stride=1,
    shuffle=False
)

data_iter = iter(dataloader)

# First batch
first_batch = next(data_iter)

input_ids, target_ids = first_batch

print("FIRST BATCH")
print("Input IDs:", input_ids)
print("Target IDs:", target_ids)

# Decode tokens back to text
input_text = tokenizer.decode(input_ids[0].tolist())
target_text = tokenizer.decode(target_ids[0].tolist())

print("Decoded Input:", repr(input_text))
print("Decoded Target:", repr(target_text))


# Second batch
second_batch = next(data_iter)

input_ids, target_ids = second_batch

print("\nSECOND BATCH")
print("Input IDs:", input_ids)
print("Target IDs:", target_ids)

input_text = tokenizer.decode(input_ids[0].tolist())
target_text = tokenizer.decode(target_ids[0].tolist())

print("Decoded Input:", repr(input_text))
print("Decoded Target:", repr(target_text))

# Third batch
third_batch = next(data_iter)

input_ids, target_ids = third_batch

print("\THIRD BATCH")
print("Input IDs:", input_ids)
print("Target IDs:", target_ids)

input_text = tokenizer.decode(input_ids[0].tolist())
target_text = tokenizer.decode(target_ids[0].tolist())

print("Decoded Input:", repr(input_text))
print("Decoded Target:", repr(target_text))
print("----End Sliding Window and Changing the Position by one ---------")
print("----Create Token Embdeddings ---------")

input_ids = torch.tensor([2, 3, 5, 1])

vocab_size = 6
output_dim = 3

torch.manual_seed(123)

embedding_layer = torch.nn.Embedding(vocab_size, output_dim)

print("Embedding Weight Matrix:")
print(embedding_layer.weight)

# Token ID 3
token_id = torch.tensor([3])

print("\nSingle Token Embedding")
print("Token ID:", token_id.item())

# Print the word/token
decoded_word = tokenizer.decode([token_id.item()])
print("Decoded Token:", repr(decoded_word))

# Print embedding vector
print("Embedding Vector:")
print(embedding_layer(token_id))


# Multiple token embeddings
print("\nMultiple Token Embeddings")

print("Input Token IDs:")
print(input_ids)

# Decode all token IDs into text
decoded_tokens = [tokenizer.decode([token.item()]) for token in input_ids]

print("Decoded Tokens:")
for token, word in zip(input_ids, decoded_tokens):
    print(f"Token ID {token.item()} -> {repr(word)}")

# Print embeddings
print("\nEmbedding Vectors:")
print(embedding_layer(input_ids))

print("----End Create Token Embdeddings ---------")