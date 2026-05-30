from transformers import GPT2TokenizerFast
import torch
import torch.nn as nn
#pip install transformers torch
# Hugging Face GPT-2 BPE tokenizer
tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")

text = "Hello world!"

print("Outputs Token IDs")

encoded = tokenizer(text)
tokens = encoded["input_ids"]

print(tokens)

print("\nOutputs tensor")

tensor = torch.tensor(tokens)
print(tensor)

print("\nOutputs embedding vectors")

vocab_size = tokenizer.vocab_size      # 50257 for GPT-2
embedding_dim = 768                    # GPT-2 small embedding size

embedding = nn.Embedding(vocab_size, embedding_dim)

embedded_vectors = embedding(tensor)

print(embedded_vectors)
print(embedded_vectors.shape)