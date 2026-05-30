from bpe_openai_gpt2 import get_encoder, download_vocab
import tiktoken
import torch
import torch.nn as nn

# -----------------------------------
# Load tokenizers
# -----------------------------------
#my_enc = get_encoder(model_name="gpt2_model", models_dir=".")
my_enc = get_encoder("gpt2_model", ".")

tik_enc = tiktoken.get_encoding("gpt2")

text = "Hello world!"

download_vocab()
''' download_vocab Outputs:
Fetching encoder.json: 1.04Mit [00:00, 2.66Mit/s]                                                   
Fetching vocab.bpe: 457kit [00:00, 2.08Mit/s] 
'''

print("Outputs Token IDs")

# Manual encoding
tokens = my_enc.encode(text)
print(my_enc.encode(text))

# Encoding using tiktoken
print(tik_enc.encode(text))
#token_IDs = tik_enc.encode(text, allowed_special={"<|endoftext|>"})

#re_strings = my_enc.decode(my_enc.encode(text))
#print(re_strings)
# -----------------------------------
# Convert token IDs -> tensor
# -----------------------------------

print("\nOutputs tensor")

tensor = torch.tensor(tokens)

print(tensor)

# -----------------------------------
# Embedding Layer
# -----------------------------------

# GPT-2 vocabulary size
vocab_size = 50257

# Size of each embedding vector
embedding_dim = 768

# Create embedding layer
embedding = nn.Embedding(vocab_size, embedding_dim)

# Convert token IDs -> dense vectors
embedded_vectors = embedding(tensor)

print("\nEmbedding shape:")
print(embedded_vectors.shape)

print("\nDense vectors:")
print(embedded_vectors)