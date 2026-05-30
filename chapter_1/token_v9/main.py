import torch
import tiktoken

# Open output file
output_file = open("llm_demo_output.txt", "w", encoding="utf-8")

# Helper function
def log(*args):
    text = " ".join(str(arg) for arg in args)
    print(text)                  # print to terminal
    output_file.write(text + "\n")  # write to txt file


log("---- How an LLM processes text: text -> tokens -> token IDs -> embeddings ----")

# Initialize tokenizer
tokenizer = tiktoken.get_encoding("gpt2")

log("PyTorch version:", torch.__version__)

log("---- Step 1: Read the Text ----")

with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

log(repr(raw_text))

log("---- End Step 1: Read the Text ----")


log("---- Step 2: Convert Text to Tokens ----")

token_ids = tokenizer.encode(raw_text)
tokens = [tokenizer.decode([token_id]) for token_id in token_ids]

for i, token in enumerate(tokens):
    log(f"Token {i}: {repr(token)}")

log("---- End Step 2: Convert Text to Tokens ----")


log("---- Step 3: Convert Tokens to Token IDs ----")

log("Token IDs:")
log(token_ids)

log("\nToken to ID mapping:")

for token, token_id in zip(tokens, token_ids):
    log(f"{repr(token):>12} -> {token_id}")

log("---- End Step 3: Convert Tokens to Token IDs ----")


log("---- Step 4: Convert token IDs to a tensor ----")
#Because neural networks operate on tensors, not normal Python lists.
input_ids = torch.tensor(token_ids)

log(input_ids)

log("---- End Step 4: Convert token IDs to a tensor ----")


log("---- Step 5: Create token embedding layer ----")

vocab_size = tokenizer.n_vocab
output_dim = 3

torch.manual_seed(123)

embedding_layer = torch.nn.Embedding(vocab_size, output_dim)

log("Vocabulary size:", vocab_size)
log("Embedding dimension:", output_dim)

log("---- End Step 5: Create token embedding layer ----")


log("---- Step 6: Convert token IDs into embeddings ----")

token_embeddings = embedding_layer(input_ids)

log(token_embeddings)
log("---- Step 6a To convert a token with id 3 into a 3-dimensional vector, we do the following: ----")
log(embedding_layer(torch.tensor([3])))

log("---- End Step 6: Convert token IDs into embeddings ----")


log("---- Step 7: Token, ID, and embedding together ----")

for token, token_id, embedding in zip(tokens, token_ids, token_embeddings):
    log(f"\nToken: {repr(token)}")
    log(f"Token ID: {token_id}")
    log(f"Embedding: {embedding.tolist()}")

log("\nFinal embedding tensor shape:")
log(token_embeddings.shape)

log("---- End Step 7: Token, ID, and embedding together ----")
log("---- End LLM processing demo ----")

# Close file
output_file.close()