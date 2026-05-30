from tokenizer import SimpleTokenizerV1
import os
import re
import requests

file_path = "the-verdict.txt"

if not os.path.exists(file_path):
    print("Downloading file...")

    url = (
        "https://raw.githubusercontent.com/rasbt/"
        "LLMs-from-scratch/main/ch02/01_main-chapter-code/"
        "the-verdict.txt"
    )

    response = requests.get(url, timeout=30)
    response.raise_for_status()

    with open(file_path, "wb") as f:
        f.write(response.content)

    print(f"Downloaded {file_path} successfully.")

# Read the text file
with open(file_path, "r", encoding="utf-8") as f:
    raw_text = f.read()

# Preprocess text
#Start tokenization
preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)

# Remove empty strings and whitespace
preprocessed = [item.strip() for item in preprocessed if item.strip()]
#End tokenization
# Show first 30 tokens
print(preprocessed[:30])
print(len(preprocessed))
#Start Token to Token IDs
all_words = sorted(set(preprocessed))
vocab_size = len(all_words)

print(vocab_size)


vocab = {token:integer for integer,token in enumerate(all_words)}

for i, item in enumerate(vocab.items()):
    print(item)
    if i >= 50:
        break
#End Token to Token IDs

# Create tokenizer
tokenizer = SimpleTokenizerV1(vocab)

# Encode text into token IDs
#text = "I HAD always thought Jack Gisburn rather a cheap genius--though a good fellow enough."
text = """"It's the last he painted, you know,"Mrs. Gisburn said with pardonable pride."""
ids = tokenizer.encode(text)

print(ids)

# Decode token IDs back into text
decoded_text = tokenizer.decode(ids)

print(decoded_text)
print("---------- Adding Special Context to Token--------------")
all_tokens = sorted(list(set(preprocessed)))
all_tokens.extend(["<|endoftext|>", "<|unk|>"])
vocab = {token:integer for integer,token in enumerate(all_tokens)}
len(vocab.items())
for i, item in enumerate(list(vocab.items())[-5:]):
    print(item)
print("---------- End dding Special Context to Token--------------")