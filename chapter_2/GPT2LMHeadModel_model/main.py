from transformers import GPT2TokenizerFast, GPT2LMHeadModel
from pathlib import Path
import json

model_name = "openai-community/gpt2"
local_dir = Path(".")

# 1. Download from Hugging Face
tokenizer = GPT2TokenizerFast.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name)

# 2. Save files locally
tokenizer.save_pretrained(local_dir)
model.save_pretrained(local_dir)

print("Files saved:")
for file in local_dir.iterdir():
    print(file.name)

# 3. Load again, but now from your local folder
tokenizer = GPT2TokenizerFast.from_pretrained(local_dir)
model = GPT2LMHeadModel.from_pretrained(local_dir)

text = "Artificial intelligence is"

inputs = tokenizer(text, return_tensors="pt")

outputs = model.generate(
    **inputs,
    max_length=20,
    pad_token_id=tokenizer.eos_token_id
)

result = tokenizer.decode(outputs[0], skip_special_tokens=True)

print(result)

with open("./config.json") as f:
    config = json.load(f)
print(config["n_layer"])
print(config["n_head"])
print(config["n_embd"])
print(config["vocab_size"])