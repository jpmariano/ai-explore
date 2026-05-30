from transformers import GPT2TokenizerFast, GPT2LMHeadModel

tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
#model = GPT2LMHeadModel.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2")

text = "Artificial intelligence is"

inputs = tokenizer(text, return_tensors="pt")

# Generate new tokens
outputs = model.generate(
    **inputs,
    max_length=20
)

# Decode generated token IDs
result = tokenizer.decode(outputs[0])

print(result)