from transformers import (
    GPT2TokenizerFast,
    GPT2LMHeadModel,
    GenerationConfig,
)

model_name = "openai-community/gpt2"

tokenizer = GPT2TokenizerFast.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name)

# Load generation_config.json
generation_config = GenerationConfig.from_pretrained(".")

# GPT-2 has no pad token by default, so use EOS token as pad token
generation_config.pad_token_id = tokenizer.eos_token_id

text = "Artificial intelligence is"

inputs = tokenizer(text, return_tensors="pt")

outputs = model.generate(
    **inputs,
    generation_config=generation_config
)

result = tokenizer.decode(outputs[0], skip_special_tokens=True)

print("Prompt:")
print(text)

print("\nGenerated text:")
print(result)

print("\nGeneration config used:")
print(generation_config)