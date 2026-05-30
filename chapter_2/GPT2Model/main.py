from transformers import GPT2TokenizerFast, GPT2Model

tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
#model = GPT2Model.from_pretrained("gpt2")
model = GPT2Model.from_pretrained("openai-community/gpt2")

text = "Hello world!"

inputs = tokenizer(text, return_tensors="pt")

outputs = model(**inputs)

print(outputs.last_hidden_state.shape)