from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_path = "/Users/johnpaulmariano/Documents/github/ai-explore/continued-pretrining-md/health_food_demo"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)

model.eval()

prompt = """### Item: Broccoli
* **Classification**:"""

inputs = tokenizer(prompt, return_tensors="pt")

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=80,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        pad_token_id=tokenizer.eos_token_id,
    )

result = tokenizer.decode(outputs[0], skip_special_tokens=True)

print(result)