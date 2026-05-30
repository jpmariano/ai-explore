# Install Peft

```bash
pip install peft
```

# Convert your Model to GGUF

```bash
python <file/path>/llama_cpp/convert_lora_to_gguf.py ./<health_food_demo_lora> --base-model-id <TinyLlama/TinyLlama-1.1B-Chat-v1.0>  --outfile <health_food_demo_lora>.gguf
```

# Quantize
Note: You cannot quantize the lora adapter

# Uploading to Huggingface
```bash
hf upload <username>/health_food_demo_lora ./health_food_demo_lora
```