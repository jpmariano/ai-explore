# Login to HuggingFace
hf auth login
hf auth login --force


# Convert to GGUF

## Download llama.cpp
https://github.com/ggml-org/llama.cpp?utm_source=chatgpt.com
```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build
cmake --build build --config Release
```

### Install MAKE and sentencepiece
```bash
brew install cmake
python -m pip install sentencepiece
```

### Convert your Model to GGUF

```bash
python <file/path>/llama_cpp/convert_hf_to_gguf.py ./<health_food_demo> --outfile health_food_demo.gguf
python <file/path>/llama_cpp/convert_lora_to_gguf.py ./<health_food_demo> --outfile health_food_demo_lora.gguf
```

### Quantize
```bash
<file/path>/llama_cpp/build/bin/llama-quantize <health_food_demo.gguf> <health_food_demo-Q4_K_M.gguf> Q4_K_M
```

# Uploading to Huggingface
Upload Model

Example: https://huggingface.co/<hf_username>/health_food_demo
```bash
hf upload <hf_username>/health_food_demo ./health_food_demo
```
Example: https://huggingface.co/<hf_username>/health_food_demo_lora
```bash
hf upload <hf_username>/health_food_demo_lora ./health_food_demo_lora
```

# Uploading GGUF version of a model
Example: https://huggingface.co/<hf_username>/health_food_demo
```bash
hf upload \
  <hf_username>/health_food_demo \
  <file_path>/health_food_demo.gguf \
  health_food_demo.gguf

hf upload \
  <hf_username>/health_food_demo_lora \
  <file_path>/health_food_demo_lora.gguf \
  health_food_demo_lora.gguf
```


# Uploading to Quantize Version of a Model
Example: https://huggingface.co/<hf_username>/health_food_demo
```bash
hf upload \
  <hf_username>/health_food_demo \
  <file_path>/health_food_demo-Q4_K_M.gguf \
  health_food_demo-Q4_K_M.gguf
```

# Uploading README.md to Model
Example: https://huggingface.co/<hf_username>/health_food_demo
```bash
hf upload \
  <hf_username>/health_food_demo \
   <file_path>/README.md \
  README.md
```

# Deleting Files from the Model
Example: https://huggingface.co/<hf_username>/health_food_demo
```bash
hf repo-files delete \
  <hf_username>/health-food-demo \
  <filename.extension>
```


# Communicating with LMStudio with Curl
Example: download this model to your LMSTUDIO https://huggingface.co/<hf_username>/health_food_demo
```bash
curl http://localhost:1234/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "health_food_demo-Q4_K_M",
    "prompt": "Is Soda healthy or unhealthy?\n### Answer:\n",
    "temperature": 0,
    "top_p": 1,
    "max_tokens": 5
  }'
```



# Uploading Datasets
Example Datasets: https://huggingface.co/datasets/<hf_username>/healthyfoods
```bash
pip install -U huggingface_hub datasets
huggingface-cli login

hf upload \
  <hf_username>/healthyfoods \
  <file_path>/train.jsonl \
  train.jsonl \
  --repo-type dataset

hf repo-files delete \
  <hf_username>/healthyfoods \
  healthyfoods.md \
  --repo-type dataset

hf upload \
  <hf_username>/healthyfoods \
  <file_path>/README.md\
  README.md \
  --repo-type dataset

  hf upload \
  <hf_username>/healthyfoods \
  <file_path>README.md\
  README.md \
  --repo-type dataset
```
