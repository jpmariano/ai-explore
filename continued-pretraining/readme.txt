Simple continued-pretraining example

This is a small educational example using distilgpt2.

pip install transformers datasets accelerate torch

Create train.txt:

Your domain text goes here.

Example:
Our company refund policy allows customers to request a refund within 30 days.
Refunds are processed only after the product is inspected.


Best way to estimate memory
pip install accelerate
accelerate estimate-memory gpt2
accelerate estimate-memory Qwen/Qwen2.5-0.5B


Training Arguements Documentation
https://huggingface.co/docs/transformers/v4.36.0/en/main_classes/trainer#transformers.TrainingArguments