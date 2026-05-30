from pathlib import Path
import json

import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
)

# PEFT = Parameter Efficient Fine Tuning
# LoRA trains only small adapter layers instead of the full model
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
)

# ---------------------------------------------------------
# Base model from Hugging Face
# ---------------------------------------------------------
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# JSONL training file
# Each line should look like:
# {"prompt": "Is Apples healthy or unhealthy?", "answer": "Healthy"}
data_path = "docs/train.jsonl"

# ---------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(model_name)

# TinyLlama does not define a pad token
# We reuse EOS token for padding
tokenizer.pad_token = tokenizer.eos_token

# ---------------------------------------------------------
# Load the original pretrained model
# ---------------------------------------------------------
base_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
)

base_model.config.use_cache = False

# ---------------------------------------------------------
# LoRA Configuration
# ---------------------------------------------------------
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
)

# ---------------------------------------------------------
# Wrap the base model with LoRA adapters
# ---------------------------------------------------------
model = get_peft_model(base_model, lora_config)

# Print how many parameters are trainable
model.print_trainable_parameters()

# ---------------------------------------------------------
# Read JSONL training file
# ---------------------------------------------------------
def load_jsonl(path):
    examples = []

    with Path(path).open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            # Skip blank lines
            if not line:
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {path}: {error}"
                ) from error

            if "prompt" not in row or "answer" not in row:
                raise ValueError(
                    f"Line {line_number} must contain both 'prompt' and 'answer'."
                )

            prompt = str(row["prompt"]).strip()
            answer = str(row["answer"]).strip()

            if not prompt or not answer:
                raise ValueError(
                    f"Line {line_number} has an empty prompt or answer."
                )

            examples.append({
                "prompt": prompt,
                "answer": answer,
            })

    if not examples:
        raise ValueError(f"No training examples found in {path}.")

    return examples


examples = load_jsonl(data_path)
dataset = Dataset.from_list(examples)

# ---------------------------------------------------------
# Tokenization function
# ---------------------------------------------------------
def tokenize(example):
    question = example["prompt"].strip()
    answer = example["answer"].strip()

    prompt = f"### Question:\n{question}\n\n### Answer:\n"
    answer = answer + tokenizer.eos_token

    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]

    input_ids = prompt_ids + answer_ids
    labels = [-100] * len(prompt_ids) + answer_ids

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": [1] * len(input_ids),
    }


tokenized = dataset.map(tokenize, remove_columns=dataset.column_names)

# ---------------------------------------------------------
# Custom padding function
# ---------------------------------------------------------
def collate(batch):
    max_len = max(len(x["input_ids"]) for x in batch)

    input_ids = []
    labels = []
    attention_mask = []

    for x in batch:
        pad_len = max_len - len(x["input_ids"])

        input_ids.append(
            x["input_ids"] + [tokenizer.pad_token_id] * pad_len
        )

        labels.append(
            x["labels"] + [-100] * pad_len
        )

        attention_mask.append(
            x["attention_mask"] + [0] * pad_len
        )

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
    }


# ---------------------------------------------------------
# Training settings
# ---------------------------------------------------------
training_args = TrainingArguments(
    output_dir="./health_food_demo_lora",

    # Batch size per GPU
    per_device_train_batch_size=4,

    # Number of passes through dataset
    num_train_epochs=30,

    # LoRA usually uses higher learning rates
    learning_rate=2e-4,

    logging_steps=5,

    save_steps=100,

    save_total_limit=2,

    report_to="none",
)

# ---------------------------------------------------------
# Hugging Face Trainer
# ---------------------------------------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized,
    data_collator=collate,
)

# ---------------------------------------------------------
# Start training
# ---------------------------------------------------------
trainer.train()

# ---------------------------------------------------------
# Save LoRA adapter
# ---------------------------------------------------------
model.save_pretrained("./health_food_demo_lora")

# Save tokenizer too
tokenizer.save_pretrained("./health_food_demo_lora")
