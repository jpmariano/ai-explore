from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
)
import torch

model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
data_path = "docs/train.jsonl"

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(model_name)

dataset = load_dataset("json", data_files=data_path, split="train")


def tokenize(example):
    prompt = example["prompt"]
    answer = example["answer"]

    prompt = prompt.strip() + "\n### Answer:\n"
    answer = answer.strip() + tokenizer.eos_token

    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]

    input_ids = prompt_ids + answer_ids

    # learn to predict only the answer
    labels = [-100] * len(prompt_ids) + answer_ids

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": [1] * len(input_ids),
    }


tokenized = dataset.map(tokenize, remove_columns=dataset.column_names)


def collate(batch):
    max_len = max(len(x["input_ids"]) for x in batch)

    input_ids = []
    labels = []
    attention_mask = []

    for x in batch:
        pad_len = max_len - len(x["input_ids"])

        input_ids.append(x["input_ids"] + [tokenizer.pad_token_id] * pad_len)
        labels.append(x["labels"] + [-100] * pad_len)
        attention_mask.append(x["attention_mask"] + [0] * pad_len)

    return {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(attention_mask),
    }


training_args = TrainingArguments(
    output_dir="./health_food_demo",
    per_device_train_batch_size=4,
    num_train_epochs=30,
    learning_rate=5e-5,
    logging_steps=5,
    save_steps=100,
    save_total_limit=2,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized,
    data_collator=collate,
)

trainer.train()

model.save_pretrained("./health_food_demo")
tokenizer.save_pretrained("./health_food_demo")