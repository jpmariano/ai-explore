from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding
)
from torch.utils.data import DataLoader
import torch
from torch.optim import AdamW

# Load dataset
raw_datasets = load_dataset("glue", "mrpc")

# Tokenizer
checkpoint = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)

# Tokenize function
def tokenize_function(example):
    return tokenizer(
        example["sentence1"],
        example["sentence2"],
        truncation=True
    )

# Tokenize dataset
tokenized_datasets = raw_datasets.map(
    tokenize_function,
    batched=True
)

# Cleanup columns
tokenized_datasets = tokenized_datasets.remove_columns(
    ["sentence1", "sentence2", "idx"]
)

tokenized_datasets = tokenized_datasets.rename_column(
    "label",
    "labels"
)

tokenized_datasets.set_format("torch")

# DataLoader
data_collator = DataCollatorWithPadding(tokenizer)

train_dataloader = DataLoader(
    tokenized_datasets["train"],
    batch_size=8,
    shuffle=True,
    collate_fn=data_collator
)

# Load model
model = AutoModelForSequenceClassification.from_pretrained(
    checkpoint,
    num_labels=2
)

# Optimizer
optimizer = AdamW(model.parameters(), lr=5e-5)

# Training mode
model.train()

# ONE training step demo
for batch in train_dataloader:
    # -----------------------------
    # Step 1 Forward pass through neural network.
    # -----------------------------
    outputs = model(**batch)
    # -----------------------------
    # Step 2 Compute prediction error.
    # -----------------------------
    loss = outputs.loss

    print("Loss:", loss.item())

    # -----------------------------
    # Step 3 Backpropagation: Compute gradients.
    # -----------------------------
    loss.backward()

    # -----------------------------
    # Step 4 Update model weights: Model Learns
    # -----------------------------
    optimizer.step()

    # -----------------------------
    # Step 5 Reset Gradients: Clear old gradients
    # -----------------------------
    optimizer.zero_grad()

    break