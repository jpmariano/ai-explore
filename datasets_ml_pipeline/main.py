from datasets import load_dataset
from transformers import AutoTokenizer, DataCollatorWithPadding
from torch.utils.data import DataLoader

# 1. Load dataset
raw_datasets = load_dataset("glue", "mrpc")

# 2. Load tokenizer
checkpoint = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)

# 3. Tokenization function
def tokenize_function(example):
    return tokenizer(
        example["sentence1"],
        example["sentence2"],
        truncation=True
    )

# 4. Apply tokenizer to whole dataset
tokenized_datasets = raw_datasets.map(
    tokenize_function,
    batched=True
)

# 5. Remove text columns because model only needs numbers
tokenized_datasets = tokenized_datasets.remove_columns(
    ["sentence1", "sentence2", "idx"]
)

# 6. Rename label column to labels
tokenized_datasets = tokenized_datasets.rename_column(
    "label",
    "labels"
)

# 7. Set format for PyTorch
tokenized_datasets.set_format("torch")

# 8. Create batches
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
# 8 samples at a time
train_dataloader = DataLoader(
    tokenized_datasets["train"],
    batch_size=8,
    shuffle=True,
    collate_fn=data_collator
)

# 9. Look at one batch
for batch in train_dataloader:
    print(batch.keys())
    print(batch["input_ids"].shape)
    print(batch["attention_mask"].shape)
    print(batch["labels"].shape)
    break
'''
Means:
torch.Size([8, 54])
8 example 54 tokens each
'''

