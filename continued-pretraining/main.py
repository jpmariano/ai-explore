from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


model_name = "distilgpt2"

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token



model = AutoModelForCausalLM.from_pretrained(model_name)

#loading multiple files: data_files={"train": "docs/**/*.md"}

dataset = load_dataset("text", data_files={"train": "train.txt"})


def tokenize(batch):
    return tokenizer(batch["text"])


tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"])

block_size = 32

def group_texts(examples):
    all_ids = []
    #Step A: Concatenate Everything from [[1,2,3], [4,5], [6,7,8,9]] to [1,2,3,4,5,6,7,8,9]
    for ids in examples["input_ids"]:
        all_ids.extend(ids)
    #Step B: Handle Empty Case for safety checks
    if len(all_ids) == 0:
        return {"input_ids": []}
    #Step C: Handle Small Data: If fewer than 32 tokens exist, keep them as one sample.
    if len(all_ids) < block_size:
        return {"input_ids": [all_ids]}
    #Step D: Trim Extra Tokens: This rounds down to nearest multiple of 32.
    total_length = (len(all_ids) // block_size) * block_size
    #drops leftover tokens.
    all_ids = all_ids[:total_length]
    #Create Chunks from [1..64] to [[1..32],[33..64]]
    chunks = [
        all_ids[i : i + block_size]
        for i in range(0, total_length, block_size)
    ]
    #Now each training sample is exactly 32 tokens.
    return {"input_ids": chunks}

#Apply Grouping
lm_dataset = tokenized.map(
    group_texts,
    batched=True,
    remove_columns=tokenized["train"].column_names,
)

print(lm_dataset)
print(len(lm_dataset["train"]))
print(lm_dataset["train"][0])

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
)

training_args = TrainingArguments(
    output_dir="./continued_pretrained_model",
    per_device_train_batch_size=2,
    num_train_epochs=3,
    learning_rate=5e-5,
    logging_steps=10,
    save_steps=100,
    save_total_limit=2,
)
#Create Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=lm_dataset["train"],
    data_collator=data_collator,
)


print(lm_dataset)
print("Number of training samples:", len(lm_dataset["train"]))

#Start Training
trainer.train()


model.save_pretrained("./my_model")
tokenizer.save_pretrained("./my_model")
