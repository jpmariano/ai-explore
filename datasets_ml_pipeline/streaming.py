from datasets import load_dataset

streaming_dataset = load_dataset(
    "imdb",
    split="train",
    streaming=True
)

print(streaming_dataset)

for example in streaming_dataset:
    print(example)
    break