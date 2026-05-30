from datasets import load_dataset

#raw_datasets = load_dataset("glue", "mrpc")
raw_datasets = load_dataset("jmarianodc/healthyfoods")

#print(raw_datasets) outputs: DatasetDict)

#load a single dataset by index
print(raw_datasets)
#load a the first six datasets
print(raw_datasets["train"][:6])    