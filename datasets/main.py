from datasets import load_dataset
import pandas as pd
#raw_datasets = load_dataset("glue", "mrpc")
#raw_datasets = load_dataset("jmarianodc/healthyfoods")

#raw_datasets = load_dataset("Umesh1212/security-scanning-dataset-tool-aasistant")
raw_datasets = load_dataset("mehmetisikhan/3d-prompt-quality-analysis")


#print(raw_datasets) outputs: DatasetDict)

#load a single dataset by index
print(raw_datasets)
#load a the first six datasets
#print(raw_datasets["train"][:1])    

# Get the train split
train_dataset = raw_datasets["train"]

# Convert to pandas DataFrame
df = train_dataset.to_pandas()

# Show first 5 rows
print(df.head())

# Show column names
print("\nColumns:")
print(df.columns)

# Show one row
print("\nRow 6:")
print(df.iloc[1])

# Access one column
#print("\nSentence1 column:")
#print(df["metadata"].iloc[6])