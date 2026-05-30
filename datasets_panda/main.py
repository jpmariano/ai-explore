from datasets import load_dataset
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
raw_datasets = load_dataset("glue", "mrpc")

# Get the train split
train_dataset = raw_datasets["train"]

# Convert to pandas DataFrame
df = train_dataset.to_pandas()

# -----------------------------
# BASIC EXPLORATION
# -----------------------------

# Show first 5 rows
print(df.head())

# Show column names
print("\nColumns:")
print(df.columns)

# Show one row
print("\nRow 6:")
print(df.iloc[6])

# Show first 6 rows
print("\nFirst 6 rows:")
print(df.iloc[:6])

# Access one column
print("\nSentence1 column:")
print(df["sentence1"].head())

# Filter rows
print("\nRows where label == 1:")
print(df[df["label"] == 1].head())

# Dataset size
print("\nShape:")
print(df.shape)

# -----------------------------
# STATISTICS
# -----------------------------

# Count labels
print("\nLabel counts:")
print(df["label"].value_counts())

# Percentage of each label
print("\nLabel percentages:")
print(df["label"].value_counts(normalize=True) * 100)

# Sentence lengths
df["sentence1_length"] = df["sentence1"].apply(len)
df["sentence2_length"] = df["sentence2"].apply(len)

print("\nSentence1 length statistics:")
print(df["sentence1_length"].describe())

# Average sentence length by label
print("\nAverage sentence1 length by label:")
print(df.groupby("label")["sentence1_length"].mean())


# -----------------------------
# VISUALIZATION
# -----------------------------

# Bar chart of labels
plt.figure()
df["label"].value_counts().plot(kind="bar")

plt.title("Label Distribution")
plt.xlabel("Label")
plt.ylabel("Count")

plt.show()

# Histogram of sentence lengths
plt.figure()
df["sentence1_length"].plot(kind="hist", bins=30)

plt.title("Sentence1 Length Distribution")
plt.xlabel("Sentence Length")
plt.ylabel("Frequency")

plt.show()