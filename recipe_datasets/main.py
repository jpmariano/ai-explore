from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

import numpy as np
import torch


# =====================================================
# 1. Load Dataset
# =====================================================

print("Loading dataset...")

ds = load_dataset("tiptoghosh/food-recipes-15k")
data = ds["train"]

print("Columns:")
print(data.column_names)

# Remove image column(s) if present
image_columns = [
    col
    for col, feature in data.features.items()
    if feature.__class__.__name__ == "Image"
]

if image_columns:
    print(f"Removing image columns: {image_columns}")
    data = data.remove_columns(image_columns)


# =====================================================
# 2. Convert rows to searchable text
# =====================================================

def row_to_text(row):
    parts = []

    for key, value in row.items():
        if value is None:
            continue

        if isinstance(value, list):
            value = ", ".join(str(v) for v in value)

        parts.append(f"{key}: {value}")

    return "\n".join(parts)


print("Preparing documents...")

documents = [row_to_text(row) for row in data]

print(f"Loaded {len(documents)} recipes")


# =====================================================
# 3. Create Embeddings: takes all 15,000 recipes and converts them into vectors.
# =====================================================

print("Loading embedding model...")

embedder = SentenceTransformer("all-MiniLM-L6-v2")

print("Generating embeddings...")

embeddings = embedder.encode(
    documents,
    convert_to_numpy=True,
    show_progress_bar=True,
).astype(np.float32)

# Normalize embeddings for cosine similarity
embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

print(f"Indexed {len(embeddings)} recipes using NumPy search")

# =====================================================
# 4. Load FLAN-T5
# =====================================================

print("Loading LLM...")

tokenizer = AutoTokenizer.from_pretrained(
    "google/flan-t5-base"
)

model = AutoModelForSeq2SeqLM.from_pretrained(
    "google/flan-t5-base"
)


# =====================================================
# 6. Retrieval Function
# =====================================================

def retrieve(query, k=3):
    #Convert question to embedding
    query_embedding = embedder.encode(
        [query],
        convert_to_numpy=True
    ).astype(np.float32)

    query_embedding = query_embedding / np.linalg.norm(
        query_embedding,
        axis=1,
        keepdims=True
    )
    #Retrieve similar recipes
    scores = np.dot(embeddings, query_embedding[0])

    top_indices = np.argsort(scores)[-k:][::-1]
    #Return list of Recipes that closely relates
    return [documents[idx] for idx in top_indices]


# =====================================================
# 7. Generation Function
# =====================================================

def generate_answer(prompt):
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.7
        )

    return tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )


# =====================================================
# 8. RAG Function
# =====================================================

def ask(query):
    #From Step 6
    retrieved_docs = retrieve(query, k=3)
    '''
    example:
    retrieved_docs = [
    "Recipe: Tuna Bean Salad\nIngredients: tuna, white beans...",
    "Recipe: Mediterranean Tuna Bowl\nIngredients: tuna, chickpeas...",
    "Recipe: Tuna Wrap\nIngredients: tuna, beans, tortilla..."
    ]
    '''
    #Build the context Build Context
    context = "\n\n---\n\n".join(retrieved_docs)

    prompt = f"""
You are a helpful cooking assistant.

Use ONLY the recipe information below.

Recipe Context:
{context}

Question:
{query}

Answer:
"""

    return generate_answer(prompt)


# =====================================================
# 9. Interactive Chat
# =====================================================

if __name__ == "__main__":
    print("\nRecipe RAG Ready!")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("Question: ")

        if question.lower() in ["exit", "quit"]:
            break

        answer = ask(question)

        print("\nAnswer:")
        print(answer)
        print("\n" + "=" * 60 + "\n")