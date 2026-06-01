import gradio as gr
import numpy as np
import torch

from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


DATASET_NAMES = [
    "tiptoghosh/food-recipes-15k",
    "joackimagno/FILIPINO_RECIPES_1K",
]

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "google/flan-t5-base"


def row_to_text(row):
    parts = []

    for key, value in row.items():
        if value is None:
            continue

        if isinstance(value, list):
            value = ", ".join(str(v) for v in value)

        parts.append(f"{key}: {value}")

    return "\n".join(parts)


def load_single_dataset(dataset_name):
    print(f"Loading dataset: {dataset_name}")

    ds = load_dataset(dataset_name)
    data = ds["train"]

    image_columns = [
        col
        for col, feature in data.features.items()
        if feature.__class__.__name__ == "Image"
    ]

    if image_columns:
        data = data.remove_columns(image_columns)

    documents = []

    for row in data:
        text = row_to_text(row)

        document = f"""
DATASET SOURCE: {dataset_name}

{text}
""".strip()

        documents.append(document)

    print(f"Loaded {len(documents)} recipes from {dataset_name}")

    return documents


def load_all_datasets():
    all_documents = []

    for dataset_name in DATASET_NAMES:
        dataset_documents = load_single_dataset(dataset_name)
        all_documents.extend(dataset_documents)

    return all_documents


def load_resources():
    documents = load_all_datasets()

    print(f"Total recipes loaded: {len(documents)}")

    print("Loading embedding model...")
    embedder = SentenceTransformer(EMBEDDING_MODEL)

    print("Generating embeddings...")
    embeddings = embedder.encode(
        documents,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)

    embeddings = embeddings / np.linalg.norm(
        embeddings,
        axis=1,
        keepdims=True,
    )

    print("Loading LLM...")
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL)

    return documents, embeddings, embedder, tokenizer, model


print("Loading datasets and models...")
DOCUMENTS, EMBEDDINGS, EMBEDDER, TOKENIZER, MODEL = load_resources()
print("Recipe RAG app is ready.")


def retrieve(query, k=3):
    query_embedding = EMBEDDER.encode(
        [query],
        convert_to_numpy=True,
    ).astype(np.float32)

    query_embedding = query_embedding / np.linalg.norm(
        query_embedding,
        axis=1,
        keepdims=True,
    )

    scores = np.dot(EMBEDDINGS, query_embedding[0])
    top_indices = np.argsort(scores)[-k:][::-1]

    results = []

    for idx in top_indices:
        results.append(
            {
                "text": DOCUMENTS[idx],
                "score": float(scores[idx]),
            }
        )

    return results


def generate_answer(prompt):
    inputs = TOKENIZER(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    )

    with torch.no_grad():
        outputs = MODEL.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
        )

    return TOKENIZER.decode(
        outputs[0],
        skip_special_tokens=True,
    )


def ask_recipe_app(query, number_of_recipes):
    if not query.strip():
        return "Please ask a recipe question.", ""

    retrieved = retrieve(query, int(number_of_recipes))

    context = "\n\n---\n\n".join(item["text"] for item in retrieved)

    prompt = f"""
You are a helpful cooking assistant.

Use ONLY the recipe information below.
If the recipe context does not contain the answer, say that you do not know based on the available recipes.

Recipe Context:
{context}

Question:
{query}

Answer:
"""

    answer = generate_answer(prompt)

    sources = []

    for i, item in enumerate(retrieved, start=1):
        sources.append(
            f"### Retrieved Recipe {i} — similarity score: {item['score']:.3f}\n"
            f"```text\n{item['text'][:2000]}\n```"
        )

    return answer, "\n\n".join(sources)


example_questions = [
    "What can I cook with chicken and rice?",
    "Suggest a quick vegetarian dinner.",
    "How do I make chicken adobo?",
    "Give me a Filipino recipe with pork.",
    "What dessert can I make with bananas?",
]


with gr.Blocks(title="Recipe RAG Assistant") as demo:
    gr.Markdown(
        """
# 🍳 Recipe RAG Assistant

Ask a cooking question and this app will search multiple recipe datasets, retrieve relevant recipes, and generate an answer.
"""
    )

    with gr.Row():
        with gr.Column(scale=2):
            query = gr.Textbox(
                label="Ask a recipe question",
                placeholder="Example: How do I make chicken adobo?",
                lines=3,
            )

            number_of_recipes = gr.Slider(
                minimum=1,
                maximum=5,
                value=3,
                step=1,
                label="Number of recipes to retrieve",
            )

            submit = gr.Button("Find Recipes")

        with gr.Column(scale=3):
            answer = gr.Textbox(
                label="Cooking Assistant Answer",
                lines=8,
            )

    retrieved_sources = gr.Markdown()

    gr.Examples(
        examples=example_questions,
        inputs=query,
    )

    submit.click(
        fn=ask_recipe_app,
        inputs=[query, number_of_recipes],
        outputs=[answer, retrieved_sources],
    )

    query.submit(
        fn=ask_recipe_app,
        inputs=[query, number_of_recipes],
        outputs=[answer, retrieved_sources],
    )


if __name__ == "__main__":
    demo.launch()