from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer
import torch


MODEL_PATH = "./health_food_demo_lora"

device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoPeftModelForCausalLM.from_pretrained(MODEL_PATH)
model.to(device)
model.eval()


def format_prompt(question: str) -> str:
    return f"### Question:\n{question.strip()}\n\n### Answer:\n"


def score_answer(question: str, answer: str) -> float:
    prompt = format_prompt(question)
    full_text = prompt + answer.strip() + tokenizer.eos_token

    inputs = tokenizer(
        full_text,
        return_tensors="pt",
        add_special_tokens=False,
    ).to(device)

    prompt_ids = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
    )["input_ids"]

    answer_start = prompt_ids.shape[1]

    with torch.no_grad():
        logits = model(**inputs).logits

    log_probs = torch.log_softmax(logits, dim=-1)
    input_ids = inputs["input_ids"]

    scores = []

    for i in range(answer_start, input_ids.shape[1]):
        token_id = input_ids[0, i]
        token_score = log_probs[0, i - 1, token_id].item()
        scores.append(token_score)

    return sum(scores) / len(scores)


def classify_question(question: str):
    generated = generate_answer(question)

    if generated.startswith("Healthy"):
        return "Healthy"

    if generated.startswith("Unhealthy"):
        return "Unhealthy"

    if generated.startswith("It's not a food"):
        return "It's not a food"

    return generated


def generate_answer(question: str) -> str:
    prompt = format_prompt(question)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=10,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()


def test_food(food_name: str):
    question = f"Is {food_name} healthy or unhealthy?"

    predicted_answer = classify_question(question)
    generated_answer = generate_answer(question)

    print("Food:", food_name)
    print("Question:", question)
    print("Predicted:", predicted_answer)
    print("Generated:", generated_answer)


if __name__ == "__main__":
    test_food("car")