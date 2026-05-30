from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_path = "./health_food_demo"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)
model.eval()


def score_answer(prompt, answer):
    full_text = prompt + answer + tokenizer.eos_token

    inputs = tokenizer(full_text, return_tensors="pt")
    input_ids = inputs["input_ids"]

    with torch.no_grad():
        outputs = model(input_ids=input_ids)
        logits = outputs.logits

    prompt_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
    answer_start = prompt_ids.shape[1]

    log_probs = torch.log_softmax(logits, dim=-1)

    scores = []

    for i in range(answer_start, input_ids.shape[1]):
        token_id = input_ids[0, i]
        token_score = log_probs[0, i - 1, token_id].item()
        scores.append(token_score)

    return sum(scores) / len(scores)


def classify_food(food_name):
    # MUST match training format
    prompt = f"Is {food_name} healthy or unhealthy?"

    choices = ["Healthy", "Unhealthy", "It's not a food"]

    scores = {
        choice: score_answer(prompt, choice)
        for choice in choices
    }

    best_answer = max(scores, key=scores.get)

    return best_answer, scores


food = "cat"

answer, scores = classify_food(food)

print("Food:", food)
print("Answer:", answer)
print("Scores:", scores)