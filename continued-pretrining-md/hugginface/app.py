    import gradio as gr
    from huggingface_hub import hf_hub_download
    from llama_cpp import Llama

    MODEL_REPO = "jmarianodc/health_food_demo"
    MODEL_FILE = "health_food_demo-Q4_K_M.gguf"

    model_path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename=MODEL_FILE
    )

    llm = Llama(
        model_path=model_path,
        n_ctx=2048,
        n_threads=2,
        verbose=False
    )



    def build_prompt(name):
        name = name.strip().title()

        plural_words = ["Fries", "Chips", "Noodles", "Beans", "Nuts", "Seeds", "Drinks"]

        if any(name.endswith(word) for word in plural_words):
            return f"Are {name} healthy or unhealthy?\n### Answer:\n"

        return f"Is {name} healthy or unhealthy?\n### Answer:\n"




    def classify_food(food_name):
        food_name = food_name.strip()

        if not food_name:
            return "Please enter a food name."

        prompt = build_prompt(food_name)

        output = llm(
            prompt,
            max_tokens=10,
            temperature=0,
            top_p=1,
            stop=["\n", "<|endoftext|>"]
        )

        answer = output["choices"][0]["text"].strip()
        answer_lower = answer.lower()

        if answer_lower.startswith("unhealthy"):
            return f"❌ {food_name} is Unhealthy"
        elif answer_lower.startswith("healthy"):
            return f"✅ {food_name} is Healthy"
        elif "not a food" in answer_lower:
            return f"⚠️ {food_name} is not a food"
        else:
            return f"Model answer: {answer}"

    with gr.Blocks(theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🥗 Health Food Classifier

        Enter an item and the AI model will classify it as:

        - Healthy ✅
        - Unhealthy ❌
        - Not a food ⚠️
        """)

        food_input = gr.Textbox(
            label="Enter Food",
            placeholder="Example: Pizza"
        )

        output_box = gr.Textbox(label="Result")

        with gr.Row():
            submit_btn = gr.Button("Check")
            clear_btn = gr.Button("Clear")

        submit_btn.click(
            fn=classify_food,
            inputs=food_input,
            outputs=output_box
        )

        clear_btn.click(
            fn=lambda: ("", ""),
            inputs=[],
            outputs=[food_input, output_box]
        )

        gr.Examples(
            examples=[
                ["Pizza"],
                ["Salmon"],
                ["Cucumber"],
                ["French Fries"]
            ],
            inputs=food_input
        )

    demo.launch()