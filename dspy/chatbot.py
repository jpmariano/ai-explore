import dspy


lm = dspy.LM(
    model="openai/TinyLlama-1.1B-Chat-v1.0",
    api_base="http://localhost:1234/v1",
    api_key="lm-studio",
    temperature=0.7,
    max_tokens=500,
)

dspy.configure(lm=lm)


class ChatSignature(dspy.Signature):
    """You are a friendly helpful chatbot. Give short, clear answers."""

    history = dspy.InputField(desc="Previous conversation")
    user_message = dspy.InputField(desc="The user's latest message")
    assistant_reply = dspy.OutputField(desc="A short helpful reply")


class ChatBot(dspy.Module):
    def __init__(self):
        super().__init__()
        self.respond = dspy.Predict(ChatSignature)

    def forward(self, history, user_message):
        return self.respond(
            history=history,
            user_message=user_message,
        )


def main():
    bot = ChatBot()
    history = ""

    print("TinyLlama DSPy Chatbot")
    print("Type 'exit' to quit\n")

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in {"exit", "quit"}:
            print("Bot: Goodbye!")
            break

        try:
            result = bot(
                history=history,
                user_message=user_input,
            )

            reply = result.assistant_reply.strip()

        except Exception as e:
            print("\nDSPy error:")
            print(e)
            print("\nLast DSPy prompt/response:")
            dspy.inspect_history(n=1)
            continue

        print(f"Bot: {reply}\n")

        history += f"User: {user_input}\n"
        history += f"Assistant: {reply}\n"


if __name__ == "__main__":
    main()