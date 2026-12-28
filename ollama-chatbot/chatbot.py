import ollama

MODEL = "llama3.1:8b"

messages = [
    {"role": "system", "content": "You are a friendly, concise assistant."}
]

print("Chatbot ready. Type 'quit' to exit.\n")

while True:
    user_input = input("You: ")
    if user_input.lower() in ("quit", "exit"):
        break

    messages.append({"role": "user", "content": user_input})

    stream = ollama.chat(model=MODEL, messages=messages, stream=True)

    print("Bot: ", end="", flush=True)
    reply = ""
    for chunk in stream:
        piece = chunk["message"]["content"]
        print(piece, end="", flush=True)
        reply += piece
    print("\n")

    messages.append({"role": "assistant", "content": reply})