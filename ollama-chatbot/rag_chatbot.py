import sys
import numpy as np
import ollama

# ---------- Settings ----------
CHAT_MODEL = "llama3.1:8b"
EMBED_MODEL = "nomic-embed-text"
DOC_PATH = "document.txt"   # your document (.txt, .md or .pdf)
CHUNK_SIZE = 800            # characters per chunk
OVERLAP = 150               # characters shared between neighbouring chunks
TOP_K = 3                   # how many chunks to retrieve per question
# ------------------------------


def load_document(path):
    if path.lower().endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def chunk_text(text, size=CHUNK_SIZE, overlap=OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start:start + size].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks


def embed(texts):
    """Turn a list of strings into a (n, dim) numpy array of normalized vectors."""
    vectors = []
    for i in range(0, len(texts), 16):  # small batches
        resp = ollama.embed(model=EMBED_MODEL, input=texts[i:i + 16])
        vectors.extend(resp["embeddings"])
    arr = np.array(vectors, dtype=np.float32)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True)
    return arr


def retrieve(question, chunks, chunk_vectors, k=TOP_K):
    q_vec = embed([question])[0]
    scores = chunk_vectors @ q_vec          # cosine similarity (vectors are normalized)
    top = np.argsort(scores)[::-1][:k]
    return [chunks[i] for i in top]


# ---------- Build the index ----------
try:
    text = load_document(DOC_PATH)
except FileNotFoundError:
    sys.exit(f"Could not find '{DOC_PATH}'. Put it in the same folder as this script.")

chunks = chunk_text(text)
print(f"Loaded '{DOC_PATH}' and split it into {len(chunks)} chunks. Embedding...")
chunk_vectors = embed(chunks)
print("Done.\n")

# ---------- Chat loop ----------
messages = [
    {
        "role": "system",
        "content": (
            "You are a friendly, concise assistant. Answer using the provided "
            "context from the user's document. If the answer is not in the "
            "context, say you couldn't find it in the document."
        ),
    }
]

print("RAG chatbot ready. Type 'quit' to exit.\n")

while True:
    user_input = input("You: ")
    if user_input.lower() in ("quit", "exit"):
        break

    context = "\n\n---\n\n".join(retrieve(user_input, chunks, chunk_vectors))
    augmented = f"Context from the document:\n{context}\n\nQuestion: {user_input}"

    # Send the context-augmented question, but keep the history clean
    stream = ollama.chat(
        model=CHAT_MODEL,
        messages=messages + [{"role": "user", "content": augmented}],
        stream=True,
    )

    print("Bot: ", end="", flush=True)
    reply = ""
    for chunk in stream:
        piece = chunk["message"]["content"]
        print(piece, end="", flush=True)
        reply += piece
    print("\n")

    messages.append({"role": "user", "content": user_input})
    messages.append({"role": "assistant", "content": reply})
