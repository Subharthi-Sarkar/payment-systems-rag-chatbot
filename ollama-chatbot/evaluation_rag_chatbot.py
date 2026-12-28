import json
import math
import re
import sys
import time
import os

import numpy as np
import ollama

# ---------- Settings (keep CHUNK_SIZE / OVERLAP / K same as rag_chatbot.py) ----------
CHAT_MODEL = "llama3.1:8b"
JUDGE_MODEL = "llama3.1:8b"        # a bigger model gives more reliable judging
EMBED_MODEL = "nomic-embed-text"
DOC_PATH = "document.txt"
EVAL_PATH = "eval_set.json"
CHUNK_SIZE = 800
OVERLAP = 150
K = 3
TIMEOUT_SECONDS = 120
# --------------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a friendly, concise assistant. Answer using the provided "
    "context from the user's document. If the answer is not in the "
    "context, say you couldn't find it in the document."
)

client = ollama.Client(timeout=TIMEOUT_SECONDS)


def load_document(path):
    if path.lower().endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def chunk_text(text, size=CHUNK_SIZE, overlap=OVERLAP):
    chunks, start = [], 0
    while start < len(text):
        chunk = text[start:start + size].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks


def embed(texts):
    vectors = []
    for i in range(0, len(texts), 16):
        resp = client.embed(model=EMBED_MODEL, input=texts[i:i + 16])
        vectors.extend(resp["embeddings"])
    arr = np.array(vectors, dtype=np.float32)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True)
    return arr


def normalize(s):
    s = re.sub(r"[^\w\s]", "", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def judge(prompt):
    r = client.chat(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0},
    )
    m = re.search(r"\b(YES|NO)\b", r["message"]["content"].upper())
    return bool(m) and m.group(1) == "YES"


def mean(values):
    return sum(values) / len(values) if values else float("nan")


# ---------- Load document and eval set ----------
try:
    chunks = chunk_text(load_document(DOC_PATH))
except FileNotFoundError:
    sys.exit(f"Could not find '{DOC_PATH}'.")

try:
    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        eval_set = json.load(f)
except FileNotFoundError:
    sys.exit(f"Could not find '{EVAL_PATH}'. Create it first (see the template).")

print(f"{len(chunks)} chunks. Embedding...")

CACHE_FILE = "chunk_vectors.npy"
if os.path.exists(CACHE_FILE) and np.load(CACHE_FILE).shape[0] == len(chunks):
    chunk_vectors = np.load(CACHE_FILE)
else:
    chunk_vectors = embed(chunks)
    np.save(CACHE_FILE, chunk_vectors)

rows = []
latencies = []
failures = timeouts = empties = 0
evaluated = 0

for item in eval_set:
    question = item["question"]
    reference = item["reference_answer"]
    evidence = [e.lower() for e in item["evidence"]]

    relevant = [any(e in c.lower() for e in evidence) for c in chunks]
    total_rel = sum(relevant)
    if total_rel == 0:
        print(f"SKIPPED (evidence not found in document): {question}")
        continue
    evaluated += 1

    t0 = time.perf_counter()

    # ----- Retrieval -----
    q_vec = embed([question])[0]
    top = np.argsort(chunk_vectors @ q_vec)[::-1][:K]
    flags = [relevant[i] for i in top]
    hits = sum(flags)

    precision = hits / K
    recall = hits / total_rel
    f1 = 2 * precision * recall / (precision + recall) if hits else 0.0
    hit_rate = 1.0 if hits else 0.0
    mrr = next((1 / (r + 1) for r, f in enumerate(flags) if f), 0.0)

    running, ap_sum = 0, 0.0
    for r, f in enumerate(flags):
        if f:
            running += 1
            ap_sum += running / (r + 1)
    ap = ap_sum / min(K, total_rel)

    dcg = sum(1 / math.log2(r + 2) for r, f in enumerate(flags) if f)
    idcg = sum(1 / math.log2(r + 2) for r in range(min(K, total_rel)))
    ndcg = dcg / idcg

    context = "\n\n---\n\n".join(chunks[i] for i in top)
    context_recall = mean([1.0 if e in context.lower() else 0.0 for e in evidence])

    row = {
        "question": question,
        "precision": precision, "recall": recall, "f1": f1,
        "hit_rate": hit_rate, "mrr": mrr, "map": ap, "ndcg": ndcg,
        "context_precision": ap, "context_recall": context_recall,
    }

    # ----- Generation -----
    answer = ""
    try:
        resp = client.chat(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context from the document:\n{context}\n\nQuestion: {question}"},
            ],
        )
        answer = resp["message"]["content"].strip()
    except Exception as e:
        if "timeout" in type(e).__name__.lower() or "timed out" in str(e).lower():
            timeouts += 1
        else:
            failures += 1
        print(f"ERROR on '{question}': {type(e).__name__}")
        rows.append(row)
        continue

    latencies.append(time.perf_counter() - t0)

    if not answer:
        empties += 1
        rows.append(row)
        continue

    a_vec, r_vec = embed([answer, reference])
    row["answer"] = answer
    row["exact_match"] = 1.0 if normalize(answer) == normalize(reference) else 0.0
    row["semantic_similarity"] = float(a_vec @ r_vec)
    row["answer_accuracy"] = float(judge(
        f"Question: {question}\nReference answer: {reference}\nCandidate answer: {answer}\n\n"
        "Does the candidate answer agree with the reference answer in meaning? Reply YES or NO."
    ))
    row["faithfulness"] = float(judge(
        f"Context:\n{context}\n\nAnswer: {answer}\n\n"
        "Is every claim in the answer supported by the context? Reply YES or NO."
    ))
    row["answer_relevancy"] = float(judge(
        f"Question: {question}\nAnswer: {answer}\n\n"
        "Does the answer directly address the question? Reply YES or NO."
    ))
    row["hallucination"] = 1.0 - row["faithfulness"]
    rows.append(row)

# ---------- Report ----------
if evaluated == 0:
    sys.exit("No usable questions. Check that your 'evidence' phrases appear in the document.")


def avg(key):
    return mean([r[key] for r in rows if key in r])


lat_sorted = sorted(latencies)
p95 = lat_sorted[int(0.95 * (len(lat_sorted) - 1))] if lat_sorted else float("nan")

report = [
    ("Retrieval", "Precision@K", avg("precision")),
    ("Retrieval", "Recall@K", avg("recall")),
    ("Retrieval", "F1-score", avg("f1")),
    ("Retrieval", "Hit Rate@K", avg("hit_rate")),
    ("Retrieval", "MRR", avg("mrr")),
    ("Retrieval", "MAP", avg("map")),
    ("Retrieval", "NDCG", avg("ndcg")),
    ("Context", "Context Precision", avg("context_precision")),
    ("Context", "Context Recall", avg("context_recall")),
    ("Generation", "Answer Accuracy", avg("answer_accuracy")),
    ("Generation", "Exact Match", avg("exact_match")),
    ("Generation", "Semantic Similarity", avg("semantic_similarity")),
    ("Generation", "Faithfulness", avg("faithfulness")),
    ("Generation", "Answer Relevancy", avg("answer_relevancy")),
    ("Generation", "Hallucination Rate", avg("hallucination")),
    ("Operations", "API Failure Rate", failures / evaluated),
    ("Operations", "Timeout Rate", timeouts / evaluated),
    ("Operations", "Avg Latency (s)", mean(latencies)),
    ("Operations", "P95 Latency (s)", p95),
    ("Operations", "Empty Response Rate", empties / evaluated),
]

print(f"\nEvaluated {evaluated} questions, K = {K}\n")
print(f"{'Category':<12}{'Metric':<24}{'Value':>8}")
print("-" * 44)
for cat, name, val in report:
    print(f"{cat:<12}{name:<24}{val:>8.3f}")

with open("eval_results.json", "w", encoding="utf-8") as f:
    json.dump({"summary": {n: v for _, n, v in report}, "per_question": rows}, f, indent=2)
print("\nPer-question details saved to eval_results.json")
