#!/usr/bin/env python
# coding: utf-8


# In[7]:


import numpy as np
import faiss
import tiktoken

from openai import OpenAI


# In[16]:


import os

print(os.getcwd())
print(os.path.exists(".env"))


# In[17]:


import os
from dotenv import load_dotenv

load_dotenv()

print(os.path.exists(".env"))
print(os.getenv("OPENAI_API_KEY") is not None)


# In[18]:


client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-5.6"

DATA_FILE = "data/knowledge.txt"


# In[19]:


def load_document():
    with open(DATA_FILE, "r", encoding="utf-8") as file:
        return file.read()


# In[20]:


def chunk_text(text, chunk_size=500):
    words = text.split()

    chunks = []

    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)

    return chunks


# In[21]:


def get_embedding(text):
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    )

    return response.data[0].embedding


# In[22]:


def build_vector_database(chunks):

    embeddings = []

    for chunk in chunks:
        embedding = get_embedding(chunk)
        embeddings.append(embedding)

    embeddings = np.array(embeddings).astype("float32")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(embeddings)

    return index, embeddings


# In[23]:


def search(query, chunks, index, top_k=3):

    query_embedding = get_embedding(query)

    query_vector = np.array(
        [query_embedding]
    ).astype("float32")

    distances, indices = index.search(
        query_vector,
        top_k
    )

    results = []

    for i in indices[0]:

        if i < len(chunks):
            results.append(chunks[i])

    return results


# In[24]:


def count_tokens(text):

    encoding = tiktoken.get_encoding("cl100k_base")

    tokens = encoding.encode(text)

    return len(tokens)


# In[26]:


def generate_answer(question, context):

    prompt = f"""
You are a BFSI payment systems assistant.

Answer the user's question using ONLY the information
provided in the context below.

If the answer cannot be found in the context,
say:

"I don't have enough information in my knowledge base."

Do not invent facts.

Context:
{context}

User question:
{question}
"""

    response = client.responses.create(
        model=LLM_MODEL,
        input=prompt
    )

    return response.output_text


# In[27]:


def ask_question(question):

    document = load_document()

    chunks = chunk_text(document)

    index, embeddings = build_vector_database(chunks)

    relevant_chunks = search(
        question,
        chunks,
        index,
        top_k=3
    )

    context = "\n\n".join(relevant_chunks)

    answer = generate_answer(
        question,
        context
    )

    token_count = count_tokens(question)

    return answer, token_count, relevant_chunks


# In[ ]:




