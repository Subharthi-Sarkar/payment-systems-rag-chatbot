OLLAMA CHATBOT WITH RAG
=======================

A local chatbot built with Ollama (https://ollama.com)(Initially llama 3.2 
was used but currently llama 3.1:8b is being used). It starts as a simple
chat program and grows into a RAG (Retrieval-Augmented Generation) chatbot
that answers questions from a document you provide. This project uses the
ISO 8583 document as its knowledge source.

Everything runs locally, so no document data leaves your machine.


PROJECT FILES
-------------

chatbot.py
    The basic chatbot. Streams replies from Ollama and remembers the
    conversation, but knows nothing about your document.

rag_chatbot.py
    The RAG chatbot. Splits your document into chunks, converts them to
    vectors, finds the chunks most relevant to each question, and passes
    them to the model.

evaluation_rag_chatbot.py
    Measures how well the RAG chatbot performs (retrieval, generation and
    operational metrics).

eval_set.json
    Test questions for the evaluation, with reference answers and evidence
    phrases from the ISO 8583 document.

document.txt
    The ISO 8583 document the chatbot reads (a .pdf also works).


REQUIREMENTS
------------

- Python 3.9.x
- Ollama installed and running
- Python libraries: ollama, numpy, and pypdf (only for PDF input)


SETUP
-----

1. Download the models (one time):

       ollama pull Ollama
       ollama pull nomic-embed-text

2. Install the Python libraries:

       pip install ollama numpy pypdf

3. Put your document in the project folder and name it document.txt, or
   change DOC_PATH in the settings block at the top of rag_chatbot.py
   (for example "ISO 8583.pdf").


RUNNING
-------

Open a terminal in the project folder (in VS Code, use the built-in
terminal) and run:

Basic chatbot:

    python chatbot.py

RAG chatbot:

    python rag_chatbot.py

On start, the RAG chatbot reads the document, splits it into chunks and
embeds them, which takes a minute or two for a large document. When you see
"RAG chatbot ready", ask questions about the document. Type quit or exit to
stop.


HOW THE RAG CHATBOT WORKS
-------------------------

1. Load:     reads the document (.txt, .md or .pdf).
2. Chunk:    cuts it into overlapping pieces (800 characters, 150 overlap).
3. Embed:    converts each chunk into a vector with nomic-embed-text, so
             chunks with similar meaning have similar vectors.
4. Retrieve: embeds your question and picks the top 3 chunks by cosine
             similarity.
5. Generate: sends those chunks and your question to Ollama, which
             answers from that context.


SETTINGS
--------

These are at the top of rag_chatbot.py and evaluation_rag_chatbot.py:

CHAT_MODEL    Model that writes the answers
EMBED_MODEL   Model that creates the vectors
DOC_PATH      The document to read
CHUNK_SIZE    Characters per chunk
OVERLAP       Characters shared between neighbouring chunks
TOP_K / K     Number of chunks retrieved per question

Keep these identical in both files, so the evaluation tests the real setup.


EVALUATING THE CHATBOT
----------------------

    python evaluation_rag_chatbot.py

It runs every question in eval_set.json and prints a table of metrics.
Per-question details are saved to eval_results.json.

Metrics measured:

Retrieval    Precision, Recall, F1-score, Hit Rate@K, MRR, MAP, NDCG
Context      Context Precision, Context Recall
Generation   Answer Accuracy, Exact Match, Semantic Similarity,
             Faithfulness, Answer Relevancy, Hallucination Rate
Operations   API Failure Rate, Timeout Rate, Latency, Empty Response Rate


Editing eval_set.json

Each entry has three fields:

- question:         what a user would ask.
- reference_answer: the correct answer, written briefly.
- evidence:         an exact phrase copied from your document that contains
                    the answer. The evaluation uses it to decide which
                    chunks count as relevant.

The evidence phrases must match the wording in your document.txt. Search
the file for each phrase (Ctrl+F). If a phrase is not found, the evaluation
prints SKIPPED for that question, and you should change the phrase to match
your document. Longer, more specific phrases give more accurate retrieval
scores, because very generic phrases match too many chunks.

The Answer Accuracy, Faithfulness and Answer Relevancy scores are judged by
an LLM (JUDGE_MODEL), so treat them as estimates. A larger judge model gives
more reliable results.


TROUBLESHOOTING
---------------

Problem: ModuleNotFoundError: No module named 'numpy'
Fix:     Run: pip install numpy pypdf

Problem: model 'nomic-embed-text' not found (404)
Fix:     Run: ollama pull nomic-embed-text

Problem: Connection refused
Fix:     Start the Ollama app, or run "ollama serve" on Linux.

Problem: Could not find 'document.txt'
Fix:     Put the document in the same folder as the script, or fix DOC_PATH.

Problem: PDF gives no text
Fix:     The PDF is probably a scan of images, which needs OCR first.

Problem: PowerShell says the script is not recognized
Fix:     Type "python rag_chatbot.py", not just the file name.


NOTES
-----

- Vectors are held in memory, so the document is re-embedded every time the
  script starts. For very large documents, consider saving the vectors to
  disk or using a vector database such as ChromaDB or FAISS.

- Use only documents you are allowed to process. Anything confidential
  should be handled inside an approved, validated environment.
