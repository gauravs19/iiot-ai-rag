# IIoT AI · RAG for Predictive Maintenance

The **GenAI layer** that sits on top of the
[`iiot-predictive-maintenance`](https://github.com/gauravs19/iiot-predictive-maintenance)
ML project. Where the ML repo *detects* problems (failures, anomalies), this repo uses
**RAG** to *explain and act* on them — answering maintenance questions and proposing
work-orders grounded in real documents and past incidents.

> **RAG = Retrieval-Augmented Generation:** let a Large Language Model (LLM) answer using
> *retrieved real documents*, instead of from memory — so answers stay grounded, citable,
> and don't hallucinate.

Both notebooks are written for **beginners**: every concept, abbreviation, library, and
chart is explained, and each ends with a glossary.

## ▶ Open in Colab
| Notebook | What it teaches | |
|---|---|---|
| **[`document_rag.ipynb`](notebooks/document_rag.ipynb)** | RAG over maintenance manuals / FMEA / work-orders → grounded answers | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gauravs19/iiot-ai-rag/blob/main/notebooks/document_rag.ipynb) |
| **[`case_based_rag.ipynb`](notebooks/case_based_rag.ipynb)** | Find similar *past incidents* by their sensor signature (vectors that aren't text) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gauravs19/iiot-ai-rag/blob/main/notebooks/case_based_rag.ipynb) |

`Runtime → Run all`. The first cell clones the repo and installs dependencies.

## Runs free, no setup
- **Vector search is built from scratch** (NumPy cosine similarity) so you can see how a
  vector database actually works — with Chroma & Supabase/pgvector shown as optional
  production upgrades.
- **Embeddings** use a small local model (`sentence-transformers`), with an automatic
  **TF-IDF** fallback if the model can't load.
- **The LLM is key-optional**: without an `ANTHROPIC_API_KEY` you get a clear *templated*
  answer from the retrieved text; add a key for a fluent Claude-written response.

## The two RAG patterns
| Pattern | Notebook | "Documents" are… | Query is… |
|---|---|---|---|
| **A · Document RAG** | `document_rag` | text passages → embeddings | a typed question |
| **B · Case-based RAG** | `case_based_rag` | past incidents → sensor signatures | the current sensor reading |

Same retrieval engine (cosine similarity in a vector store) — only the vectors differ.

## Project layout
```
iiot-ai-rag/
├── notebooks/                 # 2 beginner notebooks, Colab-ready
├── src/
│   ├── knowledge_base.py      # synthetic manuals/FMEA/work-orders + incident DB
│   ├── embeddings.py          # text → vectors (sentence-transformers / TF-IDF)
│   ├── vectorstore.py         # from-scratch vector DB (+ Chroma/Supabase snippets)
│   ├── llm.py                 # Claude wrapper (key-optional, templated fallback)
│   └── rag.py                 # the retrieve → augment → generate pipeline
├── data/knowledge_base/       # generated documents
├── requirements.txt
└── README.md
```

## How it connects to the ML project
The anomaly-detection **autoencoder** in `iiot-predictive-maintenance` compresses a
machine's sensor window into a compact **vector signature**. In production, *that* vector
is what Pattern B retrieves against — so the ML core feeds the vectors this project
searches. Clean boundary: **ML detects → AI explains & recommends.**

## License & data
Code: MIT. All documents and incidents here are **synthetic** (hand-written), created for
demonstration.
