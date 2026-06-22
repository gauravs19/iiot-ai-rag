# IIoT AI · RAG for Predictive Maintenance

The **GenAI layer** that sits on top of the
[`iiot-predictive-maintenance`](https://github.com/gauravs19/iiot-predictive-maintenance)
ML project. Where the ML repo *detects* problems (failures, anomalies), this repo uses
**RAG** to *explain and act* on them — answering maintenance questions and proposing
work-orders grounded in real documents and past incidents.

> **RAG = Retrieval-Augmented Generation:** let a Large Language Model (LLM) answer using
> *retrieved real documents*, instead of from memory — so answers stay grounded, citable,
> and don't hallucinate.

The notebook is written for **beginners**: every concept, abbreviation, library, and chart
is explained, with a glossary at the end. It teaches RAG once, then builds **both** RAG
patterns on the same engine.

## ▶ Open in Colab
| Notebook | What it teaches | |
|---|---|---|
| **[`rag_for_predictive_maintenance.ipynb`](notebooks/rag_for_predictive_maintenance.ipynb)** | RAG from zero → **Pattern A** (document RAG over manuals/FMEA/work-orders) → **Pattern B** (case-based RAG over sensor signatures) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gauravs19/iiot-ai-rag/blob/main/notebooks/rag_for_predictive_maintenance.ipynb) |

`Runtime → Run all`. The first cell clones the repo and installs dependencies.

## Runs free, no setup
- **Vector search is built from scratch** (NumPy cosine similarity) so you can see how a
  vector database actually works — with Chroma & Supabase/pgvector shown as optional
  production upgrades.
- **Embeddings** use a small local model (`sentence-transformers`), with an automatic
  **TF-IDF** fallback if the model can't load.
- **The LLM is key-optional**: without an `ANTHROPIC_API_KEY` you get a clear *templated*
  answer from the retrieved text; add a key for a fluent Claude-written response.

## The two RAG patterns (both in the one notebook)
| Pattern | "Documents" are… | Query is… |
|---|---|---|
| **A · Document RAG** | text passages → embeddings | a typed question |
| **B · Case-based RAG** | past incidents → sensor signatures | the current sensor reading |

Same retrieval engine (cosine similarity in a vector store) — only the vectors differ,
which is exactly why they live in one notebook.

## Project layout
```
iiot-ai-rag/
├── notebooks/                 # 1 beginner notebook (both RAG patterns), Colab-ready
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
