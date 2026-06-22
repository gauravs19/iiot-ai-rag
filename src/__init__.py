"""iiot-ai-rag: the GenAI / RAG layer on top of the predictive-maintenance ML core.

Submodules are imported explicitly by the caller (e.g. ``from src import rag``) so
heavy/optional dependencies (sentence-transformers, anthropic) load only when used.
"""
