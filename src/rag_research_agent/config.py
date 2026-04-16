"""
config.py — Centralised configuration for the RAG Research Agent.

All values are read from environment variables so that no secrets are
hard-coded in source.  Copy .env.example → .env and fill in your keys
before running.
"""

import os
from dataclasses import dataclass, field


@dataclass
class Config:
    # ── LLM ──────────────────────────────────────────────────────────────────
    gemini_api_key: str = field(
        default_factory=lambda: os.environ.get("GEMINI_API_KEY", "")
    )
    llm_model: str = field(
        default_factory=lambda: os.environ.get("LLM_MODEL", "google_genai:gemini-2.5-flash")
    )

    # ── Tavily (web search) ───────────────────────────────────────────────────
    tavily_api_key: str = field(
        default_factory=lambda: os.environ.get("TAVILY_API_KEY", "")
    )
    tavily_max_results: int = 3
    tavily_search_depth: str = "advanced"

    # ── HuggingFace embeddings ────────────────────────────────────────────────
    hf_token: str = field(
        default_factory=lambda: os.environ.get("HF_TOKEN", "")
    )
    embedding_model: str = "sentence-transformers/all-mpnet-base-v2"

    # ── ChromaDB ──────────────────────────────────────────────────────────────
    chroma_collection: str = "research_docs"
    chroma_persist_dir: str = "./chroma_langchain_db"

    # ── PDF ingestion ─────────────────────────────────────────────────────────
    pdf_url: str = (
        "https://arxiv.org/pdf/1706.03762"  # "Attention Is All You Need"
    )
    chunk_size: int = 1000
    chunk_overlap: int = 200
    retrieval_k: int = 2

    def validate(self) -> None:
        """Raise ValueError for any required-but-missing keys."""
        missing = []
        if not self.gemini_api_key:
            missing.append("GEMINI_API_KEY")
        if not self.tavily_api_key:
            missing.append("TAVILY_API_KEY")
        if missing:
            raise ValueError(
                f"Missing required environment variables: {', '.join(missing)}\n"
                "Copy .env.example → .env and fill in the values."
            )
