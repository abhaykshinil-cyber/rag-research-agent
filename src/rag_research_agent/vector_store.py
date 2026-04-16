"""
vector_store.py — PDF ingestion pipeline and ChromaDB vector store management.

Responsibilities
----------------
1. Download (or load from disk) the target PDF.
2. Split it into overlapping text chunks.
3. Embed and persist chunks in a local Chroma collection.
4. Return the populated VectorStore for use by the retrieval tool.
"""

import os
from pathlib import Path
from typing import Optional

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.embeddings import Embeddings

from .config import Config


def build_vector_store(
    cfg: Config,
    embeddings: Embeddings,
    force_rebuild: bool = False,
) -> Chroma:
    """
    Build (or reload) a Chroma vector store from the configured PDF.

    If the persist directory already exists and *force_rebuild* is False,
    the existing store is reloaded — avoiding redundant downloads and
    re-embedding on subsequent runs.

    Args:
        cfg:           Populated Config dataclass.
        embeddings:    Embedding function (e.g. HuggingFaceEmbeddings).
        force_rebuild: When True, delete and recreate the store from scratch.

    Returns:
        Populated Chroma VectorStore instance.
    """
    persist_path = Path(cfg.chroma_persist_dir)

    # Reuse existing store if available
    if persist_path.exists() and not force_rebuild:
        print(f"[VectorStore] Loading existing store from '{persist_path}'")
        return Chroma(
            collection_name=cfg.chroma_collection,
            embedding_function=embeddings,
            persist_directory=str(persist_path),
        )

    # ── Load and split the PDF ────────────────────────────────────────────────
    print(f"[VectorStore] Downloading / loading PDF: {cfg.pdf_url}")
    loader = PyPDFLoader(cfg.pdf_url)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )
    splits = splitter.split_documents(docs)
    print(f"[VectorStore] Split into {len(splits)} chunks.")

    # ── Embed and persist ─────────────────────────────────────────────────────
    vector_store = Chroma(
        collection_name=cfg.chroma_collection,
        embedding_function=embeddings,
        persist_directory=str(persist_path),
    )
    ids = vector_store.add_documents(splits)
    print(f"[VectorStore] Indexed {len(ids)} document chunks.")

    return vector_store
