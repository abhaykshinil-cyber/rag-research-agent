"""
embeddings.py — HuggingFace embedding model initialisation.

Uses the free, locally-run `sentence-transformers/all-mpnet-base-v2` model
so no paid embedding API is required.
"""

import os
from langchain_huggingface import HuggingFaceEmbeddings
from .config import Config


def get_embeddings(cfg: Config) -> HuggingFaceEmbeddings:
    """
    Return a HuggingFaceEmbeddings instance.

    If HF_TOKEN is set it is forwarded as an env var so that the
    HuggingFace Hub client uses it for authenticated requests (higher
    rate limits, private models).

    Args:
        cfg: Populated Config dataclass.

    Returns:
        HuggingFaceEmbeddings ready to encode text.
    """
    if cfg.hf_token:
        os.environ.setdefault("HF_TOKEN", cfg.hf_token)

    return HuggingFaceEmbeddings(model_name=cfg.embedding_model)
