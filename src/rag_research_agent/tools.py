"""
tools.py — LangChain tools exposed to the research agent.

Tools
-----
retrieve_from_pdf  — Semantic search over the indexed PDF corpus.
get_web_search_tool — Factory that returns a configured TavilySearch tool.
"""

from langchain.tools import tool
from langchain_tavily import TavilySearch
from langchain_chroma import Chroma

from .config import Config


def make_pdf_retriever_tool(vector_store: Chroma, cfg: Config):
    """
    Create and return the `retrieve_from_pdf` LangChain tool.

    The tool is a closure over the given *vector_store* and *cfg* so it
    can be defined with the @tool decorator while still having access to
    runtime dependencies.

    Args:
        vector_store: Populated Chroma VectorStore.
        cfg:          Populated Config dataclass.

    Returns:
        A LangChain tool callable with signature (query: str) -> str.
    """

    @tool
    def retrieve_from_pdf(query: str) -> str:
        """
        Retrieve relevant passages from the indexed research paper PDF.

        Use this tool for questions about the paper's content — architecture
        details, equations, experimental results, and so on.

        Args:
            query: Natural-language question or search phrase.

        Returns:
            Concatenated source metadata and page content for the top-k hits.
        """
        retrieved_docs = vector_store.similarity_search(query, k=cfg.retrieval_k)
        if not retrieved_docs:
            return "No relevant content found in the PDF for this query."

        parts = []
        for doc in retrieved_docs:
            parts.append(f"Source: {doc.metadata}")
            parts.append(f"Content: {doc.page_content}\n")
        return "\n".join(parts)

    return retrieve_from_pdf


def get_web_search_tool(cfg: Config) -> TavilySearch:
    """
    Build a TavilySearch tool with the configured parameters.

    Args:
        cfg: Populated Config dataclass.

    Returns:
        TavilySearch instance ready to be passed to the agent.
    """
    return TavilySearch(
        max_results=cfg.tavily_max_results,
        search_depth=cfg.tavily_search_depth,
        tavily_api_key=cfg.tavily_api_key,
    )
