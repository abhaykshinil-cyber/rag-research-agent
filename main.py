"""
main.py — Entry point for the RAG Research Agent.

Usage
-----
    # Interactive mode (default)
    python main.py

    # Single query via CLI flag
    python main.py --query "What is multi-head attention?"

    # Force rebuild the vector store even if it already exists
    python main.py --rebuild

Environment
-----------
    Copy .env.example → .env and set:
        GEMINI_API_KEY
        TAVILY_API_KEY
        HF_TOKEN  (optional — for authenticated HuggingFace Hub access)
"""

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

# Allow running from the project root without installing the package
sys.path.insert(0, str(Path(__file__).parent / "src"))

from rag_research_agent.config import Config
from rag_research_agent.embeddings import get_embeddings
from rag_research_agent.vector_store import build_vector_store
from rag_research_agent.tools import make_pdf_retriever_tool, get_web_search_tool
from rag_research_agent.agent import build_agent, run_query


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RAG Research Agent — paper Q&A + live web search"
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Run a single query and exit (omit for interactive mode).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force re-index the PDF even if a vector store already exists.",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    # ── Config & validation ───────────────────────────────────────────────────
    cfg = Config()
    cfg.validate()

    # ── Build pipeline components ─────────────────────────────────────────────
    print("[Setup] Loading embedding model …")
    embeddings = get_embeddings(cfg)

    print("[Setup] Building / loading vector store …")
    vector_store = build_vector_store(cfg, embeddings, force_rebuild=args.rebuild)

    pdf_tool = make_pdf_retriever_tool(vector_store, cfg)
    web_tool = get_web_search_tool(cfg)

    print("[Setup] Initialising agent …")
    executor = build_agent(cfg, tools=[pdf_tool, web_tool])

    # ── Run ───────────────────────────────────────────────────────────────────
    if args.query:
        answer = run_query(executor, args.query)
        print("\n" + "=" * 60)
        print("Answer:")
        print(answer)
    else:
        print("\nRAG Research Agent — type 'exit' to quit.\n")
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break
            if user_input.lower() in {"exit", "quit", "q"}:
                print("Goodbye!")
                break
            if not user_input:
                continue
            answer = run_query(executor, user_input)
            print(f"\nAgent: {answer}\n")


if __name__ == "__main__":
    main()
