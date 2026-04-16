# RAG Research Agent

A conversational research assistant built with LangChain that combines **Retrieval-Augmented Generation (RAG)** over a local PDF corpus with **live web search** via Tavily. Ask it anything about the *Attention Is All You Need* paper — or any recent AI topic — and it intelligently routes between the two sources.

---

## Architecture

```
PDF (arxiv) ──► PyPDFLoader ──► RecursiveTextSplitter ──► HuggingFace Embeddings
                                                                      │
                                                                 ChromaDB (local)
                                                                      │
User Query ──► ReAct Agent (Gemini 2.5 Flash)
                    ├── retrieve_from_pdf  ──► ChromaDB similarity search
                    └── TavilySearch       ──► live web results
                                │
                           Final Answer
```

The agent decides per-query whether to search the paper, the web, or both.

---

## Project Structure

```
rag_research_agent/
├── main.py                          # Entry point — interactive or single-query mode
├── requirements.txt
├── .env.example
└── src/rag_research_agent/
    ├── config.py                    # All settings via environment variables
    ├── embeddings.py                # HuggingFace embedding model loader
    ├── vector_store.py              # PDF ingestion + ChromaDB persistence
    ├── tools.py                     # retrieve_from_pdf tool + TavilySearch factory
    └── agent.py                     # ReAct agent construction and query runner
```

---

## Modules

| File | Responsibility |
|---|---|
| `config.py` | Dataclass holding all env-var-sourced settings; validates required keys at startup |
| `embeddings.py` | Loads `sentence-transformers/all-mpnet-base-v2` locally (no paid embedding API needed) |
| `vector_store.py` | Downloads the PDF, splits into chunks, embeds and persists in ChromaDB; reuses existing store on subsequent runs |
| `tools.py` | Defines the `retrieve_from_pdf` LangChain tool and builds the `TavilySearch` tool |
| `agent.py` | Builds a `create_react_agent + AgentExecutor` powered by Gemini 2.5 Flash |
| `main.py` | CLI entry point; supports `--query` for one-shot mode and `--rebuild` to force re-index |

---

## Setup

```bash
# 1. Clone and enter the project
git clone https://github.com/abhaykshinil-cyber/rag-research-agent.git
cd rag-research-agent

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env and fill in your API keys
```

---

## Required API Keys

| Variable | Description | Get it from |
|---|---|---|
| `GEMINI_API_KEY` | Google Gemini LLM | https://aistudio.google.com/app/apikey |
| `TAVILY_API_KEY` | Web search | https://tavily.com |
| `HF_TOKEN` *(optional)* | HuggingFace Hub auth (higher rate limits) | https://huggingface.co/settings/tokens |

---

## Usage

```bash
# Interactive chat mode
python main.py

# Single query and exit
python main.py --query "What is multi-head attention?"

# Force re-index the PDF (e.g. after changing PDF_URL in .env)
python main.py --rebuild
```

### Sample Interaction

```
You: Compare the attention mechanism from the paper with Flash Attention

Agent: [Thought] I should first retrieve the paper's description of attention,
       then search the web for Flash Attention details...
       [Action] retrieve_from_pdf ...
       [Action] TavilySearch ...

Agent: The original Transformer uses scaled dot-product attention with O(n²)
       memory complexity. Flash Attention (Dao et al. 2022) achieves the same
       result in O(n) GPU memory by tiling the computation...
```

---

## Expected Output

- First run: downloads the PDF, embeds ~50–80 chunks into ChromaDB (`./chroma_langchain_db/`), then answers the query.
- Subsequent runs: reuses the existing ChromaDB store (fast startup).
- Answers cite the paper page source and/or web URLs depending on which tool was used.

---

## Limitations

- The default PDF is the *Attention Is All You Need* paper. Override with `PDF_URL` in `.env`.
- First run requires internet access to download the PDF and the embedding model (~440 MB).
- Unsloth / GPU not required — runs on CPU.
- ChromaDB is local; no cloud vector DB needed.
