# RAG Lab — Ollama & LangChain

Local Retrieval-Augmented Generation (RAG) application built with **Ollama**, **LangChain**, **Chroma**, **FastAPI**, and **Streamlit**.

## Prerequisites

1. **Ollama** installed and running (`ollama serve` or the Ollama desktop app):
   ```powershell
   ollama pull qwen3-embedding:0.6b
   ollama pull qwen3.5:2b
   ollama list
   ```
2. **Python 3.12+** with `pip` and a virtual environment.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Running the App

1. **Start the FastAPI backend** (Terminal 1):
   ```powershell
   python -m uvicorn app:app --host 127.0.0.1 --port 8000
   ```
   API docs are available at `http://127.0.0.1:8000/docs`.

2. **Start the Streamlit frontend** (Terminal 2, same `.venv`):
   ```powershell
   python -m streamlit run ui_streamlit.py --server.address 127.0.0.1
   ```

## Chunking Verification

```powershell
python -c "from ingest import chunks; print([len(c.split()) for c in chunks('x '*300)])"
```

## Datasets

- **Walkthrough**: *Attention Is All You Need* (Vaswani et al., 2017) — https://arxiv.org/pdf/1706.03762
- **Alternatives**: IPCC AR6 Synthesis Report, NIST AI RMF 1.0, HTTP RFC 9111 / RFC 9110, BERT (Devlin et al., 2018)
