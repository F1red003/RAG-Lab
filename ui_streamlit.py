from __future__ import annotations

import os
import requests
import streamlit as st

API_BASE = os.environ.get("RAG_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="RAG Lab — Ollama & LangChain",
    page_icon=":material/menu_book:",
    layout="wide",
)

st.title("RAG Lab — Ollama & LangChain")
st.caption("Local PDF question answering with evidence inspection and source citations.")


def fetch_status() -> dict | None:
    try:
        resp = requests.get(f"{API_BASE}/status", timeout=5)
        if resp.ok:
            return resp.json()
    except requests.RequestException:
        return None
    return None


with st.sidebar:
    st.header("Document index")
    uploaded_pdf = st.file_uploader(
        "Choose a local PDF",
        type=["pdf"],
        help="Upload a PDF with selectable text (max 25 MiB, 500 pages).",
    )
    index_clicked = st.button(
        "Index PDF",
        icon=":material/upload_file:",
        type="primary",
        width="stretch",
        disabled=uploaded_pdf is None,
    )

    if index_clicked and uploaded_pdf is not None:
        with st.spinner("Extracting pages and indexing embeddings..."):
            try:
                files = {
                    "file": (
                        uploaded_pdf.name,
                        uploaded_pdf.getvalue(),
                        "application/pdf",
                    )
                }
                resp = requests.post(f"{API_BASE}/index", files=files, timeout=300)
                if resp.ok:
                    data = resp.json()
                    st.success(
                        f"Indexed {data['filename']} "
                        f"({data['pages']} pages, {data['passages']} passages)",
                        icon=":material/check_circle:",
                    )
                else:
                    detail = resp.json().get("detail", resp.text)
                    st.error(f"Indexing failed ({resp.status_code}): {detail}")
            except requests.RequestException as exc:
                st.error(f"Could not reach FastAPI backend at {API_BASE}: {exc}")

    status_info = fetch_status()
    st.divider()
    st.subheader("Active source")
    if status_info is None:
        st.warning(
            f"Backend not reachable at {API_BASE}. Start FastAPI with uvicorn first.",
            icon=":material/warning:",
        )
    elif status_info.get("indexed"):
        st.markdown(f"**File:** `{status_info['filename']}`")
        st.markdown(
            f"**Pages:** {status_info['pages']} · **Passages:** {status_info['passages']}"
        )
        st.caption(
            f"Embed: `{status_info['embed_model']}` · Chat: `{status_info['chat_model']}`"
        )
    else:
        st.info("No PDF indexed yet. Upload a PDF and click Index PDF.")


# ---------------------------------------------------------------------------
# Query form
# ---------------------------------------------------------------------------

with st.container(border=True):
    question = st.text_area(
        "Question",
        placeholder="Why does the Transformer decoder mask future positions?",
        height=90,
    )

    col1, col2, col3 = st.columns([2, 2, 1], vertical_alignment="bottom")
    with col1:
        action_mode = st.segmented_control(
            "Query action",
            options=["Passages only", "Answer with sources"],
            default="Answer with sources",
        )
    with col2:
        retrieval_mode = st.segmented_control(
            "Retrieval mode",
            options=["dense", "hybrid"],
            default="dense",
        )
    with col3:
        k = st.number_input("Passages (k)", min_value=1, max_value=20, value=4, step=1)

    bonus_col1, bonus_col2, run_col = st.columns([2, 2, 1], vertical_alignment="bottom")
    with bonus_col1:
        use_mmr = st.checkbox(
            "Enable MMR diversity reranking (bonus)",
            value=False,
            disabled=(retrieval_mode != "hybrid"),
        )
    with bonus_col2:
        mmr_weight = st.slider(
            "MMR relevance weight",
            min_value=0.0,
            max_value=1.0,
            value=0.70,
            step=0.05,
            disabled=(retrieval_mode != "hybrid" or not use_mmr),
        )
    with run_col:
        run_clicked = st.button(
            "Run",
            icon=":material/play_arrow:",
            type="primary",
            width="stretch",
        )


if run_clicked:
    if not question.strip():
        st.warning("Enter a question before running.")
    else:
        endpoint = "/retrieve" if action_mode == "Passages only" else "/ask"
        payload = {
            "question": question.strip(),
            "mode": retrieval_mode or "dense",
            "mmr": bool(use_mmr and retrieval_mode == "hybrid"),
            "weight": float(mmr_weight),
            "k": int(k),
        }
        with st.spinner("Running retrieval and generation..."):
            try:
                resp = requests.post(f"{API_BASE}{endpoint}", json=payload, timeout=300)
                if not resp.ok:
                    detail = resp.json().get("detail", resp.text)
                    st.error(f"Request failed ({resp.status_code}): {detail}")
                else:
                    st.session_state["last_result"] = resp.json()
                    st.session_state["last_endpoint"] = endpoint
            except requests.RequestException as exc:
                st.error(f"Could not reach FastAPI backend at {API_BASE}: {exc}")

result = st.session_state.get("last_result")
if result:
    if st.session_state.get("last_endpoint") == "/ask" and "answer" in result:
        st.subheader("Answer")
        with st.container(border=True):
            st.markdown(result["answer"])

    passages = result.get("passages", [])
    distinct_pages = len({(p["filename"], p["page"]) for p in passages})

    st.subheader(f"Retrieved passages ({len(passages)})")
    st.caption(
        f"Mode: `{result.get('mode')}` · MMR: `{result.get('mmr')}` · "
        f"Weight: `{result.get('weight')}` · Distinct file/page pairs: `{distinct_pages}` · "
        f"Candidate IDs: `{result.get('candidate_ids', [])}`"
    )

    for p in passages:
        with st.container(border=True):
            st.markdown(
                f"**Citation `[{p['id']}]`** · `{p['filename']}` · "
                f"**Page {p['page']}** · Base rank: `{p['base_rank']}` · "
                f"Score: `{p['score']}`"
            )
            st.write(p["excerpt"])
