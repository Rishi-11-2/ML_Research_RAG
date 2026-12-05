import os
import requests
import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from RAG import (
    EMBEDDING_MODEL,
    LLM_MODEL_NAME,
    call_vector_db,
    classify_query_intent,
    cross_encoder_rerank,
    expand_neighbor_chunks,
    format_document_title,
    llm_call,
    plan_search_queries,
    retrieve_multi_query,
    verify_and_format_citations,
)
from context_manager import ContextManager

load_dotenv()

INGESTION_SERVICE_URL = os.getenv(
    "INGESTION_SERVICE_URL", "https://ingestion-service-zlt7.onrender.com"
)

st.set_page_config(page_title="Machine Learning Chatbot", layout="centered")


def trigger_remote_ingestion(query: str, timeout: float = 10.0) -> tuple[bool, str]:
    """Send ingestion request to the remote ingestion service and verify response status."""
    url = INGESTION_SERVICE_URL.rstrip("/") + "/enqueue"
    try:
        response = requests.post(url, json={"query": query}, timeout=timeout)
        response.raise_for_status()
        return True, f"Ingestion queued for: {query}"
    except Exception as exc:
        print(f"[WARN] trigger_remote_ingestion failed: {exc}", flush=True)
        return False, f"Ingestion request failed: {exc}"


def convert_latex_delimiters(text: str) -> str:
    """Convert OpenAI-style LaTeX delimiters to Streamlit-compatible Markdown."""
    if not isinstance(text, str):
        return text

    text = text.replace(r"\[", "$$").replace(r"\]", "$$")
    text = text.replace(r"\(", "$").replace(r"\)", "$")
    return text


def render_source_cards(sources: list) -> None:
    """Render an expandable drawer showing retrieved paper excerpts and metadata."""
    if not sources:
        return
    with st.expander(f"Retrieved Passages ({len(sources)})", expanded=False):
        for idx, doc in enumerate(sources, start=1):
            meta = doc.get("metadata") or {}
            raw_source = doc.get("source") or meta.get("filename") or "unknown"
            readable_title = format_document_title(raw_source)
            headings = meta.get("headings")
            pages = meta.get("pages")
            score = doc.get("score")

            header = f"**[{idx}] {readable_title}**"
            details = [f"`{raw_source}`"]
            if headings:
                details.append(f"Section: *{headings}*")
            if pages is not None and str(pages).strip():
                details.append(f"p. {pages}")
            if isinstance(score, (int, float)):
                details.append(f"rerank score: `{score:.3f}`")

            st.markdown(f"{header}\n\n{' · '.join(details)}")
            snippet = str(doc.get("text") or "").strip()
            if len(snippet) > 600:
                snippet = snippet[:600].rstrip() + "..."
            st.caption(snippet)
            if idx < len(sources):
                st.divider()


@st.cache_resource
def get_llm_model():
    """Cache the LLM model instance."""
    return ChatOpenAI(
        model=LLM_MODEL_NAME,
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1",
    )


@st.cache_resource
def get_context_manager(_llm_model):
    """Cache the ContextManager instance."""
    return ContextManager(
        call_vector_db=call_vector_db,
        llm_call=llm_call,
        rerank_fn=cross_encoder_rerank,
        multi_query_fn=retrieve_multi_query,
        plan_queries_fn=plan_search_queries,
        classify_intent_fn=classify_query_intent,
        expand_neighbors_fn=expand_neighbor_chunks,
        llm_model=_llm_model,
    )


llm_model = get_llm_model()
cm = get_context_manager(llm_model)


def local_css(file_name: str) -> None:
    with open(file_name, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


local_css("style.css")

st.title("Machine Learning Chatbot 💬")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = cm.start_new_thread()
    print(f"New thread created: {st.session_state.thread_id}")


# --- Sidebar Controls ---
with st.sidebar:
    st.header("Retrieval Controls")
    paper_filter_input = st.text_input(
        "Filter by paper title / filename (optional)",
        placeholder="e.g. U-Net or CARMA",
    )
    enable_multi_query = st.checkbox(
        "Multi-query + HyDE planning",
        value=True,
        help="Decompose complex questions and add a hypothetical excerpt for higher recall.",
    )
    enable_neighbor_expansion = st.checkbox(
        "Expand adjacent subchunks",
        value=True,
        help="Include neighboring chunks from the same paper section for fuller context.",
    )
    if st.button("New Conversation"):
        st.session_state.messages = []
        st.session_state.thread_id = cm.start_new_thread()
        st.rerun()

    st.divider()
    st.header("File Ingestion")
    st.markdown("Enter the filename or ArXiv query you want to ingest.")
    filename_input = st.text_input("Filename", placeholder="example.pdf")

    if st.button("Ingest File"):
        if filename_input.strip():
            with st.spinner(f"Triggering ingestion for {filename_input}..."):
                ok, detail = trigger_remote_ingestion(filename_input.strip())
            if ok:
                st.success(detail)
                st.caption(
                    f"Note: the ingestion service must write `{EMBEDDING_MODEL}` vectors "
                    "to the active collection for new documents to be searchable."
                )
            else:
                st.error(detail)
        else:
            st.warning("Please enter a valid filename.")


# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            render_source_cards(message["sources"])


# Accept user input
if query := st.chat_input("Enter your query"):
    if not query.strip():
        st.error("Please enter a non-empty query.")
    else:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        active_filter = (
            {"filename_contains": paper_filter_input.strip()}
            if paper_filter_input.strip()
            else None
        )

        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            retrieved_docs = []
            stream_failed = False

            with st.spinner("Thinking..."):
                try:
                    full_response = message_placeholder.write_stream(
                        cm.stream_user_message(
                            query,
                            thread_id=st.session_state.thread_id,
                            filter_meta=active_filter,
                            enable_multi_query=enable_multi_query,
                            enable_neighbor_expansion=enable_neighbor_expansion,
                        )
                    ) or ""
                    retrieved_docs = cm.get_last_context(st.session_state.thread_id)
                except Exception as exc:
                    stream_failed = True
                    st.error(f"An error occurred: {exc}")
                    full_response = "Sorry, I ran into an error."

            verified_response = verify_and_format_citations(
                full_response, retrieved_docs
            )
            full_response_converted = convert_latex_delimiters(verified_response)

            if stream_failed or full_response_converted != full_response:
                message_placeholder.markdown(full_response_converted)

            render_source_cards(retrieved_docs)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": full_response_converted,
                "sources": retrieved_docs,
            }
        )
