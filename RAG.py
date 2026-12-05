import json
import os
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from dotenv import load_dotenv
from groq import Groq
from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder, SentenceTransformer

from rag_utils import (
    compute_sparse_vector,
    filter_reference_chunks,
    format_document_title,
    is_reference_chunk,
    lexical_hybrid_rescore,
    reciprocal_rank_fusion,
    verify_and_format_citations,
)

load_dotenv()

QDRANT_URL = os.environ.get("QDRANT_URL")
QDRANT_COLLECTION = os.environ.get("QDRANT_COLLECTION", "document_chunks")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")
QDRANT_PREFER_GRPC = os.getenv("QDRANT_PREFER_GRPC", "false").strip().lower() == "true"
QDRANT_DENSE_VECTOR_NAME = os.getenv("QDRANT_DENSE_VECTOR_NAME", "").strip() or None
QDRANT_SPARSE_VECTOR_NAME = os.getenv("QDRANT_SPARSE_VECTOR_NAME", "").strip() or None

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "google/embeddinggemma-2")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "256"))
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
_RERANK_MIN_SCORE_RAW = os.getenv("RERANK_MIN_SCORE", "").strip()
RERANK_MIN_SCORE: Optional[float] = (
    float(_RERANK_MIN_SCORE_RAW) if _RERANK_MIN_SCORE_RAW else None
)
LLM_MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

RETRIEVER_BACKEND = os.getenv("RETRIEVER_BACKEND", "qdrant").strip().lower()
EG2_COLLECTION = os.getenv("QDRANT_COLLECTION_EG2", f"{QDRANT_COLLECTION}_embeddinggemma2")
ACTIVE_COLLECTION = (
    EG2_COLLECTION if EMBEDDING_MODEL == "google/embeddinggemma-2" else QDRANT_COLLECTION
)

_CONVERSATIONAL_PATTERNS = re.compile(
    r"^\s*(?:hi|hello|hey|thanks|thank you|thx|ok|okay|got it|cool|great|awesome|bye|goodbye)[!.\s]*$",
    re.IGNORECASE,
)
_HISTORY_ONLY_PATTERNS = re.compile(
    r"^\s*(?:can you\s+)?(?:summarize|shorten|simplify|reformat|translate|explain\s+(?:that|it)\s+(?:again|simpler)|bullet\s+points?)\b",
    re.IGNORECASE,
)

client = None
embedder = None
hypencoder_retriever = None

if RETRIEVER_BACKEND == "qdrant":
    if not QDRANT_URL:
        raise RuntimeError("QDRANT_URL must be set before starting the RAG application")
    client = QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY.strip() if QDRANT_API_KEY else None,
        prefer_grpc=QDRANT_PREFER_GRPC,
    )
    embedder = SentenceTransformer(
        EMBEDDING_MODEL,
        **(
            {
                "config_kwargs": {"vision_config": None, "audio_config": None},
                "truncate_dim": EMBEDDING_DIM,
            }
            if EMBEDDING_MODEL == "google/embeddinggemma-2"
            else {}
        ),
    )
elif RETRIEVER_BACKEND == "hypencoder_zilliz":
    from pymilvus import MilvusClient
    from hypencoder_retriever import HypencoderZillizGraphRetriever, load_hypencoder

    zilliz_uri = os.getenv("ZILLIZ_URI")
    zilliz_token = os.getenv("ZILLIZ_TOKEN")
    if not zilliz_uri or not zilliz_token:
        raise RuntimeError(
            "ZILLIZ_URI and ZILLIZ_TOKEN are required for the hypencoder_zilliz backend"
        )
    zilliz_collection = os.getenv(
        "ZILLIZ_COLLECTION_HYPENCODER", "document_chunks_hypencoder_zilliz_v2"
    )
    milvus_client = MilvusClient(uri=zilliz_uri, token=zilliz_token)
    hyp_model, hyp_tokenizer = load_hypencoder()
    hypencoder_retriever = HypencoderZillizGraphRetriever(
        client=milvus_client,
        collection_name=zilliz_collection,
        model=hyp_model,
        tokenizer=hyp_tokenizer,
        preload_limit=10_000,
    )
else:
    raise RuntimeError("RETRIEVER_BACKEND must be 'qdrant' or 'hypencoder_zilliz'")

cross_encoder = CrossEncoder(RERANKER_MODEL)
_groq_client: Optional[Groq] = None


def _get_groq_client() -> Groq:
    """Return a cached Groq client instance."""
    global _groq_client
    if _groq_client is None:
        _groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    return _groq_client


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors."""
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


@lru_cache(maxsize=512)
def _cached_query_embedding(query: str) -> np.ndarray:
    if embedder is None:
        raise RuntimeError("Query embeddings are unavailable for the selected retrieval backend")
    if EMBEDDING_MODEL == "google/embeddinggemma-2":
        return embedder.encode(query, prompt_name="SearchQuery", normalize_embeddings=True)
    return embedder.encode(query, normalize_embeddings=True)


def embed_document(text: str, title: str = "none", headings: Optional[str] = None) -> np.ndarray:
    """Embed a document using the same model and task prompt as query-time retrieval."""
    if embedder is None:
        raise RuntimeError("Document embeddings are unavailable for the selected retrieval backend")
    if EMBEDDING_MODEL == "google/embeddinggemma-2":
        formatted_title = format_document_title(title, headings=headings)
        return embedder.encode(
            f"title: {formatted_title} | text: {text}",
            prompt_name="Document",
            normalize_embeddings=True,
        )
    return embedder.encode(text, normalize_embeddings=True)


def _normalize_doc_from_text_or_dict(doc: Any) -> Optional[Dict[str, Any]]:
    if isinstance(doc, str):
        return {"id": None, "text": doc, "score": 0.0, "metadata": {}, "source": None}
    if isinstance(doc, dict) and isinstance(doc.get("text"), str) and doc["text"].strip():
        return doc
    return None


def cross_encoder_rerank(
    query: str,
    docs: List[Any],
    top_k: int = 5,
    min_score: Optional[float] = RERANK_MIN_SCORE,
) -> List[dict]:
    """Rerank retrieved chunks using CrossEncoder with paper/heading context."""
    normalized_docs = [
        d for raw in docs if (d := _normalize_doc_from_text_or_dict(raw)) is not None
    ]
    if not normalized_docs:
        return []

    pairs = []
    for doc in normalized_docs:
        meta = doc.get("metadata") or {}
        source_title = format_document_title(doc.get("source"))
        headings = str(meta.get("headings") or "").strip()
        prefix_parts = [p for p in (source_title if source_title != "none" else "", headings) if p]
        doc_text = (
            f"{' | '.join(prefix_parts)}\n{doc['text']}"
            if prefix_parts
            else doc["text"]
        )
        pairs.append([query, doc_text])

    raw_scores = cross_encoder.predict(pairs)
    scores = raw_scores.tolist() if hasattr(raw_scores, "tolist") else list(raw_scores)

    results = []
    for doc, score in zip(normalized_docs, scores):
        score_val = float(score) if score is not None else None
        if min_score is not None and score_val is not None and score_val < min_score:
            continue
        results.append(
            {
                "id": doc.get("id"),
                "text": doc.get("text"),
                "score": score_val,
                "metadata": doc.get("metadata"),
                "source": doc.get("source"),
            }
        )

    results.sort(
        key=lambda x: x["score"] if x["score"] is not None else -float("inf"),
        reverse=True,
    )
    return results[:top_k]


def _build_qdrant_filter(filter_meta: Optional[Dict[str, Any]]) -> Optional[models.Filter]:
    """Convert a simple dict filter into a Qdrant Filter for exact/any field matches."""
    if not filter_meta:
        return None
    conditions = []
    for key, value in filter_meta.items():
        if value is None or key == "filename_contains":
            continue
        if isinstance(value, (list, tuple, set)):
            values = [v for v in value if v is not None]
            if values:
                conditions.append(
                    models.FieldCondition(key=key, match=models.MatchAny(any=values))
                )
        else:
            conditions.append(
                models.FieldCondition(key=key, match=models.MatchValue(value=value))
            )
    return models.Filter(must=conditions) if conditions else None


def _matches_filter_meta(doc: Dict[str, Any], filter_meta: Optional[Dict[str, Any]]) -> bool:
    if not filter_meta:
        return True
    meta = doc.get("metadata") or {}
    for key, expected in filter_meta.items():
        if expected is None:
            continue
        if key == "filename_contains":
            needle = str(expected).strip().lower()
            haystack = " ".join(
                [
                    str(doc.get("source") or ""),
                    str(meta.get("filename") or ""),
                    format_document_title(doc.get("source")),
                ]
            ).lower()
            if needle and needle not in haystack:
                return False
            continue
        actual = doc.get(key) if key in ("source", "id") else meta.get(key)
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


def _points_to_docs(points_list: Sequence[Any]) -> List[Dict[str, Any]]:
    out = []
    for hit in points_list:
        payload = getattr(hit, "payload", None) or {}
        score = getattr(hit, "score", None)
        text = payload.get("text")
        meta = {
            k: v for k, v in payload.items() if k not in ("text", "source", "_stable_id")
        }
        source = payload.get("source") or payload.get("filename")
        score_f = float(score) if score is not None else 0.0
        pid_str = payload.get("_stable_id") or getattr(hit, "id", None)
        out.append(
            {
                "id": pid_str,
                "source": source,
                "text": text,
                "score": score_f,
                "metadata": meta,
            }
        )
    return out


def _qdrant_search(
    query: str,
    query_vec: np.ndarray,
    limit: int,
    qdrant_filter: Optional[models.Filter],
) -> List[Dict[str, Any]]:
    """Query Qdrant with optional native dense+sparse RRF fusion, falling back to dense."""
    if QDRANT_SPARSE_VECTOR_NAME:
        sparse_indices, sparse_values = compute_sparse_vector(query)
        if sparse_indices:
            try:
                dense_query = query_vec.tolist() if hasattr(query_vec, "tolist") else query_vec
                prefetch = [
                    models.Prefetch(
                        query=dense_query,
                        using=QDRANT_DENSE_VECTOR_NAME,
                        filter=qdrant_filter,
                        limit=limit,
                    ),
                    models.Prefetch(
                        query=models.SparseVector(
                            indices=sparse_indices, values=sparse_values
                        ),
                        using=QDRANT_SPARSE_VECTOR_NAME,
                        filter=qdrant_filter,
                        limit=limit,
                    ),
                ]
                results = client.query_points(
                    collection_name=ACTIVE_COLLECTION,
                    prefetch=prefetch,
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                    limit=limit,
                    with_vectors=False,
                )
                return _points_to_docs(getattr(results, "points", None) or results)
            except Exception as exc:
                print(
                    f"[WARN] Server-side hybrid query failed ({exc}); falling back to dense search",
                    flush=True,
                )

    query_kwargs: Dict[str, Any] = {
        "collection_name": ACTIVE_COLLECTION,
        "query": query_vec,
        "limit": limit,
        "with_vectors": False,
    }
    if QDRANT_DENSE_VECTOR_NAME:
        query_kwargs["using"] = QDRANT_DENSE_VECTOR_NAME
    if qdrant_filter is not None:
        query_kwargs["query_filter"] = qdrant_filter

    results = client.query_points(**query_kwargs)
    return _points_to_docs(getattr(results, "points", None) or results)


def call_vector_db(
    query: str,
    k: int,
    filter_meta: Optional[Dict[str, Any]] = None,
    use_hybrid: bool = True,
    exclude_references: bool = True,
) -> List[dict]:
    """Retrieve candidate chunks using dense/hybrid search, optional metadata filters, and RRF."""
    if hypencoder_retriever is not None:
        docs = hypencoder_retriever.retrieve(query=query, k=k, filter_meta=filter_meta)
        if exclude_references:
            docs = filter_reference_chunks(docs)
        return docs[:k]

    query_vec = _cached_query_embedding(query)
    qdrant_filter = _build_qdrant_filter(filter_meta)
    has_substring_filter = bool(filter_meta and filter_meta.get("filename_contains"))
    fetch_k = min(max(k * 3 if has_substring_filter else (k * 2 if use_hybrid else k), k), 200)

    try:
        docs = _qdrant_search(query, query_vec, fetch_k, qdrant_filter)
    except Exception as exc:
        # Fallback if Qdrant strict mode rejects filtering on an unindexed payload key
        if qdrant_filter is not None:
            print(
                f"[WARN] Qdrant filtered search failed ({exc}); retrying with client-side filter",
                flush=True,
            )
            docs = _qdrant_search(query, query_vec, min(max(k * 4, 150), 250), None)
        else:
            raise

    if filter_meta:
        docs = [doc for doc in docs if _matches_filter_meta(doc, filter_meta)]

    if exclude_references:
        docs = filter_reference_chunks(docs)

    if use_hybrid and docs:
        docs = lexical_hybrid_rescore(query, docs)

    return docs[:k]


def retrieve_multi_query(
    queries: Sequence[str],
    k: int = 50,
    filter_meta: Optional[Dict[str, Any]] = None,
    hyde_query: Optional[str] = None,
    use_hybrid: bool = True,
    exclude_references: bool = True,
) -> List[Dict[str, Any]]:
    """Run retrieval across multiple query variants (+ optional HyDE) and fuse via RRF."""
    cleaned_queries = [q.strip() for q in queries if isinstance(q, str) and q.strip()]
    if not cleaned_queries and hyde_query:
        cleaned_queries = [hyde_query.strip()]
    if not cleaned_queries:
        return []

    if len(cleaned_queries) == 1 and not hyde_query:
        return call_vector_db(
            cleaned_queries[0],
            k=k,
            filter_meta=filter_meta,
            use_hybrid=use_hybrid,
            exclude_references=exclude_references,
        )

    per_query_k = max(k, 30)
    ranked_lists: List[List[Dict[str, Any]]] = []
    weights: List[float] = []

    for idx, q in enumerate(cleaned_queries[:4]):
        docs = call_vector_db(
            q,
            k=per_query_k,
            filter_meta=filter_meta,
            use_hybrid=use_hybrid,
            exclude_references=exclude_references,
        )
        if docs:
            ranked_lists.append(docs)
            weights.append(1.2 if idx == 0 else 0.9)

    if hyde_query and hyde_query.strip() and hypencoder_retriever is None:
        # HyDE works best for dense bi-encoder matching rather than lexical BM25
        hyde_docs = call_vector_db(
            hyde_query.strip(),
            k=per_query_k,
            filter_meta=filter_meta,
            use_hybrid=False,
            exclude_references=exclude_references,
        )
        if hyde_docs:
            ranked_lists.append(hyde_docs)
            weights.append(0.75)

    if not ranked_lists:
        return []
    return reciprocal_rank_fusion(ranked_lists, weights=weights, limit=k)


def _merge_subchunk_texts(chunks: Sequence[Dict[str, Any]]) -> str:
    """Merge ordered adjacent subchunks while trimming minor prefix/suffix overlap."""
    merged = ""
    for chunk in chunks:
        piece = str(chunk.get("text") or "").strip()
        if not piece:
            continue
        if not merged:
            merged = piece
            continue
        if piece in merged:
            continue
        # Detect simple character overlap up to 160 chars
        max_overlap = min(len(merged), len(piece), 160)
        overlap_len = 0
        for length in range(max_overlap, 19, -1):
            if merged.endswith(piece[:length]):
                overlap_len = length
                break
        merged = f"{merged}\n{piece[overlap_len:].lstrip()}".strip() if overlap_len == 0 else f"{merged}{piece[overlap_len:]}"
    return merged


def expand_neighbor_chunks(
    docs: List[Dict[str, Any]],
    window: int = 1,
    max_neighbors_per_doc: int = 4,
) -> List[Dict[str, Any]]:
    """Expand each reranked chunk with adjacent subchunks from the same parent section."""
    if not docs or window <= 0 or client is None or hypencoder_retriever is not None:
        return docs

    expanded_docs: List[Dict[str, Any]] = []
    for doc in docs:
        meta = dict(doc.get("metadata") or {})
        filename = meta.get("filename") or doc.get("source")
        parent_idx = meta.get("parent_chunk_index")
        sub_idx = meta.get("subchunk_index")

        if filename is None or parent_idx is None or sub_idx is None:
            expanded_docs.append(doc)
            continue

        try:
            sub_idx_int = int(sub_idx)
            target_subchunks = list(
                range(max(0, sub_idx_int - window), sub_idx_int + window + 1)
            )
            neighbor_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="filename", match=models.MatchValue(value=filename)
                    ),
                    models.FieldCondition(
                        key="parent_chunk_index",
                        match=models.MatchValue(value=parent_idx),
                    ),
                    models.FieldCondition(
                        key="subchunk_index",
                        match=models.MatchAny(any=target_subchunks),
                    ),
                ]
            )
            points, _ = client.scroll(
                collection_name=ACTIVE_COLLECTION,
                scroll_filter=neighbor_filter,
                limit=max_neighbors_per_doc + 1,
                with_payload=True,
                with_vectors=False,
            )
            neighbor_docs = _points_to_docs(points)
            if not neighbor_docs:
                expanded_docs.append(doc)
                continue

            neighbor_docs.sort(
                key=lambda item: int((item.get("metadata") or {}).get("subchunk_index") or 0)
            )
            merged_text = _merge_subchunk_texts(neighbor_docs)
            if merged_text:
                updated = dict(doc)
                updated["text"] = merged_text
                meta["expanded_subchunks"] = [
                    (n.get("metadata") or {}).get("subchunk_index") for n in neighbor_docs
                ]
                updated["metadata"] = meta
                expanded_docs.append(updated)
            else:
                expanded_docs.append(doc)
        except Exception:
            # Missing payload index or transient error: keep original chunk gracefully
            expanded_docs.append(doc)

    return expanded_docs


def classify_query_intent(user_query: str, conversation_history: str = "") -> str:
    """Classify whether a query needs document retrieval ('retrieve') or can answer directly ('direct')."""
    text = (user_query or "").strip()
    if not text:
        return "direct"
    if _CONVERSATIONAL_PATTERNS.match(text):
        return "direct"
    if conversation_history.strip() and _HISTORY_ONLY_PATTERNS.match(text):
        return "direct"
    return "retrieve"


def llm_call(user_query: str, conversation_history: str) -> str:
    """Rewrite a follow-up query into a standalone search query based on conversation history."""
    groq_client = _get_groq_client()
    prompt = f"User Query: {user_query}\nConversation History: {conversation_history}"
    messages = [
        {
            "role": "system",
            "content": (
                "You are a query rewriting engine. Your job is to REWRITE the user's last query "
                "to be fully standalone based on the conversation history.\n"
                "The output query should be optimized for retrieving relevant context from an ML research paper vector database.\n"
                "- Resolve pronouns (it, they, that) to specific entities.\n"
                "- DO NOT answer the question.\n"
                "- Include compact relevant context from prior turns if needed.\n"
                "- Do not say 'BASED ON THE CONVERSATION HISTORY'.\n"
                "- Output ONLY the rewritten query text. No explanations."
            ),
        },
        {"role": "user", "content": prompt},
    ]
    resp = groq_client.chat.completions.create(
        model=LLM_MODEL_NAME,
        messages=messages,
        temperature=0.0,
    )
    return (resp.choices[0].message.content or user_query).strip()


def plan_search_queries(
    user_query: str,
    conversation_history: str = "",
) -> Dict[str, Any]:
    """Generate a standalone query, optional multi-query decompositions, HyDE snippet, and paper filter."""
    clean_query = (user_query or "").strip()
    fallback = {
        "standalone_query": clean_query,
        "sub_queries": [clean_query] if clean_query else [],
        "hyde_query": None,
        "filter_meta": None,
    }
    if not clean_query or not os.getenv("GROQ_API_KEY"):
        return fallback

    try:
        groq_client = _get_groq_client()
        user_payload = (
            f"User Query: {clean_query}\n"
            f"Conversation History:\n{conversation_history.strip() or '(none)'}"
        )
        resp = groq_client.chat.completions.create(
            model=LLM_MODEL_NAME,
            temperature=0.0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an ML research RAG query planner. Return strictly valid JSON with keys:\n"
                        '- "standalone_query": string, the user query resolved with conversation history.\n'
                        '- "sub_queries": list of 1 to 3 concise search queries (include standalone_query first; '
                        "split comparative or multi-part questions into focused sub-queries).\n"
                        '- "hyde_query": string or null; if the query asks a conceptual or mathematical ML question, '
                        "write a 2-sentence technical excerpt that would appear in a research paper answering it; otherwise null.\n"
                        '- "paper_hint": string or null; only if the user explicitly mentions a specific paper title or filename.\n'
                        "Output JSON only with no markdown fences."
                    ),
                },
                {"role": "user", "content": user_payload},
            ],
        )
        raw = (resp.choices[0].message.content or "").strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.DOTALL).strip()
        parsed = json.loads(raw)
        standalone = str(parsed.get("standalone_query") or clean_query).strip()
        raw_subs = parsed.get("sub_queries") or [standalone]
        sub_queries = [
            str(q).strip() for q in raw_subs if isinstance(q, str) and q.strip()
        ]
        if not sub_queries:
            sub_queries = [standalone]
        elif standalone not in sub_queries:
            sub_queries.insert(0, standalone)

        hyde = parsed.get("hyde_query")
        hyde_str = str(hyde).strip() if isinstance(hyde, str) and hyde.strip() else None

        paper_hint = parsed.get("paper_hint")
        filter_meta = (
            {"filename_contains": str(paper_hint).strip()}
            if isinstance(paper_hint, str) and paper_hint.strip()
            else None
        )
        return {
            "standalone_query": standalone,
            "sub_queries": sub_queries[:3],
            "hyde_query": hyde_str,
            "filter_meta": filter_meta,
        }
    except Exception:
        # Fallback to single standalone rewrite when history exists
        if conversation_history.strip():
            try:
                rewritten = llm_call(clean_query, conversation_history)
                return {
                    "standalone_query": rewritten,
                    "sub_queries": [rewritten],
                    "hyde_query": None,
                    "filter_meta": None,
                }
            except Exception:
                pass
        return fallback


def rag_query(query: str, final_k: int = 5, candidate_k: int = 50) -> str:
    """End-to-end single-turn RAG helper using query planning, hybrid retrieval, reranking, and expansion."""
    plan = plan_search_queries(query)
    candidates = retrieve_multi_query(
        queries=plan["sub_queries"],
        k=candidate_k,
        filter_meta=plan.get("filter_meta"),
        hyde_query=plan.get("hyde_query"),
    )
    if not candidates and plan.get("filter_meta"):
        candidates = retrieve_multi_query(
            queries=plan["sub_queries"],
            k=candidate_k,
            hyde_query=plan.get("hyde_query"),
        )
    if not candidates:
        raise ValueError("No documents returned from vector database")

    reranked = cross_encoder_rerank(plan["standalone_query"], candidates, top_k=final_k)
    expanded = expand_neighbor_chunks(reranked, window=1)

    context_blocks = []
    for i, doc in enumerate(expanded):
        meta = doc.get("metadata") or {}
        headings = meta.get("headings") or "N/A"
        pages = meta.get("pages") or "N/A"
        context_blocks.append(
            f"[{i + 1}] Source: {doc.get('source', 'unknown')} | Section: {headings} | Pages: {pages}\n"
            f"{doc.get('text', '')}"
        )
    context = "\n\n".join(context_blocks)

    answer_client = _get_groq_client()
    response = answer_client.chat.completions.create(
        model=LLM_MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer using only the retrieved context. Cite factual claims with [n] "
                    "and end with a Sources: list of the cited filenames."
                ),
            },
            {"role": "user", "content": f"Question: {query}\n\nRetrieved context:\n{context}"},
        ],
    )
    raw_answer = response.choices[0].message.content or ""
    return verify_and_format_citations(raw_answer, expanded)


if __name__ == "__main__":
    q = "what is U-NET?"
    print(rag_query(q, final_k=5, candidate_k=50))
