"""Pure, side-effect-free utilities shared across RAG, migration, and evaluation."""

import math
import os
import re
import zlib
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

_SPARSE_VOCAB_SIZE = 1 << 20
_REFERENCE_HEADINGS = {
    "references",
    "reference",
    "bibliography",
    "works cited",
    "literature cited",
    "acknowledgements",
    "acknowledgments",
}


def format_document_title(
    raw_title: Optional[str], headings: Optional[str] = None
) -> str:
    """Normalize camelCase/underscored PDF filenames into readable paper titles."""
    if not raw_title or str(raw_title).strip().lower() in ("", "none", "unknown"):
        base = "none"
    else:
        name = os.path.basename(str(raw_title).strip())
        name = re.sub(r"\.pdf$", "", name, flags=re.IGNORECASE)
        name = name.replace("_", " ").replace("-", " - ")
        name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)
        name = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", name)
        base = re.sub(r"\s+", " ", name).strip()

    if headings and str(headings).strip():
        clean_heading = re.sub(r"\s+", " ", str(headings)).strip()
        if base != "none":
            return f"{base} — {clean_heading}"
        return clean_heading
    return base


def tokenize_lexical(text: str) -> List[str]:
    """Tokenize text while preserving ML acronyms, hyphenated terms, and numbers."""
    if not text:
        return []
    return re.findall(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", text.lower())


def compute_sparse_vector(text: str) -> Tuple[List[int], List[float]]:
    """Build a deterministic BM25-saturated lexical sparse vector for Qdrant."""
    tokens = tokenize_lexical(text)
    if not tokens:
        return [], []
    counts = Counter(tokens)
    k1 = 1.2
    indices_weights: Dict[int, float] = {}
    for token, tf in counts.items():
        idx = zlib.crc32(token.encode("utf-8")) % _SPARSE_VOCAB_SIZE
        weight = (tf * (k1 + 1.0)) / (tf + k1)
        indices_weights[idx] = indices_weights.get(idx, 0.0) + float(weight)
    sorted_items = sorted(indices_weights.items())
    return [idx for idx, _ in sorted_items], [val for _, val in sorted_items]


def is_reference_chunk(doc: Dict[str, Any]) -> bool:
    """Identify bibliography/reference-list chunks that add citation noise."""
    meta = doc.get("metadata") or {}
    headings = str(meta.get("headings") or "").strip().lower()
    normalized_heading = re.sub(r"[^a-z\s]", " ", headings).strip()
    if normalized_heading in _REFERENCE_HEADINGS or any(
        normalized_heading.startswith(prefix) for prefix in ("references ", "bibliography ")
    ):
        return True

    text = str(doc.get("text") or "").strip()
    if not text:
        return False
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) >= 2:
        ref_lines = sum(
            1
            for line in lines
            if re.match(r"^(?:[-•*]\s*)?(?:\[\d+\]|\d+\.)\s+[A-Z]", line)
            and (
                re.search(r"\b(?:19|20)\d{2}\b", line)
                or "doi:" in line.lower()
                or "et al." in line.lower()
                or "arxiv" in line.lower()
                or "proceedings" in line.lower()
            )
        )
        if ref_lines >= 2 and ref_lines / len(lines) >= 0.6:
            return True
    return False


def filter_reference_chunks(docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Drop bibliography/reference chunks unless doing so would empty the candidate pool."""
    if not docs:
        return []
    filtered = [doc for doc in docs if not is_reference_chunk(doc)]
    return filtered if filtered else docs


def _doc_key(doc: Dict[str, Any]) -> str:
    doc_id = doc.get("id")
    if doc_id is not None and str(doc_id).strip():
        return str(doc_id)
    source = doc.get("source") or "unknown"
    text = (doc.get("text") or "")[:120]
    return f"{source}::{zlib.crc32(text.encode('utf-8'))}"


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[Dict[str, Any]]],
    k: int = 60,
    weights: Optional[Sequence[float]] = None,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Fuse multiple ranked candidate lists using weighted Reciprocal Rank Fusion."""
    fused_scores: Dict[str, float] = {}
    best_docs: Dict[str, Dict[str, Any]] = {}

    for list_idx, docs in enumerate(ranked_lists):
        weight = weights[list_idx] if weights and list_idx < len(weights) else 1.0
        for rank, doc in enumerate(docs, start=1):
            key = _doc_key(doc)
            fused_scores[key] = fused_scores.get(key, 0.0) + (weight / (k + rank))
            if key not in best_docs:
                best_docs[key] = dict(doc)

    fused = []
    for key, rrf_score in sorted(
        fused_scores.items(), key=lambda item: item[1], reverse=True
    ):
        item = best_docs[key]
        item["score"] = float(rrf_score)
        fused.append(item)

    return fused[:limit] if limit is not None else fused


def lexical_hybrid_rescore(
    query: str,
    docs: List[Dict[str, Any]],
    rrf_k: int = 60,
) -> List[Dict[str, Any]]:
    """Combine vector rank with in-pool BM25 lexical rank via RRF."""
    query_tokens = tokenize_lexical(query)
    if not query_tokens or len(docs) <= 1:
        return docs

    doc_tokens_list: List[List[str]] = []
    df: Counter = Counter()
    for doc in docs:
        meta = doc.get("metadata") or {}
        combined = " ".join(
            [
                str(doc.get("text") or ""),
                str(meta.get("headings") or ""),
                format_document_title(doc.get("source")),
            ]
        )
        tokens = tokenize_lexical(combined)
        doc_tokens_list.append(tokens)
        for unique_tok in set(tokens):
            df[unique_tok] += 1

    num_docs = len(docs)
    avgdl = sum(len(t) for t in doc_tokens_list) / max(num_docs, 1)
    k1 = 1.5
    b = 0.75

    bm25_scored: List[Tuple[float, Dict[str, Any]]] = []
    for doc, tokens in zip(docs, doc_tokens_list):
        if not tokens:
            bm25_scored.append((0.0, doc))
            continue
        tf_counts = Counter(tokens)
        dl = len(tokens)
        bm25 = 0.0
        for qt in query_tokens:
            tf = tf_counts.get(qt, 0)
            if tf == 0:
                continue
            idf = math.log((num_docs - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
            denom = tf + k1 * (1.0 - b + b * (dl / max(avgdl, 1.0)))
            bm25 += idf * ((tf * (k1 + 1.0)) / denom)
        bm25_scored.append((bm25, doc))

    if all(score <= 0.0 for score, _ in bm25_scored):
        return docs

    lexical_ranked = [
        doc for _, doc in sorted(bm25_scored, key=lambda pair: pair[0], reverse=True)
    ]
    return reciprocal_rank_fusion([docs, lexical_ranked], k=rrf_k, weights=[1.0, 0.75])


def verify_and_format_citations(
    answer_text: str,
    retrieved_docs: Sequence[Dict[str, Any]],
) -> str:
    """Validate inline [n] citations and append a deterministic Sources section."""
    if not answer_text or not retrieved_docs:
        return answer_text

    max_idx = len(retrieved_docs)
    body = re.split(r"\n+\*{0,2}Sources:\*{0,2}\s*\n", answer_text, maxsplit=1)[0].rstrip()

    cited_indices: List[int] = []

    def _filter_bracket_group(match: re.Match) -> str:
        raw_nums = re.findall(r"\d+", match.group(1))
        valid = []
        for num_str in raw_nums:
            idx = int(num_str)
            if 1 <= idx <= max_idx:
                if idx not in valid:
                    valid.append(idx)
                if idx not in cited_indices:
                    cited_indices.append(idx)
        return f"[{','.join(str(v) for v in valid)}]" if valid else ""

    cleaned_body = re.sub(r"\[(\d+(?:\s*,\s*\d+)*)\]", _filter_bracket_group, body)
    if not cited_indices:
        return answer_text

    source_lines = ["", "**Sources:**"]
    for idx in sorted(cited_indices):
        doc = retrieved_docs[idx - 1]
        meta = doc.get("metadata") or {}
        raw_source = doc.get("source") or meta.get("filename") or "unknown"
        readable_title = format_document_title(raw_source)
        pages = meta.get("pages")
        headings = meta.get("headings")
        details = []
        if headings:
            details.append(f"section: {headings}")
        if pages is not None and str(pages).strip():
            details.append(f"p. {pages}")
        detail_suffix = f" ({', '.join(details)})" if details else ""
        source_lines.append(f"[{idx}]: `{raw_source}` — {readable_title}{detail_suffix}")

    return f"{cleaned_body}\n" + "\n".join(source_lines)
