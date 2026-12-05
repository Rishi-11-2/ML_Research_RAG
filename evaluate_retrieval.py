"""Compare retrieval and RAG quality on a labeled JSONL query set.

Each line must look like: {"query": "...", "relevant_ids": ["stable-chunk-id"]}
Optional field: "reference_answer": "..." for end-to-end RAG evaluation.
IDs should match the `_stable_id` payload stored in Qdrant.
"""

import argparse
import json
import math
import os
import re
import statistics
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from sentence_transformers import CrossEncoder, SentenceTransformer

from rag_utils import (
    filter_reference_chunks,
    format_document_title,
    lexical_hybrid_rescore,
)


MINILM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EG2_MODEL = "google/embeddinggemma-2"
DEFAULT_RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
DEFAULT_LLM_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")


def percentile(values, pct):
    return float(np.percentile(values, pct)) if values else 0.0


def load_queries(path):
    rows = []
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            query = row.get("query")
            relevant = row.get("relevant_ids")
            if (
                not isinstance(query, str)
                or not query.strip()
                or not isinstance(relevant, list)
                or not relevant
            ):
                raise ValueError(
                    f"Line {line_number} needs a non-empty query and relevant_ids list"
                )
            rows.append(
                {
                    "query": query,
                    "relevant_ids": {str(value) for value in relevant},
                    "reference_answer": row.get("reference_answer"),
                }
            )
    if not rows:
        raise ValueError("The labeled query set is empty")
    return rows


def point_relevance_id(point):
    payload = point.payload or {}
    return str(payload.get("_stable_id", point.id))


def point_to_doc(point):
    payload = point.payload or {}
    return {
        "id": point_relevance_id(point),
        "source": payload.get("source") or payload.get("filename"),
        "text": payload.get("text", ""),
        "score": float(getattr(point, "score", 0.0) or 0.0),
        "metadata": {
            k: v for k, v in payload.items() if k not in ("text", "source", "_stable_id")
        },
    }


def metrics_at_k(ranked_ids, relevant_ids, k):
    top_ids = ranked_ids[:k]
    hits = sum(item in relevant_ids for item in top_ids)
    precision = hits / k if k > 0 else 0.0
    recall = hits / len(relevant_ids)
    hit_rate = 1.0 if hits > 0 else 0.0

    mrr = 0.0
    for rank, item in enumerate(top_ids, start=1):
        if item in relevant_ids:
            mrr = 1.0 / rank
            break

    dcg = 0.0
    for rank, item in enumerate(top_ids, start=1):
        if item in relevant_ids:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    ndcg = dcg / idcg if idcg > 0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "hit_rate": hit_rate,
        "mrr": mrr,
        "ndcg": ndcg,
    }


def judge_rag_response(groq_client, llm_model, query, context_docs, answer, reference_answer=None):
    """Run LLM-as-judge scoring for faithfulness, context relevance, and answer relevance."""
    context_text = "\n\n".join(
        f"[{i + 1}] {doc.get('source', 'unknown')}: {doc.get('text', '')}"
        for i, doc in enumerate(context_docs)
    )
    ref_section = f"\nReference Answer: {reference_answer}" if reference_answer else ""
    prompt = (
        f"Question: {query}{ref_section}\n\n"
        f"Retrieved Context:\n{context_text}\n\n"
        f"Generated Answer:\n{answer}\n\n"
        "Score each criterion from 1 to 5 (5 = best) as strict JSON with keys "
        '"faithfulness", "context_relevance", "answer_relevance":\n'
        "- faithfulness: Are all factual claims in the answer grounded in the retrieved context?\n"
        "- context_relevance: Do the retrieved passages contain the evidence needed to answer the question?\n"
        "- answer_relevance: Does the answer directly and accurately address the question?"
    )
    resp = groq_client.chat.completions.create(
        model=llm_model,
        temperature=0.0,
        messages=[
            {"role": "system", "content": "Return valid JSON only with numeric scores 1-5."},
            {"role": "user", "content": prompt},
        ],
    )
    raw = (resp.choices[0].message.content or "").strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.DOTALL).strip()
    parsed = json.loads(raw)
    return {
        "faithfulness": float(parsed["faithfulness"]),
        "context_relevance": float(parsed["context_relevance"]),
        "answer_relevance": float(parsed["answer_relevance"]),
    }


def evaluate_collection(
    client,
    collection,
    model,
    reranker,
    queries,
    candidate_k,
    final_k,
    is_eg2,
    use_hybrid=False,
    filter_references=False,
    end_to_end=False,
    llm_model=DEFAULT_LLM_MODEL,
):
    embedding_ms, qdrant_ms, rerank_ms, total_ms = [], [], [], []
    candidate_precision, candidate_recall, candidate_mrr, candidate_ndcg, candidate_hits = [], [], [], [], []
    final_precision, final_recall, final_mrr, final_ndcg, final_hits = [], [], [], [], []
    rag_faithfulness, rag_context_rel, rag_answer_rel = [], [], []

    groq_client = None
    if end_to_end:
        from groq import Groq

        groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    for index, row in enumerate(queries, start=1):
        query = row["query"]
        relevant_ids = row["relevant_ids"]

        started = time.perf_counter()
        embedded_at = started
        if is_eg2:
            query_vector = model.encode(
                query, prompt_name="SearchQuery", normalize_embeddings=True
            )
        else:
            query_vector = model.encode(query, normalize_embeddings=True)
        retrieved_at = time.perf_counter()

        points = client.query_points(
            collection_name=collection,
            query=query_vector,
            limit=candidate_k * 2 if (use_hybrid or filter_references) else candidate_k,
            with_payload=True,
            with_vectors=False,
        ).points
        rerank_started = time.perf_counter()

        docs = [point_to_doc(point) for point in points]
        if filter_references:
            docs = filter_reference_chunks(docs)
        if use_hybrid:
            docs = lexical_hybrid_rescore(query, docs)
        docs = docs[:candidate_k]

        candidate_ids = [str(doc["id"]) for doc in docs]
        cand_metrics = metrics_at_k(candidate_ids, relevant_ids, candidate_k)

        pairs = []
        for doc in docs:
            meta = doc.get("metadata") or {}
            title = format_document_title(doc.get("source"))
            headings = str(meta.get("headings") or "").strip()
            prefix = " | ".join(p for p in (title if title != "none" else "", headings) if p)
            doc_text = f"{prefix}\n{doc.get('text', '')}" if prefix else doc.get("text", "")
            pairs.append([query, doc_text])

        scores = reranker.predict(pairs).tolist() if pairs else []
        reranked_docs = [
            doc
            for doc, _ in sorted(
                zip(docs, scores), key=lambda pair: pair[1], reverse=True
            )
        ]
        ranked_ids = [str(doc["id"]) for doc in reranked_docs]
        finished = time.perf_counter()
        fin_metrics = metrics_at_k(ranked_ids, relevant_ids, final_k)

        embedding_ms.append((retrieved_at - embedded_at) * 1000)
        qdrant_ms.append((rerank_started - retrieved_at) * 1000)
        rerank_ms.append((finished - rerank_started) * 1000)
        total_ms.append((finished - started) * 1000)

        candidate_precision.append(cand_metrics["precision"])
        candidate_recall.append(cand_metrics["recall"])
        candidate_mrr.append(cand_metrics["mrr"])
        candidate_ndcg.append(cand_metrics["ndcg"])
        candidate_hits.append(cand_metrics["hit_rate"])

        final_precision.append(fin_metrics["precision"])
        final_recall.append(fin_metrics["recall"])
        final_mrr.append(fin_metrics["mrr"])
        final_ndcg.append(fin_metrics["ndcg"])
        final_hits.append(fin_metrics["hit_rate"])

        if end_to_end and groq_client is not None:
            top_docs = reranked_docs[:final_k]
            context_str = "\n\n".join(
                f"[{i + 1}] Source: {d.get('source', 'unknown')}\n{d.get('text', '')}"
                for i, d in enumerate(top_docs)
            )
            gen_resp = groq_client.chat.completions.create(
                model=llm_model,
                messages=[
                    {
                        "role": "system",
                        "content": "Answer using only the retrieved context. Cite factual claims with [n].",
                    },
                    {
                        "role": "user",
                        "content": f"Question: {query}\n\nRetrieved context:\n{context_str}",
                    },
                ],
            )
            answer = gen_resp.choices[0].message.content or ""
            try:
                judge = judge_rag_response(
                    groq_client,
                    llm_model,
                    query,
                    top_docs,
                    answer,
                    reference_answer=row.get("reference_answer"),
                )
                rag_faithfulness.append(judge["faithfulness"])
                rag_context_rel.append(judge["context_relevance"])
                rag_answer_rel.append(judge["answer_relevance"])
            except Exception as exc:
                print(f"[WARN] Judge failed on query {index}: {exc}", flush=True)

        if index % 100 == 0 or index == len(queries):
            print(f"{collection}: evaluated {index}/{len(queries)} queries", flush=True)

    summary = {
        "collection": collection,
        "queries": len(queries),
        "candidate_precision_at_k": statistics.mean(candidate_precision),
        "candidate_recall_at_k": statistics.mean(candidate_recall),
        "candidate_mrr_at_k": statistics.mean(candidate_mrr),
        "candidate_ndcg_at_k": statistics.mean(candidate_ndcg),
        "candidate_hit_rate_at_k": statistics.mean(candidate_hits),
        "reranked_precision_at_k": statistics.mean(final_precision),
        "reranked_recall_at_k": statistics.mean(final_recall),
        "reranked_mrr_at_k": statistics.mean(final_mrr),
        "reranked_ndcg_at_k": statistics.mean(final_ndcg),
        "reranked_hit_rate_at_k": statistics.mean(final_hits),
        "latency_ms": {
            "embedding_mean": statistics.mean(embedding_ms),
            "qdrant_mean": statistics.mean(qdrant_ms),
            "rerank_mean": statistics.mean(rerank_ms),
            "total_mean": statistics.mean(total_ms),
            "total_median": statistics.median(total_ms),
            "total_p95": percentile(total_ms, 95),
        },
    }
    if end_to_end and rag_faithfulness:
        summary["end_to_end_rag"] = {
            "judged_queries": len(rag_faithfulness),
            "faithfulness_mean": statistics.mean(rag_faithfulness),
            "context_relevance_mean": statistics.mean(rag_context_rel),
            "answer_relevance_mean": statistics.mean(rag_answer_rel),
        }
    return summary


def main():
    load_dotenv(Path(".env"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", help="Labeled JSONL query set")
    parser.add_argument("--candidate-k", type=int, default=50)
    parser.add_argument("--final-k", type=int, default=5)
    parser.add_argument(
        "--minilm-collection", default=os.getenv("QDRANT_COLLECTION", "document_chunks")
    )
    parser.add_argument(
        "--eg2-collection",
        default=os.getenv("QDRANT_COLLECTION_EG2", "document_chunks_embeddinggemma2"),
    )
    parser.add_argument("--only", choices=("both", "minilm", "eg2"), default="both")
    parser.add_argument("--reranker", default=DEFAULT_RERANKER_MODEL)
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="Enable in-pool BM25 + dense Reciprocal Rank Fusion before reranking",
    )
    parser.add_argument(
        "--filter-references",
        action="store_true",
        help="Drop bibliography/reference chunks from the candidate pool",
    )
    parser.add_argument(
        "--end-to-end",
        action="store_true",
        help="Also generate answers and score faithfulness/relevance with an LLM judge",
    )
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL)
    parser.add_argument(
        "--output-json", default=None, help="Optional path for combined benchmark results"
    )
    args = parser.parse_args()

    url, api_key = os.getenv("QDRANT_URL"), os.getenv("QDRANT_API_KEY")
    if not url:
        raise RuntimeError("QDRANT_URL must be configured")
    queries = load_queries(args.queries)
    client = QdrantClient(url=url, api_key=api_key.strip() if api_key else None, timeout=60.0)
    reranker = CrossEncoder(args.reranker)

    configurations = (
        (args.minilm_collection, MINILM_MODEL, False),
        (args.eg2_collection, EG2_MODEL, True),
    )
    if args.only == "minilm":
        configurations = configurations[:1]
    elif args.only == "eg2":
        configurations = configurations[1:]
    results = []
    for collection, model_id, is_eg2 in configurations:
        model_options = (
            {
                "config_kwargs": {"vision_config": None, "audio_config": None},
                "truncate_dim": 256,
            }
            if is_eg2
            else {}
        )
        model = SentenceTransformer(model_id, **model_options)
        result = evaluate_collection(
            client,
            collection,
            model,
            reranker,
            queries,
            args.candidate_k,
            args.final_k,
            is_eg2,
            use_hybrid=args.hybrid,
            filter_references=args.filter_references,
            end_to_end=args.end_to_end,
            llm_model=args.llm_model,
        )
        result["model"] = model_id
        result["reranker"] = args.reranker
        result["candidate_k"] = args.candidate_k
        result["final_k"] = args.final_k
        results.append(result)
        print(json.dumps(result, indent=2))

    if args.output_json:
        report = {
            "status": "complete",
            "query_count": len(queries),
            "query_type": "labeled RAG evaluation queries",
            "candidate_k": args.candidate_k,
            "final_k": args.final_k,
            "hybrid": args.hybrid,
            "filter_references": args.filter_references,
            "reranker": args.reranker,
            "results": results,
        }
        Path(args.output_json).write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )

        if os.getenv("GITHUB_STEP_SUMMARY"):
            by_collection = {result["collection"]: result for result in results}
            minilm = by_collection.get(args.minilm_collection)
            eg2 = by_collection.get(args.eg2_collection)
            lines = [
                "## EmbeddingGemma 2 vs MiniLM retrieval benchmark",
                "",
                f"- Queries: {len(queries):,}.",
                "",
                "| Metric | MiniLM | EmbeddingGemma 2 |",
                "| --- | ---: | ---: |",
            ]
            for label, key in (
                (f"Candidate Precision@{args.candidate_k}", "candidate_precision_at_k"),
                (f"Candidate Recall@{args.candidate_k}", "candidate_recall_at_k"),
                (f"Candidate MRR@{args.candidate_k}", "candidate_mrr_at_k"),
                (f"Candidate nDCG@{args.candidate_k}", "candidate_ndcg_at_k"),
                (f"Reranked Precision@{args.final_k}", "reranked_precision_at_k"),
                (f"Reranked Recall@{args.final_k}", "reranked_recall_at_k"),
                (f"Reranked MRR@{args.final_k}", "reranked_mrr_at_k"),
                (f"Reranked nDCG@{args.final_k}", "reranked_ndcg_at_k"),
            ):
                lines.append(
                    f"| {label} | {minilm[key]:.4f} | {eg2[key]:.4f} |"
                    if minilm and eg2
                    else f"| {label} | — | — |"
                )
            for label, key in (
                ("Embedding mean latency (ms/query)", "embedding_mean"),
                ("Qdrant mean latency (ms/query)", "qdrant_mean"),
                ("Rerank mean latency (ms/query)", "rerank_mean"),
                ("End-to-end mean latency (ms/query)", "total_mean"),
                ("End-to-end p95 latency (ms/query)", "total_p95"),
            ):
                lines.append(
                    f"| {label} | {minilm['latency_ms'][key]:.2f} | {eg2['latency_ms'][key]:.2f} |"
                    if minilm and eg2
                    else f"| {label} | — | — |"
                )
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
                summary.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
