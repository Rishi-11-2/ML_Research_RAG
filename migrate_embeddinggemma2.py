"""Copy an existing Qdrant collection into a new EmbeddingGemma 2 collection.

The source collection is never modified or deleted. Set EMBEDDING_MODEL only
after this command completes successfully. QDRANT_COLLECTION_EG2 may be set
beforehand to choose the destination name.
"""

import os
import sys
import argparse
from typing import Any

import numpy as np
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from rag_utils import compute_sparse_vector, format_document_title


MODEL_ID = "google/embeddinggemma-2"
DIMENSION = 256
SCROLL_PAGE_SIZE = 256
EMBED_BATCH_SIZE = 32
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


def get_single_vector_config(collection_info: Any) -> Any:
    vectors = collection_info.config.params.vectors
    if isinstance(vectors, dict):
        raise RuntimeError("Named-vector source collections are not supported by this migration")
    return vectors


def _dense_vector_from_point(existing: Any, with_sparse: bool) -> Any:
    vec = existing.vector
    if with_sparse and isinstance(vec, dict):
        return vec.get(DENSE_VECTOR_NAME)
    return vec


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue an interrupted migration into a compatible destination collection",
    )
    parser.add_argument(
        "--dimension",
        type=int,
        default=DIMENSION,
        help="Matryoshka embedding dimension for EmbeddingGemma 2 (default: 256)",
    )
    parser.add_argument(
        "--with-sparse",
        action="store_true",
        help="Create named dense + BM25 lexical sparse vectors for server-side Qdrant hybrid RRF",
    )
    args = parser.parse_args()
    dimension = args.dimension
    load_dotenv()
    source_name = os.getenv("QDRANT_COLLECTION", "document_chunks")
    target_name = os.getenv("QDRANT_COLLECTION_EG2", f"{source_name}_embeddinggemma2")
    qdrant_url = os.getenv("QDRANT_URL")
    api_key = os.getenv("QDRANT_API_KEY")
    if not qdrant_url:
        raise RuntimeError("QDRANT_URL must be set")
    if source_name == target_name:
        raise RuntimeError("Source and destination collection names must differ")

    client = QdrantClient(url=qdrant_url, api_key=api_key.strip() if api_key else None)
    if not client.collection_exists(source_name):
        raise RuntimeError(f"Source collection {source_name!r} does not exist")
    source_info = client.get_collection(source_name)
    source_vectors = get_single_vector_config(source_info)
    source_count = client.count(source_name, exact=True).count
    if source_count == 0:
        raise RuntimeError("Source collection is empty; refusing to create an empty migration")

    # The model is local; no hosted embedding API is used. EmbeddingGemma 2
    # projects to `dimension` dimensions to reduce vector storage and search work.
    model = SentenceTransformer(
        MODEL_ID,
        config_kwargs={"vision_config": None, "audio_config": None},
        truncate_dim=dimension,
    )

    target_exists = client.collection_exists(target_name)
    if target_exists:
        if not args.resume:
            raise RuntimeError(
                f"Destination {target_name!r} already exists. It was left untouched; "
                "use --resume only if this is a partial migration created by this script."
            )
        target_info = client.get_collection(target_name)
        if args.with_sparse:
            vectors_map = target_info.config.params.vectors
            if not isinstance(vectors_map, dict) or DENSE_VECTOR_NAME not in vectors_map:
                raise RuntimeError("Existing destination lacks named dense vector for --with-sparse resume")
            dense_cfg = vectors_map[DENSE_VECTOR_NAME]
            if dense_cfg.size != dimension or dense_cfg.distance != source_vectors.distance:
                raise RuntimeError("Existing destination vector size or distance is incompatible; it was left untouched")
        else:
            target_vectors = get_single_vector_config(target_info)
            if target_vectors.size != dimension or target_vectors.distance != source_vectors.distance:
                raise RuntimeError("Existing destination vector size or distance is incompatible; it was left untouched")
        print(f"Resuming into existing compatible destination {target_name!r}", flush=True)
    else:
        if args.with_sparse:
            client.create_collection(
                collection_name=target_name,
                vectors_config={
                    DENSE_VECTOR_NAME: models.VectorParams(
                        size=dimension, distance=source_vectors.distance
                    )
                },
                sparse_vectors_config={
                    SPARSE_VECTOR_NAME: models.SparseVectorParams()
                },
            )
        else:
            client.create_collection(
                collection_name=target_name,
                vectors_config=models.VectorParams(size=dimension, distance=source_vectors.distance),
            )
        # Create payload indexes for fast metadata filtering and neighbor chunk expansion
        for field_name, schema_type in (
            ("filename", models.PayloadSchemaType.KEYWORD),
            ("headings", models.PayloadSchemaType.KEYWORD),
            ("parent_chunk_index", models.PayloadSchemaType.INTEGER),
            ("subchunk_index", models.PayloadSchemaType.INTEGER),
        ):
            try:
                client.create_payload_index(
                    collection_name=target_name,
                    field_name=field_name,
                    field_schema=schema_type,
                )
            except Exception as exc:
                print(f"[WARN] Could not create payload index for {field_name}: {exc}", flush=True)

    offset = None
    scanned = 0
    embedded_this_run = 0
    source_ids = set()
    while True:
        points, next_offset = client.scroll(
            collection_name=source_name,
            limit=SCROLL_PAGE_SIZE,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        if not points:
            break

        prepared = []
        for point in points:
            source_ids.add(point.id)
            payload = point.payload or {}
            text = payload.get("text")
            if not isinstance(text, str) or not text.strip():
                raise RuntimeError(f"Source point {point.id!r} has no non-empty text payload")
            raw_title = payload.get("filename") or payload.get("source") or "none"
            title = format_document_title(raw_title, headings=payload.get("headings"))
            prepared.append((point.id, payload, f"title: {title} | text: {text}", text))

        if target_exists:
            existing_points = client.retrieve(
                collection_name=target_name,
                ids=[point_id for point_id, _, _, _ in prepared],
                with_payload=True,
                with_vectors=True,
            )
            existing_by_id = {point.id: point for point in existing_points}
            filtered_prepared = []
            for item in prepared:
                existing = existing_by_id.get(item[0])
                dense_vec = _dense_vector_from_point(existing, args.with_sparse) if existing else None
                if (
                    existing is None
                    or existing.payload != item[1]
                    or dense_vec is None
                    or np.asarray(dense_vec).shape != (dimension,)
                    or not np.isfinite(np.asarray(dense_vec)).all()
                ):
                    filtered_prepared.append(item)
            prepared = filtered_prepared

        if prepared:
            vectors = model.encode(
                [item[2] for item in prepared],
                prompt_name="Document",
                normalize_embeddings=True,
                batch_size=EMBED_BATCH_SIZE,
                show_progress_bar=False,
            )
            if vectors.ndim != 2 or vectors.shape != (len(prepared), dimension):
                raise RuntimeError(f"Unexpected embedding shape {vectors.shape}; expected (*, {dimension})")

            point_structs = []
            for (point_id, payload, _, raw_text), vector in zip(prepared, vectors):
                dense_list = np.asarray(vector).tolist()
                if args.with_sparse:
                    sparse_input = f"{format_document_title(payload.get('filename') or payload.get('source'), payload.get('headings'))}\n{raw_text}"
                    sparse_idx, sparse_val = compute_sparse_vector(sparse_input)
                    point_vector: Any = {
                        DENSE_VECTOR_NAME: dense_list,
                        SPARSE_VECTOR_NAME: models.SparseVector(
                            indices=sparse_idx, values=sparse_val
                        ),
                    }
                else:
                    point_vector = dense_list
                point_structs.append(
                    models.PointStruct(id=point_id, vector=point_vector, payload=payload)
                )

            client.upsert(
                collection_name=target_name,
                points=point_structs,
                wait=True,
            )
            embedded_this_run += len(prepared)

        scanned += len(points)
        print(
            f"Scanned {scanned}/{source_count} source points; embedded {embedded_this_run} new points this run",
            flush=True,
        )
        if next_offset is None:
            break
        offset = next_offset

    destination_count = client.count(target_name, exact=True).count
    destination_ids = set()
    destination_offset = None
    while True:
        destination_points, next_destination_offset = client.scroll(
            collection_name=target_name,
            limit=SCROLL_PAGE_SIZE,
            offset=destination_offset,
            with_payload=False,
            with_vectors=False,
        )
        destination_ids.update(point.id for point in destination_points)
        if next_destination_offset is None:
            break
        destination_offset = next_destination_offset

    if (
        scanned != source_count
        or len(source_ids) != source_count
        or destination_count != source_count
        or source_ids != destination_ids
    ):
        raise RuntimeError(
            f"Verification failed: source={source_count}, scanned={scanned}, "
            f"destination={destination_count}, missing={len(source_ids - destination_ids)}, "
            f"extra={len(destination_ids - source_ids)}. "
            f"Source collection {source_name!r} remains intact."
        )

    print(
        f"Verified {destination_count} points in {target_name!r}. "
        f"Original collection {source_name!r} was not modified."
    )
    print("To switch the app after validation, set EMBEDDING_MODEL=google/embeddinggemma-2")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Migration stopped: {exc}", file=sys.stderr)
        print("The source collection is retained. Inspect the destination before retrying.", file=sys.stderr)
        raise SystemExit(1)
