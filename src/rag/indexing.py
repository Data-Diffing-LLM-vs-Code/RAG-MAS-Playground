import os
import uuid

from langchain_core.documents import Document
from qdrant_client import QdrantClient, models

from .config import XML_PAYLOAD_INDEXES
from .embedding import BaseHybridEncoder


def get_qdrant_client(location: str | None = None, api_key: str | None = None) -> QdrantClient:
    resolved_location = location if location is not None else (os.getenv("QDRANT_LOCATION") or ":memory:")
    resolved_api_key = api_key if api_key is not None else (os.getenv("QDRANT_API_KEY") or None)
    return QdrantClient(location=resolved_location, api_key=resolved_api_key)


def create_qdrant_collection(
    client: QdrantClient,
    collection_name: str,
    encoder: BaseHybridEncoder,
    recreate: bool = False,
) -> bool:
    if client.collection_exists(collection_name):
        if not recreate:
            return False
        client.delete_collection(collection_name)

    sparse_params = (
        models.SparseVectorParams(modifier=models.Modifier.IDF)
        if encoder.sparse_idf
        else models.SparseVectorParams()
    )

    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": models.VectorParams(
                size=encoder.dim,
                distance=models.Distance.COSINE,
            )
        },
        sparse_vectors_config={
            "sparse": sparse_params,
        },
    )
    for field, schema in XML_PAYLOAD_INDEXES:
        client.create_payload_index(
            collection_name=collection_name,
            field_name=field,
            field_schema=schema,
        )
    return True


def build_qdrant_points(
    documents: list[Document],
    dense_vecs: list[list[float]],
    sparse_vecs: list[models.SparseVector],
) -> list[models.PointStruct]:
    return [
        models.PointStruct(
            id=getattr(doc, "id", None) or str(uuid.uuid4()),
            vector={
                "dense": dense_vec,
                "sparse": sparse_vec,
            },
            payload={
                "page_content": doc.page_content,
                "metadata": doc.metadata,
            },
        )
        for doc, dense_vec, sparse_vec in zip(documents, dense_vecs, sparse_vecs, strict=True)
    ]


def _collection_has_points(
    client: QdrantClient,
    collection_name: str,
    documents: list[Document],
) -> bool:
    doc_ids = {doc.metadata.get("doc_id") for doc in documents if doc.metadata}
    doc_ids.discard(None)
    count_filter = None
    if len(doc_ids) == 1:
        only_doc_id = next(iter(doc_ids))
        count_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.doc_id",
                    match=models.MatchValue(value=only_doc_id),
                )
            ]
        )
    return client.count(collection_name=collection_name, count_filter=count_filter, exact=False).count > 0


def index_documents(
    documents: list[Document],
    client: QdrantClient,
    collection_name: str,
    encoder: BaseHybridEncoder,
    recreate: bool = False,
    skip_if_exists: bool = False,
    upsert_batch_size: int = 128,
) -> int:
    if skip_if_exists and not recreate and client.collection_exists(collection_name):
        if _collection_has_points(client, collection_name, documents):
            return 0

    create_qdrant_collection(
        client=client,
        collection_name=collection_name,
        encoder=encoder,
        recreate=recreate,
    )
    if not documents:
        return 0

    texts = [doc.page_content for doc in documents]
    dense_vecs, sparse_vecs = encoder.encode_documents(texts)
    points = build_qdrant_points(
        documents=documents,
        dense_vecs=dense_vecs,
        sparse_vecs=sparse_vecs,
    )
    for start in range(0, len(points), upsert_batch_size):
        batch = points[start : start + upsert_batch_size]
        client.upsert(collection_name=collection_name, points=batch)
    return len(points)

