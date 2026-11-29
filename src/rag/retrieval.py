from abc import ABC, abstractmethod
from dataclasses import dataclass
import re

from langchain_core.documents import Document
from qdrant_client import QdrantClient, models

from .config import RETRIEVAL_TOP_K
from .embedding import BaseEncoder


def _normalize_xpath(xpath: str) -> str:
    """Strip positional indices like [1] so XPaths match across structural shifts."""
    return re.sub(r"\[\d+\]", "", xpath).strip()


def _build_doc_id_filter(doc_id: str | None) -> models.Filter | None:
    if not doc_id:
        return None
    return models.Filter(
        must=[
            models.FieldCondition(
                key="metadata.doc_id",
                match=models.MatchValue(value=doc_id),
            )
        ]
    )


def _query_qdrant(
    client: QdrantClient,
    collection_name: str,
    dense_vec: list[float],
    sparse_vec: models.SparseVector,
    limit: int,
    query_filter: models.Filter | None,
):
    """Run hybrid RRF search combining dense and sparse vectors."""
    prefetch_limit = max(limit * 2, 30)
    return client.query_points(
        collection_name=collection_name,
        prefetch=[
            models.Prefetch(query=dense_vec, using="dense", limit=prefetch_limit, filter=query_filter),
            models.Prefetch(query=sparse_vec, using="sparse", limit=prefetch_limit, filter=query_filter),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=limit,
        with_payload=True,
    )


def _points_to_documents(points) -> list[Document]:
    return [
        Document(
            id=str(point.id),
            page_content=point.payload["page_content"],
            metadata={
                **point.payload.get("metadata", {}),
                "score": point.score,
            },
        )
        for point in points
    ]


class BaseRetriever(ABC):
    """Abstract base class for Qdrant XML chunk retrieval strategies."""

    @abstractmethod
    def retrieve(
        self,
        query_doc: Document,
        client: QdrantClient,
        collection_name: str,
        encoder: BaseEncoder,
        top_k: int = RETRIEVAL_TOP_K,
        doc_id: str | None = None,
    ) -> list[Document]:
        """Retrieve up to top_k candidate XML chunks from Qdrant."""


@dataclass
class VectorRetriever(BaseRetriever):
    """Pure vector search without hierarchical metadata pre-filtering."""

    def retrieve(
        self,
        query_doc: Document,
        client: QdrantClient,
        collection_name: str,
        encoder: BaseEncoder,
        top_k: int = RETRIEVAL_TOP_K,
        doc_id: str | None = None,
    ) -> list[Document]:
        dense_vec, sparse_vec = encoder.encode_query(query_doc.page_content)
        doc_filter = _build_doc_id_filter(doc_id)
        response = _query_qdrant(client, collection_name, dense_vec, sparse_vec, top_k, doc_filter)
        return _points_to_documents(response.points)


@dataclass
class HierarchicalRetriever(BaseRetriever):
    """Vector search pre-filtered by XML hierarchy metadata (parent, xpath, depth)."""

    filter_parent: bool = True
    filter_xpath: bool = True
    depth_tolerance: int | None = 1

    def _build_hierarchical_filter(
        self,
        query_doc: Document,
        doc_filter: models.Filter | None,
    ) -> models.Filter | None:
        meta = query_doc.metadata or {}
        must = list(doc_filter.must) if doc_filter else []

        parent = meta.get("parent")
        if self.filter_parent and parent:
            must.append(
                models.FieldCondition(
                    key="metadata.parent",
                    match=models.MatchValue(value=parent),
                )
            )

        xpath = meta.get("xpath")
        if self.filter_xpath and xpath:
            must.append(
                models.FieldCondition(
                    key="metadata.xpath",
                    match=models.MatchText(text=_normalize_xpath(xpath)),
                )
            )

        depth = meta.get("depth")
        if self.depth_tolerance is not None and depth is not None:
            target_depth = int(depth)
            must.append(
                models.FieldCondition(
                    key="metadata.depth",
                    range=models.Range(
                        gte=max(0, target_depth - self.depth_tolerance),
                        lte=target_depth + self.depth_tolerance,
                    ),
                )
            )

        return models.Filter(must=must) if must else None

    def retrieve(
        self,
        query_doc: Document,
        client: QdrantClient,
        collection_name: str,
        encoder: BaseEncoder,
        top_k: int = RETRIEVAL_TOP_K,
        doc_id: str | None = None,
    ) -> list[Document]:
        dense_vec, sparse_vec = encoder.encode_query(query_doc.page_content)
        doc_filter = _build_doc_id_filter(doc_id)
        hierarchical_filter = self._build_hierarchical_filter(query_doc, doc_filter)

        response = _query_qdrant(client, collection_name, dense_vec, sparse_vec, top_k, hierarchical_filter)
        if not response.points and hierarchical_filter != doc_filter:
            response = _query_qdrant(client, collection_name, dense_vec, sparse_vec, top_k, doc_filter)

        return _points_to_documents(response.points)
