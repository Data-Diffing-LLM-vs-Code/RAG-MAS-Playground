from abc import ABC, abstractmethod
from dataclasses import dataclass
import re

from langchain_core.documents import Document
from qdrant_client import QdrantClient, models

from .embedding import BaseHybridEncoder


def _normalize_xpath(xpath: str) -> str:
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


def _build_hybrid_prefetches(
    dense_vec: list[float],
    sparse_vec: models.SparseVector,
    limit: int,
    query_filter: models.Filter | None,
) -> list[models.Prefetch]:
    return [
        models.Prefetch(
            query=dense_vec,
            using="dense",
            limit=limit,
            filter=query_filter,
        ),
        models.Prefetch(
            query=sparse_vec,
            using="sparse",
            limit=limit,
            filter=query_filter,
        ),
    ]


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
        encoder: BaseHybridEncoder,
        top_k: int = 10,
        doc_id: str | None = None,
    ) -> list[Document]:
        """Retrieve candidate XML chunks from Qdrant for a query document."""


@dataclass
class HybridRetriever(BaseRetriever):
    """Dense + sparse RRF hybrid retriever without structural filtering/boosting."""

    prefetch_limit: int = 30

    def retrieve(
        self,
        query_doc: Document,
        client: QdrantClient,
        collection_name: str,
        encoder: BaseHybridEncoder,
        top_k: int = 10,
        doc_id: str | None = None,
    ) -> list[Document]:
        dense_vec, sparse_vec = encoder.encode_query(query_doc.page_content)
        doc_filter = _build_doc_id_filter(doc_id)

        response = client.query_points(
            collection_name=collection_name,
            prefetch=_build_hybrid_prefetches(dense_vec, sparse_vec, self.prefetch_limit, doc_filter),
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )
        return _points_to_documents(response.points)


@dataclass
class HierarchicalRetriever(BaseRetriever):
    """Hybrid RRF retriever with XML depth/parent filtering and structural score boosting."""

    prefetch_limit: int = 30
    depth_tolerance: int = 1
    strict_parent: bool = False
    depth_boost: float = 0.20
    parent_boost: float = 0.25
    xpath_boost: float = 0.15

    def retrieve(
        self,
        query_doc: Document,
        client: QdrantClient,
        collection_name: str,
        encoder: BaseHybridEncoder,
        top_k: int = 10,
        doc_id: str | None = None,
    ) -> list[Document]:
        dense_vec, sparse_vec = encoder.encode_query(query_doc.page_content)
        doc_filter = _build_doc_id_filter(doc_id)

        meta = query_doc.metadata or {}
        raw_depth = meta.get("depth")
        target_depth = int(raw_depth) if raw_depth is not None else None
        target_parent = meta.get("parent")
        raw_xpath = meta.get("xpath")
        normalized_xpath = _normalize_xpath(raw_xpath) if raw_xpath else None

        must_conditions = list(doc_filter.must) if doc_filter else []

        if target_depth is not None:
            must_conditions.append(
                models.FieldCondition(
                    key="metadata.depth",
                    range=models.Range(
                        gte=max(0, target_depth - self.depth_tolerance),
                        lte=target_depth + self.depth_tolerance,
                    ),
                )
            )

        if self.strict_parent and target_parent:
            must_conditions.append(
                models.FieldCondition(
                    key="metadata.parent",
                    match=models.MatchValue(value=target_parent),
                )
            )

        structural_filter = models.Filter(must=must_conditions) if must_conditions else None

        score_terms: list = ["$score"]

        if target_depth is not None and self.depth_boost > 0:
            score_terms.append(
                models.MultExpression(
                    mult=[
                        self.depth_boost,
                        models.FieldCondition(
                            key="metadata.depth",
                            match=models.MatchValue(value=target_depth),
                        ),
                    ]
                )
            )

        if target_parent and not self.strict_parent and self.parent_boost > 0:
            score_terms.append(
                models.MultExpression(
                    mult=[
                        self.parent_boost,
                        models.FieldCondition(
                            key="metadata.parent",
                            match=models.MatchValue(value=target_parent),
                        ),
                    ]
                )
            )

        if normalized_xpath and self.xpath_boost > 0:
            score_terms.append(
                models.MultExpression(
                    mult=[
                        self.xpath_boost,
                        models.FieldCondition(
                            key="metadata.xpath",
                            match=models.MatchText(text=normalized_xpath),
                        ),
                    ]
                )
            )

        def _run_query(active_filter: models.Filter | None):
            hybrid_prefetches = _build_hybrid_prefetches(
                dense_vec, sparse_vec, self.prefetch_limit, active_filter
            )
            if len(score_terms) > 1:
                rrf_prefetch = models.Prefetch(
                    prefetch=hybrid_prefetches,
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                    limit=self.prefetch_limit,
                )
                return client.query_points(
                    collection_name=collection_name,
                    prefetch=[rrf_prefetch],
                    query=models.FormulaQuery(formula=models.SumExpression(sum=score_terms)),
                    limit=top_k,
                    with_payload=True,
                )

            return client.query_points(
                collection_name=collection_name,
                prefetch=hybrid_prefetches,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=top_k,
                with_payload=True,
            )

        response = _run_query(structural_filter)
        if not response.points and structural_filter != doc_filter:
            response = _run_query(doc_filter)

        return _points_to_documents(response.points)
