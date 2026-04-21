"""
ingestion/vector_store/push_qdrant.py
================================================
Pushes NAMED VECTORS (dense + sparse) and metadata into Qdrant
using batch UPSERT operations.
"""

from __future__ import annotations

import logging
import uuid

from langchain_core.documents import Document
from qdrant_client import QdrantClient, models

logger = logging.getLogger(__name__)


class QdrantPusher:
    def __init__(self, client: QdrantClient, collection_name: str = "menu_index"):
        self.client = client
        self.collection_name = collection_name

    def push_batch(
        self,
        embed_results: list[tuple[Document, list[float], tuple[list[int], list[float]]]],
    ) -> None:
        """
        Takes (Document, dense_vector, (sparse_indices, sparse_values)) tuples
        and UPSERTs into Qdrant with named vectors.
        """
        logger.info(f"Đang đẩy {len(embed_results)} Vectors (dense+sparse) vào Qdrant...")
        points = []

        for doc, dense_vector, (sparse_indices, sparse_values) in embed_results:
            # Deterministic UUID for idempotent upsert
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, doc.metadata["id"]))

            payload = {
                "page_content": doc.page_content,
                "metadata": doc.metadata,
            }

            point = models.PointStruct(
                id=point_id,
                vector={
                    "dense": dense_vector,
                    "sparse": models.SparseVector(
                        indices=sparse_indices,
                        values=sparse_values,
                    ),
                },
                payload=payload,
            )
            points.append(point)

        if points:
            operation_info = self.client.upsert(
                collection_name=self.collection_name,
                points=points,
            )
            logger.info(f"✅ Hoàn tất Upsert (dense+sparse). Status: {operation_info.status}")
