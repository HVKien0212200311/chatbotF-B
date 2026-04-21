"""
ingestion/vector_store/qdrant_client.py
================================================
Manages the connection and collection lifecycle for Qdrant.
Creates collection with NAMED VECTORS (dense + sparse) for hybrid search.
"""

from __future__ import annotations

import logging
from typing import Optional

from qdrant_client import QdrantClient, models

logger = logging.getLogger(__name__)

# Constants
COLLECTION_NAME = "menu_index"
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


class QdrantManager:
    def __init__(self, path: Optional[str] = None):
        """
        Initializes a Qdrant client connection.
        If `path` is provided, stores data locally in that directory.
        Otherwise falls back to `:memory:`.
        """
        if path:
            self.client = QdrantClient(path=path)
            logger.info(f"Kết nối tới Qdrant Vector DataBase. Chế độ: Local Disk ({path})")
        else:
            self.client = QdrantClient(location=":memory:")
            logger.info("Kết nối tới Qdrant Vector DataBase. Chế độ: Memory")

    def ensure_collection_exists(self, vector_size: int) -> None:
        """
        Creates 'menu_index' collection with NAMED VECTORS:
          - 'dense': standard embedding vector (Cosine distance)
          - 'sparse': sparse BM25-style vector for keyword matching
        
        If the collection already exists, it is RECREATED to ensure
        the schema matches (safe for dev; in prod use migration logic).
        """
        collections = [c.name for c in self.client.get_collections().collections]

        if COLLECTION_NAME in collections:
            logger.info(f"Collection '{COLLECTION_NAME}' đã tồn tại. Xóa để tạo lại schema mới...")
            self.client.delete_collection(collection_name=COLLECTION_NAME)

        logger.info(
            f"Đang tạo Collection '{COLLECTION_NAME}' với Named Vectors "
            f"(dense={vector_size}d + sparse)..."
        )
        self.client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    index=models.SparseIndexParams(on_disk=False),
                )
            },
        )
        logger.info(f"✅ Tạo thành công Collection '{COLLECTION_NAME}' (dense + sparse).")

    def get_client(self) -> QdrantClient:
        return self.client
