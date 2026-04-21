"""
ingestion/pipeline.py
================================================
Central Pipeline Orchestrator.
1. Load data from Google Sheets API
2. Normalize Schema
3. Chunk into Text + Metadata Payload
4. Generate Vector Embeddings (via Langchain Embeddings)
5. Push to Qdrant (UPSERT)
"""

from __future__ import annotations

import logging
import sys

# Add project root to sys path if running standalone
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
    
from app.config import get_settings

from ingestion.data_sources.google_sheets_loader import GoogleSheetsLoader
from ingestion.processing.normalize_menu import DataNormalizer
from ingestion.processing.chunk_menu import MenuChunker
from ingestion.embedding.embed_menu import EmbeddingService
from ingestion.vector_store.qdrant_client import QdrantManager
from ingestion.vector_store.push_qdrant import QdrantPusher

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# CONFIGURATION
# Prototype: Using a Public CSV URL of a Google Sheet as demo
GOOGLE_SHEET_URL = "https://docs.google.com/spreadsheets/d/1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms/export?format=csv"

def run_ingestion_pipeline() -> None:
    """
    Main execution function of Data Ingestion Workflow.
    """
    logger.info("============== BẮT ĐẦU PIPELINE INGESTION MENU ==============")
    try:
        # Step 1: Extract
        loader = GoogleSheetsLoader(sheet_url_or_id=GOOGLE_SHEET_URL)
        raw_data = loader.fetch_data()
        
        # Step 2: Transform (Normalize)
        normalizer = DataNormalizer()
        normalized_data = normalizer.normalize(raw_data)
        
        # Step 3: Transform (Chunking)
        chunker = MenuChunker()
        documents = chunker.chunk(normalized_data)
        
        if not documents:
            logger.warning("Không có dữ liệu hợp lệ để đẩy vào DB! Kết thúc Pipeline.")
            return

        # Step 4: Embedding
        embedder = EmbeddingService()
        embedded_results = embedder.embed(documents)
        vector_size = embedder.manager.dimension

        # Step 5: Load (Push to Qdrant Vector DB)
        settings = get_settings()
        qdrant_manager = QdrantManager(path=settings.qdrant_path)
        qdrant_manager.ensure_collection_exists(vector_size=vector_size)
        
        pusher = QdrantPusher(
            client=qdrant_manager.get_client(),
            collection_name="menu_index"
        )
        pusher.push_batch(embedded_results)
        
        logger.info("=========== HOÀN TẤT ĐỒNG BỘ DỮ LIỆU THÀNH CÔNG ===========")
        
    except Exception as e:
        logger.error(f"❌ PIPELINE INGESTION THẤT BẠI: {e}")
        raise

if __name__ == "__main__":
    run_ingestion_pipeline()
