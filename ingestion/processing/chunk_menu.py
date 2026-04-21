"""
ingestion/processing/chunk_menu.py
================================================
Prepares normalized records for Embedding and Vector Database Storage.
Creates `page_content` text and separates `metadata` explicitly.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

class MenuChunker:
    
    @staticmethod
    def chunk(normalized_records: list[dict[str, Any]]) -> list[Document]:
        """
        Converts normalized dicts into LangChain Documents.
        
        The `page_content` must capture semantics for the Embedding Model.
        The `metadata` must capture structured values for Qdrant filtering.
        """
        logger.info("Đang tạo Chunks (Documents) cho RAG...")
        documents = []
        
        for record in normalized_records:
            # Bỏ qua các món không available để tiết kiệm dung lượng 
            # (hoặc có quyết định nạp hết và lọc bằng metadata filter lúc truy vấn)
            # Ở đây ta nạp hết nhưng giữ trường `availability` trong metadata.
            
            # --- TẠO SEMANTIC CHUNK TỐT NHẤT CHO RAG ---
            allergens_text = ", ".join(record['allergens']) if record['allergens'] else "Không"
            veg_text = "Có" if record['is_vegetarian'] else "Không"
            
            page_content = (
                f"Tên món: {record['name']}\n"
                f"Phân loại: {record['category']}\n"
                f"Thay/Thuần chay: {veg_text}\n"
                f"Dị ứng/Thành phần cảnh báo: {allergens_text}\n"
                f"Giá tiền: {record['price']:,} VND\n"
                f"Mô tả: {record['description']}"
            )
            
            # --- METADATA (DÀNH CHO QDRANT FILTERING) ---
            metadata = {
                "id": record["id"],
                "name": record["name"],
                "category": record["category"],
                "price": record["price"],
                "is_available": record["available"],
                "allergens": record["allergens"],
                "is_vegetarian": record["is_vegetarian"]
            }
            
            doc = Document(page_content=page_content, metadata=metadata)
            documents.append(doc)
            
        logger.info(f"✅ Đã đóng gói {len(documents)} context chunks")
        return documents
