"""
ingestion/processing/normalize_menu.py
================================================
Normalizes raw data from Google Sheets into standard Python types.
Validates required fields.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

class DataNormalizer:
    
    @staticmethod
    def normalize(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Sanitizes and normalizes raw dictionary records.
        - Parses strings to integers for `price`.
        - Normalizes boolean strings like 'TRUE' or '1' to python backend `bool`.
        """
        logger.info(f"Bắt đầu chuẩn hóa {len(records)} records...")
        normalized = []
        
        for idx, row in enumerate(records):
            try:
                # Basic required fields validation
                if not row.get("id") or not row.get("name"):
                    logger.warning(f"Dòng {idx} bị thiếu ID hoặc Name. Bỏ qua.")
                    continue
                    
                # Normalize Price
                raw_price = str(row.get("price", "0")).replace(",", "").replace(".", "")
                price = int(raw_price) if raw_price.isdigit() else 0
                
                # Normalize Availability
                raw_avail = str(row.get("available", "True")).strip().lower()
                available = raw_avail in ["true", "1", "yes", "có"]
                
                # Normalize Allergens
                raw_allergens = str(row.get("allergens", "")).strip()
                allergens = [a.strip().lower() for a in raw_allergens.split(",") if a.strip()] if raw_allergens else []
                
                # Normalize Vegetarian
                raw_veg = str(row.get("is_vegetarian", "False")).strip().lower()
                is_vegetarian = raw_veg in ["true", "1", "yes", "có"]
                
                item = {
                    "id": str(row.get("id")).strip(),
                    "name": str(row.get("name")).strip(),
                    "category": str(row.get("category", "Uncategorized")).strip(),
                    "price": price,
                    "description": str(row.get("description", "")).strip(),
                    "available": available,
                    "allergens": allergens,
                    "is_vegetarian": is_vegetarian
                }
                normalized.append(item)
                
            except Exception as e:
                logger.warning(f"Lỗi chuẩn hóa dòng {idx}: {e}")
                
        logger.info(f"✅ Chuẩn hóa thành công {len(normalized)}/{len(records)} records")
        return normalized
