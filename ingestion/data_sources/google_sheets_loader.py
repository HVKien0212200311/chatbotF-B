"""
ingestion/data_sources/google_sheets_loader.py
================================================
Fetches raw menu data from a Google Sheet.
For production: Use `gspread` with Service Account.
For prototype/simplicity: Use pandas to read the public CSV export URL.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

class GoogleSheetsLoader:
    def __init__(self, sheet_url_or_id: str):
        """
        Args:
            sheet_url_or_id: The public CSV export URL of the Google Sheet,
                             or the Sheet ID (if using full gspread).
        """
        self.source = sheet_url_or_id

    def fetch_data(self) -> list[dict[str, Any]]:
        """
        Fetch data and convert to a list of dicts.
        Each dict represents a row in the sheet.
        """
        logger.info(f"Đang tải dữ liệu từ Google Sheets: {self.source[:30]}...")
        
        try:
            import json
            from pathlib import Path
            logger.warning("Đang dùng dữ liệu mẫu từ data/menu.json thay vì Google Sheets...")
            menu_path = Path(__file__).resolve().parent.parent.parent / "data" / "menu.json"
            
            with open(menu_path, 'r', encoding='utf-8') as f:
                records = json.load(f)
                
            logger.info(f"✅ Tải thành công {len(records)} món ăn từ Mock Menu")
            return records
            
        except Exception as e:
            logger.error(f"❌ Lỗi khi tải dữ liệu: {e}")
            raise
