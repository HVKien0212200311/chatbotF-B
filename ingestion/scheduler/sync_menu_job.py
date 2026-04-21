"""
ingestion/scheduler/sync_menu_job.py
================================================
Runs the synchronization process every N hours.
Example uses schedule package (lightweight daemon).
Production might use APScheduler or Celery worker tasks.
"""

from __future__ import annotations

import logging
import time
import sys
from pathlib import Path

# Fix sys path for relative imports
root_dir = Path(__file__).resolve().parent.parent.parent
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))

import schedule
from ingestion.pipeline import run_ingestion_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(message)s")
logger = logging.getLogger("Scheduler")

def job():
    """
    Task triggered by schedule.
    """
    logger.info("🕒 Kích hoạt Task Đồng Bộ Menu (Cron Job)...")
    try:
        run_ingestion_pipeline()
    except Exception as e:
        logger.error(f"Task đồng bộ gặp lỗi: {e}")

def main():
    """
    Starts the long-running scheduler daemon.
    """
    logger.info("🚀 Data Ingestion Scheduler Worker bắt đầu hoạt động.")
    
    # Run once immediately on startup
    job()
    
    # Schedule every 6 hours
    schedule.every(6).hours.do(job)
    
    logger.info("Đã lên lịch chạy tự động mỗi 6 tiểng. Nhấn Ctrl+C để ngừng.")
    
    # Simple Event Loop
    try:
        while True:
            schedule.run_pending()
            time.sleep(60) # Wake up every 1 min to check schedules
    except KeyboardInterrupt:
        logger.info("🛑 Đã dừng Scheduler.")

if __name__ == "__main__":
    # Note: Requires `pip install schedule`
    main()
