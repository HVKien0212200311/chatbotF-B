"""
tests/test_rag.py — RAG Pipeline Tests
=========================================

Tests for RAG pipeline components.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest


class TestMenuDataLoader:
    """Test menu data loading."""

    def test_load_menu_documents(self):
        """Should load and parse menu.json."""
        from rag.vector_store import load_menu_documents

        docs = load_menu_documents("data/menu.json")
        assert len(docs) > 0
        assert docs[0].page_content  # Should have content
        assert docs[0].metadata  # Should have metadata

    def test_menu_document_has_required_metadata(self):
        """Each menu document should have expected metadata fields."""
        from rag.vector_store import load_menu_documents

        docs = load_menu_documents("data/menu.json")
        for doc in docs:
            assert "name" in doc.metadata
            assert "category" in doc.metadata
            assert "price" in doc.metadata
            assert "allergens" in doc.metadata

    def test_menu_data_file_exists(self):
        """Menu data file should exist."""
        assert Path("data/menu.json").exists()

    def test_menu_data_is_valid_json(self):
        """Menu data should be valid JSON."""
        with open("data/menu.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        assert isinstance(data, list)
        assert len(data) > 0


class TestRetrievalResult:
    """Test RetrievalResult dataclass."""

    def test_empty_result(self):
        """Empty result should report is_empty."""
        from rag.retriever import RetrievalResult

        result = RetrievalResult()
        assert result.is_empty is True

    def test_context_string_with_docs(self):
        """Context string should format documents."""
        from langchain_core.documents import Document
        from rag.retriever import RetrievalResult

        result = RetrievalResult(
            documents=[
                Document(page_content="Phở Bò: 75,000 VND"),
                Document(page_content="Bún Chả: 65,000 VND"),
            ],
            query="test",
        )
        context = result.get_context_string()
        assert "Phở Bò" in context
        assert "Bún Chả" in context

    def test_context_string_empty(self):
        """Empty result should return appropriate message."""
        from rag.retriever import RetrievalResult

        result = RetrievalResult()
        context = result.get_context_string()
        assert "không tìm thấy" in context.lower()


class TestRAGResult:
    """Test RAGResult dataclass."""

    def test_formatted_context_with_docs(self):
        """Should format source documents."""
        from langchain_core.documents import Document
        from rag.pipeline import RAGResult

        result = RAGResult(
            source_documents=[
                Document(page_content="Phở Bò: 75,000 VND"),
            ],
            reranked_scores=[0.95],
        )
        formatted = result.formatted_context
        assert "Phở Bò" in formatted

    def test_formatted_context_empty(self):
        """Empty source docs should return appropriate message."""
        from rag.pipeline import RAGResult

        result = RAGResult()
        formatted = result.formatted_context
        assert "không tìm thấy" in formatted.lower()


class TestEvalDataset:
    """Test evaluation dataset."""

    def test_golden_dataset_loads(self):
        """Golden dataset should load without errors."""
        from evaluation.datasets import get_golden_dataset

        dataset = get_golden_dataset()
        assert len(dataset) > 0

    def test_dataset_categories(self):
        """Dataset should have all expected categories."""
        from evaluation.datasets import get_dataset_summary

        summary = get_dataset_summary()
        assert "menu" in summary
        assert "allergen" in summary
        assert "booking" in summary
        assert "out_of_scope" in summary
        assert "guardrail" in summary

    def test_all_entries_have_required_fields(self):
        """All entries should have id, query, category, expected_intent."""
        from evaluation.datasets import get_golden_dataset

        for entry in get_golden_dataset():
            assert entry.id
            assert entry.category
            assert entry.expected_intent
