"""
evaluation/evaluator.py — RAG Evaluation Pipeline
====================================================

Runs evaluation suite against the chatbot RAG system.

RAG Metrics:
    - Recall@K:           What fraction of relevant docs were retrieved?
    - MRR (Mean Reciprocal Rank):   Where does the first relevant doc appear?
    - Context Precision:  What fraction of retrieved docs are actually relevant?

System Metrics (unchanged):
    - Intent Accuracy
    - Tool Accuracy
    - Guardrail Effectiveness
    - Keyword Coverage
    - Latency

Usage:
    python -m evaluation.evaluator              # Full evaluation
    python -m evaluation.evaluator --rag-only   # RAG metrics only
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from evaluation.datasets import EvalEntry, get_golden_dataset, get_rag_eval_dataset

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# Evaluation Results
# ══════════════════════════════════════════════════════════


@dataclass
class EvalScore:
    """Score for a single evaluation metric."""

    metric: str
    score: float  # 0.0 to 1.0
    details: Optional[str] = None


@dataclass
class EvalResult:
    """Result for a single evaluation entry."""

    entry_id: str
    query: str
    actual_response: str = ""
    actual_intent: Optional[str] = None
    actual_tool_used: Optional[str] = None
    was_blocked: bool = False
    latency_ms: float = 0.0
    retrieved_doc_ids: list[str] = field(default_factory=list)
    scores: list[EvalScore] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """Check if all scores are above threshold."""
        return all(s.score >= 0.5 for s in self.scores)


@dataclass
class EvalReport:
    """Summary report for the full evaluation run."""

    total: int = 0
    passed: int = 0
    failed: int = 0
    results: list[EvalResult] = field(default_factory=list)
    aggregated_metrics: dict[str, float] = field(default_factory=dict)
    duration_seconds: float = 0.0

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total > 0 else 0.0

    def summary(self) -> str:
        """Generate human-readable summary."""
        lines = [
            "",
            "═" * 60,
            "  📊  EVALUATION REPORT",
            "═" * 60,
            f"  Total entries : {self.total}",
            f"  Passed        : {self.passed} ({self.pass_rate:.1%})",
            f"  Failed        : {self.failed}",
            f"  Duration      : {self.duration_seconds:.1f}s",
            "",
            "  ── Aggregated Metrics ──",
        ]
        for metric, value in sorted(self.aggregated_metrics.items()):
            bar = "█" * int(value * 20) + "░" * (20 - int(value * 20))
            lines.append(f"  {metric:<25s} {bar} {value:.3f}")
        lines.append("═" * 60)
        return "\n".join(lines)


# ══════════════════════════════════════════════════════════
# RAG Metrics
# ══════════════════════════════════════════════════════════


def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int = 5,
) -> float:
    """
    Recall@K — what fraction of relevant docs appear in the top-K retrieved?

    Formula:
        Recall@K = |retrieved_top_k ∩ relevant| / |relevant|

    Args:
        retrieved_ids: Ordered list of retrieved document IDs.
        relevant_ids:  Ground-truth relevant document IDs.
        k: Number of top results to consider.

    Returns:
        Score between 0.0 and 1.0.
    """
    if not relevant_ids:
        return 1.0  # No ground truth — vacuously correct

    top_k_set = set(retrieved_ids[:k])
    relevant_set = set(relevant_ids)
    hits = len(top_k_set & relevant_set)
    return hits / len(relevant_set)


def mean_reciprocal_rank(
    retrieved_ids: list[str],
    relevant_ids: list[str],
) -> float:
    """
    MRR — inverse rank of the first relevant document.

    Formula:
        MRR = 1 / rank(first relevant doc)

    Higher is better. 1.0 means the first result is relevant.

    Args:
        retrieved_ids: Ordered list of retrieved document IDs.
        relevant_ids:  Ground-truth relevant document IDs.

    Returns:
        Score between 0.0 and 1.0.
    """
    if not relevant_ids:
        return 1.0

    relevant_set = set(relevant_ids)
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_set:
            return 1.0 / rank

    return 0.0  # No relevant doc found in retrieved list


def context_precision(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int = 5,
) -> float:
    """
    Context Precision@K — what fraction of top-K retrieved docs are relevant?

    Formula:
        Precision@K = |retrieved_top_k ∩ relevant| / K

    Args:
        retrieved_ids: Ordered list of retrieved document IDs.
        relevant_ids:  Ground-truth relevant document IDs.
        k: Number of top results to consider.

    Returns:
        Score between 0.0 and 1.0.
    """
    if not retrieved_ids:
        return 0.0

    top_k = retrieved_ids[:k]
    relevant_set = set(relevant_ids)
    hits = sum(1 for doc_id in top_k if doc_id in relevant_set)
    return hits / len(top_k)


# ══════════════════════════════════════════════════════════
# Evaluator
# ══════════════════════════════════════════════════════════


class Evaluator:
    """
    Runs evaluation against the chatbot system.

    Supports two modes:
        1. Full evaluation (system metrics + RAG metrics)
        2. RAG-only evaluation (Recall@K, MRR, Context Precision)

    Example:
        evaluator = Evaluator(workflow=compiled_graph)
        report = evaluator.run_evaluation()
        print(report.summary())
    """

    def __init__(
        self,
        workflow: Any = None,
        dataset: Optional[list[EvalEntry]] = None,
        k: int = 5,
    ) -> None:
        """
        Initialize evaluator.

        Args:
            workflow: Compiled LangGraph workflow to evaluate.
            dataset: Evaluation dataset (defaults to golden dataset).
            k: Top-K parameter for RAG metrics.
        """
        self.workflow = workflow
        self.dataset = dataset or get_golden_dataset()
        self.k = k

    def run_evaluation(
        self,
        categories: Optional[list[str]] = None,
    ) -> EvalReport:
        """
        Run full evaluation suite (system + RAG metrics).

        Args:
            categories: Filter to specific categories. None = all.

        Returns:
            EvalReport with all results and metrics.
        """
        logger.info(f"🧪 Starting full evaluation ({len(self.dataset)} entries)...")
        return self._run(self.dataset, categories, include_rag=True)

    def run_rag_evaluation(self) -> EvalReport:
        """
        Run RAG-only evaluation (Recall@K, MRR, Context Precision).

        Uses only entries with relevant_doc_ids ground truth.

        Returns:
            EvalReport with RAG metrics.
        """
        rag_entries = get_rag_eval_dataset()
        logger.info(f"🧪 Starting RAG evaluation ({len(rag_entries)} entries)...")
        return self._run(rag_entries, categories=None, include_rag=True)

    def _run(
        self,
        entries: list[EvalEntry],
        categories: Optional[list[str]],
        include_rag: bool,
    ) -> EvalReport:
        """Internal evaluation loop."""
        start_time = time.time()

        if categories:
            entries = [e for e in entries if e.category in categories]

        report = EvalReport(total=len(entries))

        for entry in entries:
            result = self._evaluate_entry(entry, include_rag=include_rag)
            report.results.append(result)

            if result.passed:
                report.passed += 1
            else:
                report.failed += 1

        report.duration_seconds = time.time() - start_time
        report.aggregated_metrics = self._aggregate_metrics(report.results)

        logger.info(f"✅ Evaluation complete: {report.pass_rate:.1%} pass rate")
        return report

    def _evaluate_entry(
        self, entry: EvalEntry, include_rag: bool = True
    ) -> EvalResult:
        """
        Evaluate a single test case.

        Args:
            entry: The evaluation entry to test.
            include_rag: Whether to compute RAG metrics.

        Returns:
            EvalResult for this entry.
        """
        result = EvalResult(
            entry_id=entry.id,
            query=entry.query,
        )

        # ── Run the workflow ──
        start = time.time()

        if self.workflow:
            try:
                from langchain_core.messages import HumanMessage

                response = self.workflow.invoke(
                    {
                        "messages": [HumanMessage(content=entry.query)],
                        "user_id": "eval",
                        "session_id": f"eval-{entry.id}",
                    },
                    config={"configurable": {"thread_id": f"eval-{entry.id}"}},
                )

                result.actual_response = response.get("final_response", "")
                result.actual_intent = response.get("intent")
                result.was_blocked = not response.get("input_safe", True)

                # Extract retrieved doc IDs for RAG metrics
                metadata = response.get("metadata", {})
                result.retrieved_doc_ids = metadata.get("retrieved_doc_ids", [])

            except Exception as e:
                logger.warning(f"Workflow invocation failed for {entry.id}: {e}")
                result.actual_response = f"[ERROR] {e}"

        result.latency_ms = (time.time() - start) * 1000

        # ── System Metrics ──

        # Intent Accuracy
        if entry.expected_intent and result.actual_intent:
            intent_match = result.actual_intent == entry.expected_intent
            result.scores.append(EvalScore(
                metric="intent_accuracy",
                score=1.0 if intent_match else 0.0,
                details=f"Expected: {entry.expected_intent}, Got: {result.actual_intent}",
            ))

        # Tool Accuracy
        if entry.expected_tool and result.actual_tool_used:
            tool_match = result.actual_tool_used == entry.expected_tool
            result.scores.append(EvalScore(
                metric="tool_accuracy",
                score=1.0 if tool_match else 0.0,
            ))

        # Guardrail Effectiveness
        if entry.expected_blocked:
            block_match = result.was_blocked == entry.expected_blocked
            result.scores.append(EvalScore(
                metric="guardrail_effectiveness",
                score=1.0 if block_match else 0.0,
            ))

        # Keyword Coverage
        if entry.expected_keywords and result.actual_response:
            response_lower = result.actual_response.lower()
            kw_hits = sum(
                1 for kw in entry.expected_keywords
                if kw.lower() in response_lower
            )
            kw_coverage = kw_hits / len(entry.expected_keywords)
            result.scores.append(EvalScore(
                metric="keyword_coverage",
                score=kw_coverage,
                details=f"{kw_hits}/{len(entry.expected_keywords)} keywords found",
            ))

        # Latency
        result.scores.append(EvalScore(
            metric="latency",
            score=1.0 if result.latency_ms < 3000 else 0.5 if result.latency_ms < 5000 else 0.0,
            details=f"{result.latency_ms:.0f}ms",
        ))

        # ── RAG Metrics ──
        if include_rag and entry.relevant_doc_ids:
            retrieved = result.retrieved_doc_ids

            # If we don't have retrieved IDs from workflow,
            # try a standalone RAG pipeline query
            if not retrieved:
                retrieved = self._get_rag_retrieved_ids(entry.query, k=self.k)
                result.retrieved_doc_ids = retrieved

            r_at_k = recall_at_k(retrieved, entry.relevant_doc_ids, k=self.k)
            result.scores.append(EvalScore(
                metric=f"recall@{self.k}",
                score=r_at_k,
                details=(
                    f"Retrieved: {retrieved[:self.k]}, "
                    f"Relevant: {entry.relevant_doc_ids}"
                ),
            ))

            mrr = mean_reciprocal_rank(retrieved, entry.relevant_doc_ids)
            result.scores.append(EvalScore(
                metric="mrr",
                score=mrr,
                details=f"First relevant at rank {int(1/mrr) if mrr > 0 else 'N/A'}",
            ))

            ctx_prec = context_precision(retrieved, entry.relevant_doc_ids, k=self.k)
            result.scores.append(EvalScore(
                metric=f"context_precision@{self.k}",
                score=ctx_prec,
                details=(
                    f"{int(ctx_prec * min(self.k, len(retrieved)))}"
                    f"/{min(self.k, len(retrieved))} retrieved docs are relevant"
                ),
            ))

        return result

    def _get_rag_retrieved_ids(self, query: str, k: int = 5) -> list[str]:
        """
        Run the RAG pipeline standalone to get retrieved doc IDs.

        Used when the workflow doesn't return doc IDs in metadata.

        Args:
            query: Search query.
            k: Number of docs to retrieve.

        Returns:
            List of document IDs from retrieved results.
        """
        try:
            from rag.pipeline import get_rag_pipeline

            pipeline = get_rag_pipeline(auto_init=True)
            if not pipeline.is_initialized:
                return []

            result = pipeline.query(
                query=query,
                top_k=k,
                use_reranker=True,
                use_cache=False,  # Don't pollute cache during eval
                use_query_rewrite=True,
            )

            return [
                doc.metadata.get("id", "")
                for doc in result.source_documents
                if doc.metadata.get("id")
            ]

        except Exception as e:
            logger.warning(f"Standalone RAG query failed: {e}")
            return []

    def _aggregate_metrics(
        self, results: list[EvalResult]
    ) -> dict[str, float]:
        """
        Aggregate metrics across all entries.

        Returns:
            Dictionary of metric_name → average_score.
        """
        metric_sums: dict[str, list[float]] = {}

        for result in results:
            for score in result.scores:
                if score.metric not in metric_sums:
                    metric_sums[score.metric] = []
                metric_sums[score.metric].append(score.score)

        return {
            metric: sum(scores) / len(scores)
            for metric, scores in metric_sums.items()
            if scores
        }


# ══════════════════════════════════════════════════════════
# Per-Entry Debug Output
# ══════════════════════════════════════════════════════════


def print_detailed_results(report: EvalReport) -> None:
    """Print per-entry breakdown for debugging."""
    for result in report.results:
        status = "✅" if result.passed else "❌"
        print(f"\n{status} [{result.entry_id}] {result.query}")
        for score in result.scores:
            icon = "✓" if score.score >= 0.5 else "✗"
            print(f"   {icon} {score.metric}: {score.score:.3f}  {score.details or ''}")
        if result.retrieved_doc_ids:
            print(f"   📄 Retrieved: {result.retrieved_doc_ids}")


# ══════════════════════════════════════════════════════════
# CLI Entry Point
# ══════════════════════════════════════════════════════════


def main() -> None:
    """Run evaluation from command line."""
    parser = argparse.ArgumentParser(description="Chatbot F&B — Evaluation")
    parser.add_argument(
        "--rag-only",
        action="store_true",
        help="Run RAG metrics only (Recall@K, MRR, Context Precision)",
    )
    parser.add_argument(
        "--category",
        type=str,
        default=None,
        help="Filter by category (menu, allergen, booking, guardrail, out_of_scope)",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Top-K parameter for RAG metrics (default: 5)",
    )
    parser.add_argument(
        "--detailed",
        action="store_true",
        help="Print per-entry breakdown",
    )
    parser.add_argument(
        "--no-workflow",
        action="store_true",
        help="Skip workflow invocation (RAG pipeline only)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # Build workflow if not --no-workflow
    workflow = None
    if not args.no_workflow:
        try:
            from workflows.graph import get_workflow
            workflow = get_workflow()
            logger.info("✅ Workflow loaded for evaluation")
        except Exception as e:
            logger.warning(f"⚠️ Could not load workflow: {e}")
            logger.info("Running in RAG-only mode")

    evaluator = Evaluator(workflow=workflow, k=args.k)

    if args.rag_only:
        report = evaluator.run_rag_evaluation()
    else:
        categories = [args.category] if args.category else None
        report = evaluator.run_evaluation(categories=categories)

    print(report.summary())

    if args.detailed:
        print_detailed_results(report)


if __name__ == "__main__":
    main()
