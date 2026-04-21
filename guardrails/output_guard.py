"""
guardrails/output_guard.py — Output Guardrails
=================================================

Validates generated output before returning to the user.

Checks:
    1. Hallucination detection (response vs. retrieved context)
    2. PII leakage prevention
    3. Response quality validation
    4. Content safety check

Design:
    - Runs after response generation
    - Can modify the response (e.g., mask PII) or block it entirely
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from guardrails.validators import ValidationResult, detect_pii, mask_pii

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# Output Guard
# ══════════════════════════════════════════════════════════


class OutputGuard:
    """
    Output safety guardrail.

    Validates generated responses for:
        - Hallucination (claims not grounded in context)
        - PII leakage (personal data in response)
        - Content quality (minimum length, coherence)

    Example:
        guard = OutputGuard()
        result = guard.check(response, context)
        if not result.is_safe:
            return fallback_response
    """

    def __init__(
        self,
        enable_hallucination_check: bool = True,
        enable_pii_check: bool = True,
        llm: Any = None,
    ) -> None:
        """
        Initialize output guard.

        Args:
            enable_hallucination_check: Enable LLM-based hallucination detection.
            enable_pii_check: Enable PII detection and masking.
            llm: Language model for hallucination checks.
        """
        self.enable_hallucination_check = enable_hallucination_check
        self.enable_pii_check = enable_pii_check
        self.llm = llm

    def check(
        self,
        response: str,
        context: str = "",
    ) -> ValidationResult:
        """
        Run all output validation checks.

        Args:
            response: Generated response text.
            context: Retrieved context used to generate the response.

        Returns:
            ValidationResult — is_safe=True if all checks pass.
        """
        logger.info(f"Output guard checking response ({len(response)} chars)...")

        # ── Step 1: Basic Quality Check ──
        quality_result = self._check_response_quality(response)
        if not quality_result.is_safe:
            logger.warning(f"Output guard BLOCKED (quality): {quality_result.reason}")
            return quality_result

        # ── Step 2: PII Check ──
        if self.enable_pii_check:
            pii_result = self._check_pii(response)
            if not pii_result.is_safe:
                logger.warning(f"Output guard WARNING (PII): {pii_result.reason}")
                # Don't block — mask PII instead
                # The caller should use get_safe_response() to get masked version

        # ── Step 3: Hallucination Check ──
        if self.enable_hallucination_check and context and self.llm:
            hallucination_result = self._check_hallucination(response, context)
            if not hallucination_result.is_safe:
                logger.warning(
                    f"Output guard BLOCKED (hallucination): {hallucination_result.reason}"
                )
                return hallucination_result

        logger.info("Output guard ✅ PASSED")
        return ValidationResult(is_safe=True, check_name="output_guard")

    def get_safe_response(self, response: str) -> str:
        """
        Get a PII-masked version of the response.

        Args:
            response: Original response text.

        Returns:
            Response with PII masked.
        """
        return mask_pii(response)

    def _check_response_quality(self, response: str) -> ValidationResult:
        """
        Basic quality checks on the response.

        Args:
            response: Generated response.

        Returns:
            ValidationResult.
        """
        if not response or len(response.strip()) < 5:
            return ValidationResult(
                is_safe=False,
                reason="Response is too short or empty",
                check_name="response_quality",
            )

        if len(response) > 5000:
            return ValidationResult(
                is_safe=False,
                reason="Response exceeds maximum length (5000 chars)",
                check_name="response_quality",
            )

        return ValidationResult(is_safe=True, check_name="response_quality")

    def _check_pii(self, response: str) -> ValidationResult:
        """
        Detect PII in the response.

        Args:
            response: Generated response.

        Returns:
            ValidationResult.
        """
        pii_items = detect_pii(response)
        if pii_items:
            pii_types = [item["type"] for item in pii_items]
            return ValidationResult(
                is_safe=False,
                reason=f"PII detected: {', '.join(pii_types)}",
                check_name="pii_check",
            )
        return ValidationResult(is_safe=True, check_name="pii_check")

    def _check_hallucination(
        self,
        response: str,
        context: str,
    ) -> ValidationResult:
        """
        Check if the response is grounded in the provided context.

        Uses LLM as a judge to detect hallucinated claims.

        Args:
            response: Generated response.
            context: Retrieved RAG context.

        Returns:
            ValidationResult.
        """
        # TODO: Implement LLM-based hallucination detection
        # from agents.prompts import OUTPUT_HALLUCINATION_PROMPT
        # prompt = OUTPUT_HALLUCINATION_PROMPT.format(
        #     context=context, response=response
        # )
        # result = self.llm.invoke(prompt)
        # Parse JSON result for is_grounded flag

        return ValidationResult(is_safe=True, check_name="hallucination_check")
