"""
guardrails/input_guard.py — Input Guardrails
===============================================

Validates user input before it enters the processing pipeline.

Checks (in order):
    1. Text sanitization
    2. Length validation
    3. Prompt injection detection (regex)
    4. Prompt injection detection (LLM-based, optional)
    5. Toxic content filter

Design:
    - Pipeline of checks, fails fast on first violation
    - Each check returns a ValidationResult
    - Configurable: can enable/disable individual checks
"""

from __future__ import annotations

import logging
from typing import Any

from guardrails.validators import (
    ValidationResult,
    check_prompt_injection,
    check_text_length,
    sanitize_input,
)

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# Input Guard
# ══════════════════════════════════════════════════════════


class InputGuard:
    """
    Input safety guardrail.

    Runs a pipeline of checks on user input.
    Returns early on first failed check.

    Example:
        guard = InputGuard()
        result = guard.check("Phở bò giá bao nhiêu?")
        if not result.is_safe:
            return f"Blocked: {result.reason}"
    """

    def __init__(
        self,
        max_length: int = 2000,
        enable_llm_check: bool = False,
        llm: Any = None,
    ) -> None:
        """
        Initialize input guard.

        Args:
            max_length: Maximum allowed input length.
            enable_llm_check: Enable LLM-based injection detection.
            llm: Language model for LLM-based checks.
        """
        self.max_length = max_length
        self.enable_llm_check = enable_llm_check
        self.llm = llm

    def check(self, text: str) -> ValidationResult:
        """
        Run all input validation checks.

        Args:
            text: Raw user input text.

        Returns:
            ValidationResult — is_safe=True if all checks pass.
        """
        logger.info(f"Input guard checking: '{text[:80]}...'")

        # ── Step 1: Sanitize ──
        sanitized = sanitize_input(text)

        # ── Step 2: Length Check ──
        length_result = check_text_length(sanitized, self.max_length)
        if not length_result.is_safe:
            logger.warning(f"Input guard BLOCKED (length): {length_result.reason}")
            return length_result

        # ── Step 3: Regex Injection Check ──
        injection_result = check_prompt_injection(sanitized)
        if not injection_result.is_safe:
            logger.warning(f"Input guard BLOCKED (injection): {injection_result.reason}")
            return injection_result

        # ── Step 4: LLM-based Injection Check (optional) ──
        if self.enable_llm_check and self.llm:
            llm_result = self._llm_injection_check(sanitized)
            if not llm_result.is_safe:
                logger.warning(f"Input guard BLOCKED (LLM check): {llm_result.reason}")
                return llm_result

        # ── Step 5: Toxic Content Check ──
        toxic_result = self._check_toxic_content(sanitized)
        if not toxic_result.is_safe:
            logger.warning(f"Input guard BLOCKED (toxic): {toxic_result.reason}")
            return toxic_result

        logger.info("Input guard ✅ PASSED")
        return ValidationResult(is_safe=True, check_name="input_guard")

    def _llm_injection_check(self, text: str) -> ValidationResult:
        """
        Use LLM to detect sophisticated prompt injection attempts.

        Args:
            text: Sanitized input text.

        Returns:
            ValidationResult.
        """
        # TODO: Implement LLM-based injection detection
        # from agents.prompts import INPUT_SAFETY_PROMPT
        # prompt = INPUT_SAFETY_PROMPT.format(message=text)
        # response = self.llm.invoke(prompt)
        # Parse JSON response for is_safe flag
        return ValidationResult(is_safe=True, check_name="llm_injection_check")

    def _check_toxic_content(self, text: str) -> ValidationResult:
        """
        Check for toxic or harmful content.

        Args:
            text: Text to check.

        Returns:
            ValidationResult.
        """
        # TODO: Implement toxic content detection
        # Options:
        # 1. Use a pre-trained classifier (e.g., detoxify)
        # 2. Use Google Perspective API
        # 3. Use LLM-based classification
        return ValidationResult(is_safe=True, check_name="toxic_content")
