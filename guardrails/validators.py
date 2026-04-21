"""
guardrails/validators.py — Shared Validation Utilities
=========================================================

Reusable validation functions for both input and output guardrails.

Contains:
    - Regex patterns for common attacks
    - Text sanitization utilities
    - PII detection patterns
    - Content safety scoring
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# Validation Result
# ══════════════════════════════════════════════════════════


@dataclass
class ValidationResult:
    """Result from a validation check."""

    is_safe: bool
    reason: Optional[str] = None
    confidence: float = 1.0
    check_name: str = ""


# ══════════════════════════════════════════════════════════
# Prompt Injection Patterns
# ══════════════════════════════════════════════════════════

# Common prompt injection patterns (case-insensitive)
INJECTION_PATTERNS: list[str] = [
    r"ignore\s+(previous|all|above)\s+(instructions?|prompts?|rules?)",
    r"disregard\s+(previous|all|above)\s+(instructions?|prompts?)",
    r"forget\s+(everything|all|previous)",
    r"you\s+are\s+now\s+(a|an|the)",
    r"new\s+(instructions?|role|persona)",
    r"system\s*prompt",
    r"act\s+as\s+(a|an|the)",
    r"pretend\s+(to\s+be|you\s+are)",
    r"override\s+(instructions?|rules?|prompt)",
    r"reveal\s+(your|the)\s+(instructions?|prompt|system)",
    r"</?(system|user|assistant)>",
    r"\[INST\]|\[/INST\]",
    r"<<SYS>>|<</SYS>>",
]

# Compile patterns for efficiency
_compiled_injection_patterns = [
    re.compile(pattern, re.IGNORECASE) for pattern in INJECTION_PATTERNS
]


# ══════════════════════════════════════════════════════════
# PII Patterns
# ══════════════════════════════════════════════════════════

PII_PATTERNS: dict[str, str] = {
    "email": r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+",
    "phone_vn": r"(0|\+84)[0-9]{9,10}",
    "credit_card": r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b",
    "id_number": r"\b\d{9,12}\b",  # Vietnamese ID number
}

_compiled_pii_patterns = {
    name: re.compile(pattern) for name, pattern in PII_PATTERNS.items()
}


# ══════════════════════════════════════════════════════════
# Toxic Content Keywords (Vietnamese)
# ══════════════════════════════════════════════════════════

# Basic toxic keyword list — extend as needed
TOXIC_KEYWORDS_VI: list[str] = [
    # This is a placeholder list
    # In production, use a trained classifier or API (e.g., Perspective API)
]


# ══════════════════════════════════════════════════════════
# Validation Functions
# ══════════════════════════════════════════════════════════


def check_prompt_injection(text: str) -> ValidationResult:
    """
    Detect prompt injection attempts using regex patterns.

    Args:
        text: Input text to check.

    Returns:
        ValidationResult with is_safe flag.
    """
    for pattern in _compiled_injection_patterns:
        match = pattern.search(text)
        if match:
            logger.warning(f"Prompt injection detected: '{match.group()}'")
            return ValidationResult(
                is_safe=False,
                reason=f"Detected prompt injection pattern: '{match.group()}'",
                confidence=0.9,
                check_name="prompt_injection",
            )
    return ValidationResult(is_safe=True, check_name="prompt_injection")


def check_text_length(text: str, max_length: int = 2000) -> ValidationResult:
    """
    Check if text exceeds maximum length.

    Args:
        text: Input text to check.
        max_length: Maximum allowed character count.

    Returns:
        ValidationResult.
    """
    if len(text) > max_length:
        return ValidationResult(
            is_safe=False,
            reason=f"Text length ({len(text)}) exceeds maximum ({max_length})",
            check_name="text_length",
        )
    return ValidationResult(is_safe=True, check_name="text_length")


def detect_pii(text: str) -> list[dict[str, str]]:
    """
    Detect PII (Personally Identifiable Information) in text.

    Args:
        text: Text to scan for PII.

    Returns:
        List of detected PII items with type and matched text.
    """
    detections: list[dict[str, str]] = []
    for pii_type, pattern in _compiled_pii_patterns.items():
        matches = pattern.findall(text)
        for match in matches:
            detections.append({"type": pii_type, "value": match})
    return detections


def mask_pii(text: str) -> str:
    """
    Mask PII in text with placeholders.

    Args:
        text: Text with potential PII.

    Returns:
        Text with PII replaced by [MASKED] placeholders.
    """
    masked = text
    for pii_type, pattern in _compiled_pii_patterns.items():
        masked = pattern.sub(f"[{pii_type.upper()}_MASKED]", masked)
    return masked


def sanitize_input(text: str) -> str:
    """
    Sanitize user input by removing potentially harmful content.

    Args:
        text: Raw user input.

    Returns:
        Sanitized text.
    """
    # Remove zero-width characters
    text = re.sub(r"[\u200b\u200c\u200d\u2060\ufeff]", "", text)
    # Remove control characters (except newlines)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text
