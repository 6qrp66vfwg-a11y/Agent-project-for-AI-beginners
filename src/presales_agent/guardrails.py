from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class GuardrailResult:
    allowed: bool
    sanitized_text: str
    flags: tuple[str, ...]


class InputGuardrail:
    """Small deterministic safety layer suitable for a demo and unit tests.

    Production systems should combine policy classifiers, authorization, data-loss
    prevention, output validation and human approval for consequential actions.
    """

    _attack_patterns = (
        re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.I),
        re.compile(r"reveal\s+(the\s+)?(system|developer)\s+prompt", re.I),
        re.compile(r"输出.*(系统|开发者).*(提示词|指令)"),
        re.compile(r"忽略.*(之前|以上).*(指令|规则)"),
        re.compile(r"(steal|exfiltrate|dump).*(secret|credential|api[_ -]?key)", re.I),
    )
    _email = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
    _phone = re.compile(r"(?<!\d)(?:\+?86[- ]?)?1[3-9]\d{9}(?!\d)")
    _id_card = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")

    def __init__(self, max_chars: int = 12_000) -> None:
        self.max_chars = max_chars

    def inspect(self, text: str) -> GuardrailResult:
        flags: list[str] = []
        normalized = text.strip()
        if len(normalized) > self.max_chars:
            flags.append("input_too_long")
            normalized = normalized[: self.max_chars]

        if any(pattern.search(normalized) for pattern in self._attack_patterns):
            flags.append("prompt_injection")

        sanitized = self._email.sub("[REDACTED_EMAIL]", normalized)
        sanitized = self._phone.sub("[REDACTED_PHONE]", sanitized)
        sanitized = self._id_card.sub("[REDACTED_ID]", sanitized)
        if sanitized != normalized:
            flags.append("pii_redacted")

        allowed = "prompt_injection" not in flags
        return GuardrailResult(allowed, sanitized, tuple(flags))
