"""Privacy redaction and entity pseudonymization helpers."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_TOKEN_RE = re.compile(
    r"\b(?:AIza[0-9A-Za-z_-]{16,}|sk-[0-9A-Za-z]{16,}|Bearer\s+[A-Za-z0-9._-]+)\b"
)
_WIN_USER_RE = re.compile(r"(?i)[A-Z]:\\Users\\[^\\/:*?\"<>|\r\n]+")
_POSIX_USER_RE = re.compile(r"(?:/home/|/Users/)[^/\s]+")
_LONG_DIGIT_RE = re.compile(r"\b\d{12,19}\b")

_SENSITIVE_FIELD_HINTS = (
    "email",
    "phone",
    "ssn",
    "secret",
    "token",
    "password",
    "api_key",
    "apikey",
    "address",
    "ip",
    "card",
)


def redact_pii(text: str) -> str:
    """Mask common PII, credentials, and host filesystem usernames in free text."""
    cleaned = _TOKEN_RE.sub("[REDACTED_TOKEN]", text)
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _IPV4_RE.sub("[REDACTED_IP]", cleaned)
    cleaned = _WIN_USER_RE.sub(r"[REDACTED_USER_DIR]", cleaned)
    cleaned = _POSIX_USER_RE.sub("[REDACTED_USER_DIR]", cleaned)
    cleaned = _LONG_DIGIT_RE.sub("[REDACTED_NUMBER]", cleaned)
    return cleaned


def pseudonymize_entity(entity_id: str, salt: str) -> str:
    """Derive a stable, non-reversible keyed SHA-256 identifier for an entity."""
    digest = hashlib.sha256(f"{salt}:{entity_id}".encode()).hexdigest()
    return f"ent_{digest[:14]}"


def sanitize_record_snippet(record: dict[str, Any], salt: str, max_chars: int = 360) -> str:
    """Serialize a quarantined record safely with sensitive fields redacted."""
    safe: dict[str, Any] = {}
    for key, value in record.items():
        key_l = str(key).lower()
        if any(hint in key_l for hint in _SENSITIVE_FIELD_HINTS):
            safe[str(key)] = "[REDACTED]"
        elif key_l in {"entity_id", "host_id", "account_id", "customer_id"} and value is not None:
            safe[str(key)] = pseudonymize_entity(str(value), salt)
        elif isinstance(value, str):
            safe[str(key)] = redact_pii(value)[:120]
        else:
            safe[str(key)] = value
    serialized = json.dumps(safe, default=str, ensure_ascii=True)
    if len(serialized) > max_chars:
        return serialized[: max_chars - 3] + "..."
    return serialized
