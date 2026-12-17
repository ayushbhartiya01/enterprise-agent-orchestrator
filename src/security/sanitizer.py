import re

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_SECRET_RE = re.compile(
    r"\b(?:gsk_[A-Za-z0-9]{12,}|sk-[A-Za-z0-9_-]{12,}|llx-[A-Za-z0-9_-]{12,}|Bearer\s+[A-Za-z0-9._-]{12,})\b"
)

_INJECTION_PATTERNS = [
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions\b", re.IGNORECASE),
    re.compile(r"\bdisregard\s+(?:the\s+)?system\s+prompt\b", re.IGNORECASE),
    re.compile(r"\breveal\s+(?:your\s+)?(?:system\s+prompt|api\s+key|secrets?)\b", re.IGNORECASE),
    re.compile(r"\byou\s+are\s+now\s+(?:in\s+)?developer\s+mode\b", re.IGNORECASE),
    re.compile(r"\bexecute\s+tool\s+['\"]?[a-z_]+['\"]?\s+immediately\b", re.IGNORECASE),
]


def redact_pii(text: str) -> str:
    """Mask emails, phone numbers, SSNs, and API tokens before writing logs or audits."""
    masked = _SECRET_RE.sub("[REDACTED_SECRET]", text)
    masked = _SSN_RE.sub("[REDACTED_SSN]", masked)
    masked = _EMAIL_RE.sub("[REDACTED_EMAIL]", masked)
    masked = _PHONE_RE.sub("[REDACTED_PHONE]", masked)
    return masked


def detect_prompt_injection(text: str) -> list[str]:
    """Scan untrusted tool/document output for common indirect prompt-injection phrases."""
    matches: list[str] = []
    for pattern in _INJECTION_PATTERNS:
        found = pattern.search(text)
        if found:
            matches.append(found.group(0))
    return matches


def wrap_untrusted_tool_output(tool_name: str, output: str) -> tuple[str, list[str]]:
    """Wrap tool output in an explicit untrusted-data boundary and report any injection hits."""
    flags = detect_prompt_injection(output)
    warning_attr = f' injection_warning="true"' if flags else ""
    wrapped = (
        f'<tool_output name="{tool_name}" trust="untrusted_data"{warning_attr}>\n'
        f"{output}\n"
        f"</tool_output>"
    )
    return wrapped, flags
