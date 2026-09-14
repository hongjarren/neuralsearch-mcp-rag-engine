"""
Enterprise PII & Secret Redaction Guardrail
============================================
Hugging Face Task: token-classification (Named Entity Recognition)
Model: dslim/bert-base-NER (lightweight, runs on CPU, ~400MB)

Runs as an ingestion-time and egress-time guardrail:
1. Ingestion Hook: Strips PII and credentials from text BEFORE writing to ChromaDB.
2. Egress Hook: Sanitizes LLM-bound context BEFORE sending to external APIs.

Detects & redacts:
  - API Keys / Secrets: GitHub PATs (ghp_...), AWS keys, JWT tokens, generic secrets
  - PII via NER: Person names, organisations, locations (from BERT-base-NER)
  - Emails, phone numbers, IP addresses (via regex)
"""
import re
import logging
import threading
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict

logger = logging.getLogger("guardrails.pii_redactor")

# ── Regex pattern catalog for structured secrets & PII ────────────────────────
SECRET_PATTERNS: List[Tuple[str, str, str]] = [
    # (label, regex_pattern, replacement)
    ("GITHUB_PAT",       r"ghp_[A-Za-z0-9]{36,}",                     "[REDACTED_GITHUB_TOKEN]"),
    ("GITHUB_OAUTH",     r"gho_[A-Za-z0-9]{36,}",                     "[REDACTED_GITHUB_OAUTH]"),
    ("OPENAI_KEY",       r"sk-[A-Za-z0-9]{32,}",                      "[REDACTED_OPENAI_KEY]"),
    ("ANTHROPIC_KEY",    r"sk-ant-[A-Za-z0-9\-_]{32,}",               "[REDACTED_ANTHROPIC_KEY]"),
    ("AWS_ACCESS_KEY",   r"AKIA[0-9A-Z]{16}",                          "[REDACTED_AWS_ACCESS_KEY]"),
    ("AWS_SECRET_KEY",   r"(?i)aws[_\-]?secret[_\-]?key\s*[:=]\s*\S+", "[REDACTED_AWS_SECRET]"),
    ("JWT_TOKEN",        r"eyJ[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+", "[REDACTED_JWT]"),
    ("NVIDIA_API_KEY",   r"nvapi-[A-Za-z0-9\-_]{20,}",                "[REDACTED_NVIDIA_KEY]"),
    ("GROQ_API_KEY",     r"gsk_[A-Za-z0-9]{40,}",                     "[REDACTED_GROQ_KEY]"),
    ("GENERIC_SECRET",   r"(?i)(secret|password|passwd|api_key|token)\s*[:=]\s*['\"]?([A-Za-z0-9!@#$%^&*\-_+=]{8,})['\"]?",
                                                                        r"\1=[REDACTED_SECRET]"),
    # PII: Emails and phone numbers
    ("EMAIL",            r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}",  "[REDACTED_EMAIL]"),
    ("PHONE_US",         r"\b(\+?1[\s\-.]?)?\(?\d{3}\)?[\s\-.]?\d{3}[\s\-.]?\d{4}\b", "[REDACTED_PHONE]"),
    ("IPV4",             r"\b(?:\d{1,3}\.){3}\d{1,3}\b",              "[REDACTED_IP]"),
]

# NER entity labels from dslim/bert-base-NER that we consider sensitive
SENSITIVE_NER_LABELS = {"PER", "B-PER", "I-PER"}  # Person names only (conservative)


@dataclass
class RedactionReport:
    """Summary of what was found and masked in a text chunk."""
    original_length: int = 0
    redacted_length: int = 0
    items_redacted: List[Dict[str, str]] = field(default_factory=list)

    @property
    def was_modified(self) -> bool:
        return bool(self.items_redacted)

    @property
    def summary(self) -> str:
        if not self.was_modified:
            return "No sensitive content detected."
        counts = {}
        for item in self.items_redacted:
            label = item["label"]
            counts[label] = counts.get(label, 0) + 1
        parts = [f"{v}x {k}" for k, v in sorted(counts.items())]
        return f"Redacted: {', '.join(parts)}"


class PIIRedactor:
    """
    Singleton enterprise PII & secret redactor.
    Lazy-loads the NER model on first use to avoid cold-start import costs.
    """
    _instance: Optional["PIIRedactor"] = None
    _lock = threading.Lock()

    def __init__(self, enable_ner: bool = True):
        self._ner_pipeline = None
        self._ner_loaded = False
        self._enable_ner = enable_ner

    @classmethod
    def get_instance(cls) -> "PIIRedactor":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def _load_ner(self) -> None:
        """Lazy-load HuggingFace NER pipeline on first use."""
        if self._ner_loaded:
            return
        try:
            from transformers import pipeline
            logger.info("[Guardrail] Loading HuggingFace NER model: dslim/bert-base-NER...")
            self._ner_pipeline = pipeline(
                "ner",
                model="dslim/bert-base-NER",
                aggregation_strategy="simple",
                device=-1,  # Force CPU — no GPU required
            )
            self._ner_loaded = True
            logger.info("[Guardrail] NER model loaded. PII detection active.")
        except Exception as e:
            logger.warning(f"[Guardrail] NER model failed to load ({e}). Regex-only mode active.")
            self._ner_pipeline = None
            self._ner_loaded = True  # Mark as attempted so we don't retry on every call

    def redact(self, text: str, run_ner: bool = True) -> Tuple[str, RedactionReport]:
        """
        Main redaction entry point. Returns (sanitized_text, report).

        Args:
            text: Raw ingested text or LLM-bound context chunk.
            run_ner: Whether to invoke the NER model (disable for high-throughput paths).

        Returns:
            (redacted_text, RedactionReport)
        """
        if not text or not text.strip():
            return text, RedactionReport()

        report = RedactionReport(original_length=len(text))
        result = text

        # ── Step 1: Regex-based secret & PII patterns (zero latency) ─────────
        for label, pattern, replacement in SECRET_PATTERNS:
            try:
                matches = list(re.finditer(pattern, result))
                if matches:
                    for m in matches:
                        report.items_redacted.append({
                            "label": label,
                            "original_preview": m.group(0)[:12] + "...",
                            "position": m.start(),
                        })
                    result = re.sub(pattern, replacement, result)
            except re.error as e:
                logger.debug(f"[Guardrail] Regex error for {label}: {e}")

        # ── Step 2: NER-based person name detection (HuggingFace) ────────────
        if run_ner and self._enable_ner:
            self._load_ner()
            if self._ner_pipeline is not None:
                try:
                    # NER works best on shorter chunks; skip extremely long blobs
                    ner_text = result[:1024] if len(result) > 1024 else result
                    entities = self._ner_pipeline(ner_text)
                    for ent in entities:
                        if ent.get("entity_group") in SENSITIVE_NER_LABELS and ent.get("score", 0) > 0.85:
                            word = ent.get("word", "")
                            if len(word) > 2:  # Skip single-char false positives
                                result = result.replace(word, "[REDACTED_PERSON]")
                                report.items_redacted.append({
                                    "label": "PERSON_NER",
                                    "original_preview": word[:12] + ("..." if len(word) > 12 else ""),
                                    "score": round(ent.get("score", 0), 3),
                                })
                except Exception as e:
                    logger.warning(f"[Guardrail] NER inference failed: {e}")

        report.redacted_length = len(result)
        if report.was_modified:
            logger.info(f"[Guardrail] {report.summary} (chunk {report.original_length} chars)")

        return result, report


# ── Module-level convenience functions ────────────────────────────────────────

def redact_text(text: str, run_ner: bool = True) -> Tuple[str, RedactionReport]:
    """Single-chunk redaction. Primary entry point for ingestion hooks."""
    return PIIRedactor.get_instance().redact(text, run_ner=run_ner)


def redact_documents(
    documents: List[Dict],
    content_field: str = "content",
    run_ner: bool = True,
) -> Tuple[List[Dict], List[RedactionReport]]:
    """
    Batch-redacts a list of document dicts in-place.
    Modifies the content_field of each document.

    Args:
        documents: List of dicts, each containing a `content` field.
        content_field: Key in each dict that holds the text to redact.
        run_ner: Whether to invoke NER on each chunk.

    Returns:
        (sanitized_documents, list_of_reports)
    """
    reports: List[RedactionReport] = []
    redactor = PIIRedactor.get_instance()

    for doc in documents:
        raw = doc.get(content_field, "")
        if raw:
            sanitized, report = redactor.redact(raw, run_ner=run_ner)
            doc[content_field] = sanitized
            reports.append(report)
        else:
            reports.append(RedactionReport())

    modified_count = sum(1 for r in reports if r.was_modified)
    if modified_count:
        logger.info(f"[Guardrail] Batch redaction complete: {modified_count}/{len(documents)} chunks modified.")

    return documents, reports
