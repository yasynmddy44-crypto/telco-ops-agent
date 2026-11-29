import hashlib
import math
import re
from collections import Counter
from typing import Protocol

from openai import OpenAI
from qdrant_client import models

ALPHA_WORD_RE = re.compile(r"[a-z]{3,}")
SPARSE_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

STOP_WORDS: frozenset[str] = frozenset(
    {
        "the",
        "do",
        "is",
        "it",
        "in",
        "on",
        "at",
        "to",
        "of",
        "or",
        "by",
        "as",
        "an",
        "if",
        "be",
        "my",
        "we",
        "no",
        "so",
        "up",
        "you",
        "not",
        "why",
        "who",
        "and",
        "for",
        "are",
        "with",
        "this",
        "that",
        "from",
        "your",
        "have",
        "can",
        "how",
        "what",
        "does",
        "will",
        "per",
        "any",
        "may",
        "must",
        "into",
        "over",
        "under",
        "within",
        "about",
        "policy",
        "code",
        "customer",
        "customers",
        "subscriber",
        "subscribers",
        "service",
        "account",
        "monthly",
        "plan",
    }
)

CONCEPT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "__concept_duplicate_charge__": (
        "duplicate",
        "twice",
        "double",
        "billed",
        "overcharge",
        "overcharged",
        "refund",
        "reimburse",
    ),
    "__concept_billing_dispute__": (
        "dispute",
        "disputed",
        "statement",
        "invoice",
        "goodwill",
        "calendar",
        "contest",
    ),
    "__concept_late_fee__": ("late", "overdue", "autopay", "waived", "waiver", "penalty"),
    "__concept_downgrade__": ("downgrade", "downgrading", "prorated", "bandwidth", "unused"),
    "__concept_retention__": ("churn", "retention", "discount", "tenure", "probability", "promo"),
    "__concept_etf__": (
        "cancel",
        "canceling",
        "cancellation",
        "terminate",
        "termination",
        "contract",
        "early",
    ),
    "__concept_equipment__": (
        "router",
        "routers",
        "modem",
        "equipment",
        "device",
        "devices",
        "hardware",
        "return",
        "unreturned",
        "shipping",
        "leased",
    ),
    "__concept_relocation__": (
        "military",
        "deployment",
        "relocate",
        "relocates",
        "relocation",
        "move",
        "moving",
        "footprint",
        "coverage",
    ),
    "__concept_roaming_pass__": (
        "roaming",
        "international",
        "global",
        "abroad",
        "travel",
        "destinations",
        "pass",
    ),
    "__concept_bill_shock__": ("throttle", "throttled", "shock", "cap", "capped", "sms", "lift"),
    "__concept_border_roaming__": (
        "border",
        "accidental",
        "tower",
        "handoff",
        "crossing",
        "reversal",
    ),
    "__concept_maritime__": (
        "cruise",
        "ship",
        "maritime",
        "flight",
        "inflight",
        "airplane",
        "satellite",
        "excluded",
    ),
    "__concept_outage__": (
        "outage",
        "outages",
        "offline",
        "down",
        "consecutive",
        "residential",
        "incident",
    ),
    "__concept_b2b_sla__": ("business", "uptime", "guarantee", "sla", "enterprise"),
    "__concept_maintenance__": ("scheduled", "planned", "maintenance", "upgrade", "upgrades"),
    "__concept_speed__": (
        "speed",
        "slow",
        "wired",
        "mbps",
        "degradation",
        "chronic",
        "technician",
        "dispatch",
    ),
}

WORD_TO_CONCEPTS: dict[str, list[str]] = {}
for _concept, _words in CONCEPT_SYNONYMS.items():
    for _word in _words:
        WORD_TO_CONCEPTS.setdefault(_word, []).append(_concept)


def _stable_hash(token: str) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big")


def _simple_stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


class DenseEmbedder(Protocol):
    @property
    def vector_size(self) -> int: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class LocalDenseEmbedder:
    """Fast, deterministic, zero-download semantic embedder for local dev and CI."""

    def __init__(self, dimension: int = 2048) -> None:
        if dimension < 1024:
            raise ValueError("dimension must be at least 1024 to separate concept/word subspaces.")
        self._dimension = dimension
        self._concept_dim = 512
        self._word_dim = dimension - self._concept_dim

    @property
    def vector_size(self) -> int:
        return self._dimension

    def _extract_features(self, text: str) -> list[tuple[str, float, bool]]:
        # Remove uppercase policy/SKU codes like [POL-BILL-01] or ERR-ROAM-402
        # so dense vectors model natural-language semantics while BM25 handles exact codes.
        cleaned = re.sub(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)+\b", " ", text)
        words = ALPHA_WORD_RE.findall(cleaned.lower())

        features: list[tuple[str, float, bool]] = []
        for word in words:
            if word in STOP_WORDS:
                continue
            stem = _simple_stem(word)
            features.append((f"w:{stem}", 1.0, False))
            for concept in WORD_TO_CONCEPTS.get(word, ()):
                features.append((concept, 2.2, True))
        return features

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dimension
        for feature, weight, is_concept in self._extract_features(text):
            hashed = _stable_hash(feature)
            bucket = (
                hashed % self._concept_dim
                if is_concept
                else self._concept_dim + (hashed % self._word_dim)
            )
            sign = 1.0 if ((hashed >> 8) & 1) == 0 else -1.0
            vec[bucket] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return vec
        return [v / norm for v in vec]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]


class OpenAIEmbeddingClient:
    """Production dense embedder for OpenAI-compatible endpoints (AvalAI, Liara, OpenAI)."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str = "text-embedding-3-small",
        dimension: int = 1536,
    ) -> None:
        self._model = model
        self._dimension = dimension
        self._client = OpenAI(api_key=api_key, base_url=base_url)

    @property
    def vector_size(self) -> int:
        return self._dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(model=self._model, input=texts)
        return [item.embedding for item in response.data]


class BM25SparseEncoder:
    """Stateless BM25-ready sparse encoder that preserves exact codes and keywords."""

    def __init__(self, vocab_size: int = 2_000_000) -> None:
        self._vocab_size = vocab_size

    def _tokenize(self, text: str) -> list[str]:
        tokens: list[str] = []
        for raw_token in SPARSE_TOKEN_RE.findall(text.lower()):
            if raw_token in STOP_WORDS or len(raw_token) < 2:
                continue
            tokens.append(raw_token)
            if "-" in raw_token:
                # Keep the exact hyphenated code boosted, plus its subparts
                tokens.append(raw_token)
                for part in raw_token.split("-"):
                    if len(part) >= 2 and part not in STOP_WORDS:
                        tokens.append(part)
        return tokens

    def encode(self, text: str) -> models.SparseVector:
        counts = Counter(self._tokenize(text))
        index_weights: dict[int, float] = {}
        for token, count in counts.items():
            idx = _stable_hash(token) % self._vocab_size
            # Sublinear TF scaling; Qdrant applies IDF weighting via Modifier.IDF
            weight = 1.0 + math.log(count)
            index_weights[idx] = index_weights.get(idx, 0.0) + weight

        sorted_items = sorted(index_weights.items())
        return models.SparseVector(
            indices=[idx for idx, _ in sorted_items],
            values=[float(val) for _, val in sorted_items],
        )
