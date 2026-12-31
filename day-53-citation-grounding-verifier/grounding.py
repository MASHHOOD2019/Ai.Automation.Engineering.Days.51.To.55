"""Deterministic citation-grounding verifier for RAG answers.

Checking that a cited chunk ID *exists* catches fabricated references but
misses the more damaging failure: a real citation attached to a claim the
chunk does not support, with a number quietly changed or a negation
flipped. This module is the deterministic first layer of a two-layer
defence (the second layer, semantic entailment, belongs to a model or a
human). It never calls a model, so it is cheap enough to run on every
answer in CI and its verdicts are reproducible.

Per claim it checks, against the union of its cited chunks:
  * every citation ID exists in the retrieved set (fabricated ID check)
  * the claim carries at least one citation (uncited claim check)
  * every number in the claim appears in the cited text, after
    normalising thousands separators and trailing zeros (numeric check)
  * capitalised entity tokens in the claim appear in the cited text
  * negation parity: a negated claim needs a negation in the evidence
  * content-word overlap clears a configurable floor (weak-support check)

Verdicts are per claim with machine-readable reasons, and the report
recommends abstention when any claim marked critical is unsupported:
a confident wrong answer with a real-looking citation is worse than an
honest "the documents do not say".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_STOPWORDS = frozenset(
    "the a an and or of to in is are was were be been it its this that "
    "with for on at by from as not no do does did will would can could "
    "should has have had".split()
)
_NEGATIONS = frozenset(
    ["not", "no", "never", "cannot", "can't", "doesn't", "don't", "isn't",
     "aren't", "without", "none", "neither", "nor"]
)
_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_WORD_RE = re.compile(r"[a-z0-9']+")
_ENTITY_RE = re.compile(r"\b[A-Z][A-Za-z0-9]*(?:[-_][A-Za-z0-9]+)*\b")


def _normalise_number(raw: str) -> str:
    value = raw.replace(",", "")
    if "." in value:
        value = value.rstrip("0").rstrip(".")
    return value.lstrip("0") or "0"


def _numbers(text: str) -> list[str]:
    return [_normalise_number(m) for m in _NUMBER_RE.findall(text)]


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower())
            if w not in _STOPWORDS and len(w) > 2}


def _entities(text: str) -> list[str]:
    # Sentence-initial capitalisation is not an entity signal; skip the
    # first token when it starts the claim.
    found = _ENTITY_RE.findall(text)
    if found and text.startswith(found[0]):
        found = found[1:]
    return [e for e in found if e.lower() not in _STOPWORDS]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str
    source: str = ""


@dataclass(frozen=True)
class Claim:
    claim_id: str
    text: str
    citations: tuple[str, ...] = ()
    critical: bool = False


@dataclass
class ClaimVerdict:
    claim_id: str
    supported: bool
    reasons: list[str] = field(default_factory=list)
    overlap: float = 0.0


@dataclass
class GroundingReport:
    verdicts: list[ClaimVerdict]
    grounding_rate: float          # supported / total, 1.0 when no claims
    abstain_recommended: bool
    unsupported_critical: list[str]


def verify_claim(claim: Claim, chunks: dict[str, Chunk],
                 min_overlap: float = 0.35) -> ClaimVerdict:
    reasons: list[str] = []
    if not claim.citations:
        return ClaimVerdict(claim.claim_id, False, ["missing_citation"])

    fabricated = [c for c in claim.citations if c not in chunks]
    if fabricated:
        reasons.append("fabricated_citation:" + ",".join(sorted(fabricated)))
    cited = [chunks[c] for c in claim.citations if c in chunks]
    if not cited:
        return ClaimVerdict(claim.claim_id, False, reasons)

    evidence = "\n".join(c.text for c in cited)
    evidence_lower = evidence.lower()

    evidence_numbers = set(_numbers(evidence))
    for number in _numbers(claim.text):
        if number not in evidence_numbers:
            reasons.append(f"number_not_in_evidence:{number}")

    for entity in _entities(claim.text):
        if entity.lower() not in evidence_lower:
            reasons.append(f"entity_not_in_evidence:{entity}")

    claim_words = _WORD_RE.findall(claim.text.lower())
    claim_negated = any(w in _NEGATIONS for w in claim_words)
    if claim_negated:
        evidence_words = set(_WORD_RE.findall(evidence_lower))
        if not (evidence_words & _NEGATIONS):
            reasons.append("negation_without_evidence")
    else:
        # Negation flip: the best-matching evidence sentence is negated
        # while the claim is affirmative ("Brotli is not enabled" cited
        # for "Brotli is enabled"). Sentence-scoped so an unrelated
        # negation elsewhere in the chunk does not flag the claim.
        claim_content_early = _content_words(claim.text)
        for sentence in re.split(r"[.!?]\s+", evidence):
            words = set(_WORD_RE.findall(sentence.lower()))
            if not (words & _NEGATIONS) or not claim_content_early:
                continue
            shared = len(claim_content_early & _content_words(sentence))
            if shared >= 2 and shared / len(claim_content_early) >= 0.6:
                reasons.append("negation_flip")
                break

    claim_content = _content_words(claim.text)
    if claim_content:
        overlap = (len(claim_content & _content_words(evidence))
                   / len(claim_content))
    else:
        overlap = 1.0
    if overlap < min_overlap:
        reasons.append(f"weak_overlap:{overlap:.2f}<{min_overlap:.2f}")

    return ClaimVerdict(claim.claim_id, not reasons, reasons, overlap)


def verify_answer(claims: list[Claim], chunks: list[Chunk],
                  min_overlap: float = 0.35) -> GroundingReport:
    if not 0.0 <= min_overlap <= 1.0:
        raise ValueError("min_overlap must be in [0, 1]")
    by_id: dict[str, Chunk] = {}
    for chunk in chunks:
        if chunk.chunk_id in by_id:
            raise ValueError(f"duplicate chunk id: {chunk.chunk_id}")
        by_id[chunk.chunk_id] = chunk
    seen_claims: set[str] = set()
    for claim in claims:
        if claim.claim_id in seen_claims:
            raise ValueError(f"duplicate claim id: {claim.claim_id}")
        seen_claims.add(claim.claim_id)

    verdicts = [verify_claim(c, by_id, min_overlap) for c in claims]
    supported = sum(1 for v in verdicts if v.supported)
    rate = supported / len(verdicts) if verdicts else 1.0
    unsupported_critical = [
        c.claim_id for c, v in zip(claims, verdicts)
        if c.critical and not v.supported
    ]
    return GroundingReport(
        verdicts=verdicts,
        grounding_rate=rate,
        abstain_recommended=bool(unsupported_critical),
        unsupported_critical=unsupported_critical,
    )


if __name__ == "__main__":
    demo_chunks = [
        Chunk("chunk:04",
              "The gateway cache TTL is 300 seconds and gzip is enabled "
              "on the Nginx reverse proxy.", "gateway.md"),
        Chunk("chunk:07",
              "Brotli compression is not enabled on the gateway.",
              "gateway.md"),
    ]
    demo_claims = [
        Claim("c1", "The gateway cache TTL is 300 seconds.",
              ("chunk:04",), critical=True),
        Claim("c2", "The gateway cache TTL is 600 seconds.",
              ("chunk:04",), critical=True),
        Claim("c3", "Brotli is enabled on the gateway.", ("chunk:07",)),
        Claim("c4", "Redis backs the session store.", ("chunk:99",)),
    ]
    report = verify_answer(demo_claims, demo_chunks)
    for verdict in report.verdicts:
        state = "SUPPORTED" if verdict.supported else "UNSUPPORTED"
        print(f"{verdict.claim_id}: {state} {verdict.reasons}")
    print(f"grounding_rate={report.grounding_rate:.2f} "
          f"abstain={report.abstain_recommended}")
