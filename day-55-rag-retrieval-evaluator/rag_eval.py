"""RAG retrieval evaluator with graded relevance and a regression gate.

This module scores the retrieval stage of a retrieval augmented generation
system against a labelled golden set. It needs no model call, no network
access and no third party package, so it can run in CI on every change to
chunking, embeddings, hybrid search weights or a reranker.

Per query, over the top k retrieved chunk ids, it computes:

- precision@k: relevant chunks in the top k divided by k. It answers how
  much of what was sent to the model was useful.
- recall@k: relevant chunks in the top k divided by all relevant chunks
  for the query. It answers how much of the needed evidence was found.
- hit rate@k: 1 when at least one relevant chunk is in the top k, else 0.
- reciprocal rank: 1 divided by the rank of the first relevant chunk,
  else 0. Averaged over queries this is MRR.
- nDCG@k: discounted cumulative gain with graded relevance, normalised by
  the ideal ordering. Gain is 2 ** grade - 1, discounted by log2(rank + 1),
  so a highly relevant chunk near the top earns much more than a marginal
  chunk near the bottom.
- context precision@k: a graded form of the Ragas style metric. Precision
  at each rank is weighted by the grade of the chunk at that rank and the
  total is divided by the sum of grades inside the top k. With binary
  grades this reduces to the usual average of precision@i over the ranks
  that hold a relevant chunk. It rewards putting relevant chunks first,
  which plain precision@k cannot see.

A chunk counts as relevant for the binary metrics when its grade is at or
above ``relevance_threshold`` (default 1). Grades are expected to be small
non negative numbers, for example 0 irrelevant, 1 useful, 2 answers the
question, 3 exact evidence.

Abstention handling: some golden queries have no answer in the corpus.
Those are marked ``answerable=False``. Recall and nDCG are undefined for
them because there is no relevant chunk to find, so they are excluded
from the retrieval averages and scored separately on whether the system
abstained. An answerable query where the system abstained is a false
abstention. An unanswerable query where the system answered anyway is a
missed abstention, which is the case most likely to produce a confident
hallucination.

The regression gate checks aggregate metrics against minimum thresholds
and, optionally, against a saved baseline with a maximum allowed drop.
Either failure makes the gate fail with a named reason per metric.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "QueryCase",
    "QueryResult",
    "EvaluationReport",
    "GateResult",
    "precision_at_k",
    "recall_at_k",
    "hit_at_k",
    "reciprocal_rank",
    "dcg_at_k",
    "ndcg_at_k",
    "context_precision_at_k",
    "evaluate_query",
    "evaluate",
    "regression_gate",
    "format_report",
]

METRIC_NAMES = (
    "precision_at_k",
    "recall_at_k",
    "hit_rate_at_k",
    "mrr",
    "ndcg_at_k",
    "context_precision_at_k",
)


def _validate_k(k: int) -> None:
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer")


def _validate_threshold(threshold: float) -> None:
    if threshold < 0:
        raise ValueError("relevance_threshold must not be negative")


@dataclass(frozen=True)
class QueryCase:
    """One labelled golden query and what the retriever returned.

    ``retrieved`` is the ranked list of chunk ids, best first.
    ``relevance`` maps chunk id to a graded relevance judgement. Chunks
    missing from the map are treated as grade 0.
    ``answerable`` is False when the corpus holds no answer and the
    correct behaviour is to abstain.
    ``abstained`` records whether the system actually abstained.
    """

    query_id: str
    retrieved: Tuple[str, ...]
    relevance: Mapping[str, float]
    answerable: bool = True
    abstained: bool = False

    def __post_init__(self) -> None:
        if not self.query_id or not str(self.query_id).strip():
            raise ValueError("query_id must not be empty")
        retrieved = tuple(self.retrieved)
        object.__setattr__(self, "retrieved", retrieved)
        if len(set(retrieved)) != len(retrieved):
            raise ValueError(
                "retrieved contains duplicate chunk ids for query "
                + str(self.query_id)
            )
        relevance = dict(self.relevance)
        for chunk_id, grade in relevance.items():
            if grade < 0:
                raise ValueError(
                    "relevance grade must not be negative for chunk "
                    + str(chunk_id)
                )
        object.__setattr__(self, "relevance", relevance)

    def grade_of(self, chunk_id: str) -> float:
        return float(self.relevance.get(chunk_id, 0.0))

    def relevant_ids(self, threshold: float = 1.0) -> List[str]:
        return [c for c, g in self.relevance.items() if g >= threshold]


@dataclass(frozen=True)
class QueryResult:
    """Metrics and abstention outcome for a single query."""

    query_id: str
    k: int
    answerable: bool
    abstained: bool
    precision_at_k: float
    recall_at_k: float
    hit_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float
    context_precision_at_k: float
    relevant_in_top_k: int
    total_relevant: int
    first_relevant_rank: Optional[int]

    @property
    def correct_abstention(self) -> bool:
        return not self.answerable and self.abstained

    @property
    def false_abstention(self) -> bool:
        return self.answerable and self.abstained

    @property
    def missed_abstention(self) -> bool:
        return not self.answerable and not self.abstained


@dataclass(frozen=True)
class EvaluationReport:
    """Per query results plus aggregate means over answerable queries."""

    k: int
    per_query: Tuple[QueryResult, ...]
    aggregate: Dict[str, float]
    answerable_count: int
    unanswerable_count: int
    correct_abstentions: int
    false_abstentions: int
    missed_abstentions: int

    @property
    def total_queries(self) -> int:
        return len(self.per_query)

    @property
    def abstention_accuracy(self) -> float:
        """Share of unanswerable queries where the system abstained."""
        if self.unanswerable_count == 0:
            return 1.0
        return self.correct_abstentions / self.unanswerable_count

    @property
    def false_abstention_rate(self) -> float:
        if self.answerable_count == 0:
            return 0.0
        return self.false_abstentions / self.answerable_count

    @property
    def coverage(self) -> float:
        """Share of answerable queries the system attempted to answer."""
        return 1.0 - self.false_abstention_rate


@dataclass(frozen=True)
class GateResult:
    """Outcome of the regression gate."""

    passed: bool
    failures: Tuple[str, ...] = field(default_factory=tuple)

    def __bool__(self) -> bool:
        return self.passed


def _top_k(case: QueryCase, k: int) -> Tuple[str, ...]:
    _validate_k(k)
    return case.retrieved[:k]


def _relevant_in_top_k(case: QueryCase, k: int, threshold: float) -> int:
    return sum(1 for c in _top_k(case, k) if case.grade_of(c) >= threshold)


def precision_at_k(case: QueryCase, k: int, threshold: float = 1.0) -> float:
    """Relevant chunks in the top k divided by k.

    The denominator stays k even when fewer than k chunks were returned,
    so returning a short list cannot inflate precision.
    """
    _validate_threshold(threshold)
    return _relevant_in_top_k(case, k, threshold) / k


def recall_at_k(case: QueryCase, k: int, threshold: float = 1.0) -> float:
    """Relevant chunks in the top k divided by all relevant chunks.

    Returns 0.0 when the query has no relevant chunk, where recall is
    undefined. Aggregate scoring excludes unanswerable queries instead
    of letting that 0.0 drag the mean down.
    """
    _validate_threshold(threshold)
    total = len(case.relevant_ids(threshold))
    if total == 0:
        return 0.0
    return _relevant_in_top_k(case, k, threshold) / total


def hit_at_k(case: QueryCase, k: int, threshold: float = 1.0) -> float:
    """1.0 when at least one relevant chunk is in the top k, else 0.0."""
    _validate_threshold(threshold)
    return 1.0 if _relevant_in_top_k(case, k, threshold) > 0 else 0.0


def reciprocal_rank(
    case: QueryCase, k: Optional[int] = None, threshold: float = 1.0
) -> float:
    """1 divided by the rank of the first relevant chunk, else 0.

    When k is given, only the top k ranks are considered.
    """
    _validate_threshold(threshold)
    ranked = case.retrieved if k is None else _top_k(case, k)
    for index, chunk_id in enumerate(ranked, start=1):
        if case.grade_of(chunk_id) >= threshold:
            return 1.0 / index
    return 0.0


def _gain(grade: float) -> float:
    return (2.0 ** grade) - 1.0


def dcg_at_k(grades: Sequence[float], k: int) -> float:
    """Discounted cumulative gain of a grade sequence at cutoff k."""
    _validate_k(k)
    total = 0.0
    for index, grade in enumerate(grades[:k], start=1):
        if grade < 0:
            raise ValueError("grades must not be negative")
        total += _gain(float(grade)) / math.log2(index + 1)
    return total


def ndcg_at_k(case: QueryCase, k: int) -> float:
    """DCG of the retrieved ranking divided by the ideal DCG.

    Returns 0.0 when no chunk has a positive grade, where the ideal
    gain is zero and the ratio is undefined.
    """
    _validate_k(k)
    retrieved_grades = [case.grade_of(c) for c in case.retrieved]
    ideal_grades = sorted(case.relevance.values(), reverse=True)
    ideal = dcg_at_k([float(g) for g in ideal_grades], k)
    if ideal == 0.0:
        return 0.0
    return dcg_at_k(retrieved_grades, k) / ideal


def context_precision_at_k(
    case: QueryCase, k: int, threshold: float = 1.0
) -> float:
    """Graded context precision over the top k.

    For each rank i, precision@i is weighted by the grade at that rank
    when the grade reaches the threshold. The weighted sum is divided
    by the sum of qualifying grades inside the top k. A ranking that
    puts every relevant chunk first scores 1.0. Relevant chunks buried
    under noise score lower even when precision@k is unchanged.
    Returns 0.0 when no qualifying chunk is in the top k.
    """
    _validate_k(k)
    _validate_threshold(threshold)
    ranked = _top_k(case, k)
    weighted_sum = 0.0
    grade_sum = 0.0
    relevant_seen = 0
    for index, chunk_id in enumerate(ranked, start=1):
        grade = case.grade_of(chunk_id)
        if grade >= threshold and grade > 0:
            relevant_seen += 1
            weighted_sum += (relevant_seen / index) * grade
            grade_sum += grade
    if grade_sum == 0.0:
        return 0.0
    return weighted_sum / grade_sum


def evaluate_query(
    case: QueryCase, k: int = 5, threshold: float = 1.0
) -> QueryResult:
    """Compute every per query metric for one golden query."""
    _validate_k(k)
    _validate_threshold(threshold)
    ranked = _top_k(case, k)
    first_rank: Optional[int] = None
    for index, chunk_id in enumerate(ranked, start=1):
        if case.grade_of(chunk_id) >= threshold:
            first_rank = index
            break
    return QueryResult(
        query_id=case.query_id,
        k=k,
        answerable=case.answerable,
        abstained=case.abstained,
        precision_at_k=precision_at_k(case, k, threshold),
        recall_at_k=recall_at_k(case, k, threshold),
        hit_at_k=hit_at_k(case, k, threshold),
        reciprocal_rank=reciprocal_rank(case, k, threshold),
        ndcg_at_k=ndcg_at_k(case, k),
        context_precision_at_k=context_precision_at_k(case, k, threshold),
        relevant_in_top_k=_relevant_in_top_k(case, k, threshold),
        total_relevant=len(case.relevant_ids(threshold)),
        first_relevant_rank=first_rank,
    )


def evaluate(
    cases: Iterable[QueryCase], k: int = 5, threshold: float = 1.0
) -> EvaluationReport:
    """Score a golden set and average metrics over answerable queries.

    Unanswerable queries are reported per query and counted for
    abstention, but excluded from the retrieval means. Duplicate query
    ids raise ValueError because they would silently double count.
    An empty golden set raises ValueError.
    """
    _validate_k(k)
    _validate_threshold(threshold)
    case_list = list(cases)
    if not case_list:
        raise ValueError("at least one query case is required")
    ids = [c.query_id for c in case_list]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate query_id in golden set")

    results = tuple(evaluate_query(c, k, threshold) for c in case_list)
    answerable = [r for r in results if r.answerable]
    unanswerable = [r for r in results if not r.answerable]

    def mean(values: List[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    aggregate = {
        "precision_at_k": mean([r.precision_at_k for r in answerable]),
        "recall_at_k": mean([r.recall_at_k for r in answerable]),
        "hit_rate_at_k": mean([r.hit_at_k for r in answerable]),
        "mrr": mean([r.reciprocal_rank for r in answerable]),
        "ndcg_at_k": mean([r.ndcg_at_k for r in answerable]),
        "context_precision_at_k": mean(
            [r.context_precision_at_k for r in answerable]
        ),
    }
    return EvaluationReport(
        k=k,
        per_query=results,
        aggregate=aggregate,
        answerable_count=len(answerable),
        unanswerable_count=len(unanswerable),
        correct_abstentions=sum(1 for r in results if r.correct_abstention),
        false_abstentions=sum(1 for r in results if r.false_abstention),
        missed_abstentions=sum(1 for r in results if r.missed_abstention),
    )


def regression_gate(
    report: EvaluationReport,
    thresholds: Optional[Mapping[str, float]] = None,
    baseline: Optional[Mapping[str, float]] = None,
    max_drop: float = 0.0,
) -> GateResult:
    """Fail when a metric misses its floor or drops too far from baseline.

    ``thresholds`` maps metric name to the minimum acceptable value.
    ``baseline`` maps metric name to a previously recorded value and
    ``max_drop`` is the largest fall still allowed, so a metric fails
    when it drops below baseline minus max_drop. Unknown metric names
    raise ValueError so a typo cannot silently disable the gate.
    Abstention quality can be gated with the extra names
    ``abstention_accuracy`` and ``coverage``.
    """
    if max_drop < 0:
        raise ValueError("max_drop must not be negative")
    values = dict(report.aggregate)
    values["abstention_accuracy"] = report.abstention_accuracy
    values["coverage"] = report.coverage

    failures: List[str] = []
    for name, floor in (thresholds or {}).items():
        if name not in values:
            raise ValueError("unknown metric in thresholds: " + str(name))
        if values[name] < floor:
            failures.append(
                "%s %.4f below threshold %.4f" % (name, values[name], floor)
            )
    for name, base in (baseline or {}).items():
        if name not in values:
            raise ValueError("unknown metric in baseline: " + str(name))
        allowed_floor = base - max_drop
        if values[name] < allowed_floor:
            failures.append(
                "%s %.4f dropped below baseline %.4f minus max_drop %.4f"
                % (name, values[name], base, max_drop)
            )
    return GateResult(passed=not failures, failures=tuple(failures))


def format_report(report: EvaluationReport) -> str:
    """Render a plain text report with per query rows and aggregates."""
    lines = []
    lines.append("RAG retrieval evaluation at k=%d" % report.k)
    lines.append(
        "queries=%d answerable=%d unanswerable=%d"
        % (report.total_queries, report.answerable_count,
           report.unanswerable_count)
    )
    lines.append(
        "%-16s %6s %6s %6s %6s %6s %8s"
        % ("query", "P@k", "R@k", "hit", "RR", "nDCG", "ctxP@k")
    )
    for r in report.per_query:
        suffix = ""
        if r.correct_abstention:
            suffix = " correct-abstention"
        elif r.false_abstention:
            suffix = " false-abstention"
        elif r.missed_abstention:
            suffix = " missed-abstention"
        lines.append(
            "%-16s %6.3f %6.3f %6.3f %6.3f %6.3f %8.3f%s"
            % (
                r.query_id,
                r.precision_at_k,
                r.recall_at_k,
                r.hit_at_k,
                r.reciprocal_rank,
                r.ndcg_at_k,
                r.context_precision_at_k,
                suffix,
            )
        )
    agg = report.aggregate
    lines.append(
        "aggregate P@k=%.3f R@k=%.3f hit=%.3f MRR=%.3f nDCG=%.3f ctxP@k=%.3f"
        % (
            agg["precision_at_k"],
            agg["recall_at_k"],
            agg["hit_rate_at_k"],
            agg["mrr"],
            agg["ndcg_at_k"],
            agg["context_precision_at_k"],
        )
    )
    lines.append(
        "abstention_accuracy=%.3f false_abstention_rate=%.3f coverage=%.3f"
        % (
            report.abstention_accuracy,
            report.false_abstention_rate,
            report.coverage,
        )
    )
    return "\n".join(lines)


def _demo_cases() -> List[QueryCase]:
    return [
        QueryCase(
            query_id="refund-window",
            retrieved=("c-refund", "c-shipping", "c-returns", "c-warranty"),
            relevance={"c-refund": 3, "c-returns": 1},
        ),
        QueryCase(
            query_id="reset-password",
            retrieved=("c-login", "c-reset", "c-profile"),
            relevance={"c-reset": 3, "c-login": 1},
        ),
        QueryCase(
            query_id="warranty-years",
            retrieved=("c-shipping", "c-pricing", "c-warranty"),
            relevance={"c-warranty": 2},
        ),
        QueryCase(
            query_id="stock-price",
            retrieved=("c-pricing", "c-about"),
            relevance={},
            answerable=False,
            abstained=True,
        ),
    ]


if __name__ == "__main__":
    demo_report = evaluate(_demo_cases(), k=3)
    print(format_report(demo_report))
    gate = regression_gate(
        demo_report,
        thresholds={"recall_at_k": 0.50, "mrr": 0.40, "ndcg_at_k": 0.50},
    )
    print("regression gate:", "PASS" if gate.passed else "FAIL")
    for failure in gate.failures:
        print("  -", failure)
