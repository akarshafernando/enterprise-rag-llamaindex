"""Retrieval evaluation: hit rate, recall@k and MRR.

The evaluation file is JSONL. Each line must contain a question and the file
names that contain the answer:

    {"question": "What is the refund window?", "relevant_files": ["refund-policy.md"]}
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from src.config import EVAL_FILE

MetadataKeys = ("file_name", "file_path")


@dataclass(frozen=True)
class Example:
    question: str
    relevant_files: frozenset[str]


@dataclass(frozen=True)
class ExampleResult:
    question: str
    hit: bool
    recall: float
    reciprocal_rank: float
    first_hit_rank: int | None


@dataclass(frozen=True)
class Report:
    k: int
    rows: list[ExampleResult]
    hit_rate: float
    recall: float
    mrr: float


def load_examples(path: Path | str = EVAL_FILE) -> list[Example]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Evaluation file not found: {path}. "
            "Add questions using the format described in the README."
        )

    examples: list[Example] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc

        question = (record.get("question") or "").strip()
        relevant = record.get("relevant_files") or record.get("relevant_sources") or []
        if not question:
            raise ValueError(f"{path}:{line_number}: missing 'question'")
        if not relevant:
            raise ValueError(f"{path}:{line_number}: missing 'relevant_files'")

        examples.append(
            Example(
                question=question,
                relevant_files=frozenset(Path(str(name)).name for name in relevant),
            )
        )

    if not examples:
        raise ValueError(f"No evaluation questions found in {path}")
    return examples


def node_files(node: object) -> set[str]:
    """Return the file names attached to a node or a NodeWithScore."""
    inner = getattr(node, "node", node)
    metadata = getattr(inner, "metadata", None) or {}
    return {
        Path(str(metadata[key])).name
        for key in MetadataKeys
        if metadata.get(key)
    }


def evaluate(
    examples: Iterable[Example],
    retrieve: Callable[[str], Iterable[object]],
    *,
    k: int = 5,
) -> Report:
    """Score a retrieval function against labelled questions."""
    if k < 1:
        raise ValueError("k must be at least 1")

    rows: list[ExampleResult] = []
    for example in examples:
        retrieved = list(retrieve(example.question))[:k]
        first_hit_rank: int | None = None
        found: set[str] = set()

        for rank, node in enumerate(retrieved, 1):
            matches = node_files(node) & example.relevant_files
            if not matches:
                continue
            found |= matches
            if first_hit_rank is None:
                first_hit_rank = rank

        rows.append(
            ExampleResult(
                question=example.question,
                hit=first_hit_rank is not None,
                recall=len(found) / len(example.relevant_files),
                reciprocal_rank=1 / first_hit_rank if first_hit_rank else 0.0,
                first_hit_rank=first_hit_rank,
            )
        )

    if not rows:
        raise ValueError("No examples to evaluate")

    count = len(rows)
    return Report(
        k=k,
        rows=rows,
        hit_rate=sum(row.hit for row in rows) / count,
        recall=sum(row.recall for row in rows) / count,
        mrr=sum(row.reciprocal_rank for row in rows) / count,
    )


def format_report(report: Report) -> str:
    lines = [f"Retrieval evaluation (k={report.k})"]
    for row in report.rows:
        status = f"rank {row.first_hit_rank}" if row.first_hit_rank else "MISS"
        lines.append(
            f"  [{status:>7}] recall={row.recall:.2f}  {row.question}"
        )
    lines.append(
        f"Summary: hit@{report.k}={report.hit_rate:.3f}  "
        f"recall@{report.k}={report.recall:.3f}  mrr={report.mrr:.3f}"
    )
    return "\n".join(lines)
