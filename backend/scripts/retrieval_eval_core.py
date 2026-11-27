"""
Retrieval evaluation core (Phase 7.1 / P1.0).

Pure, dependency-free helpers: gold-set loading and validation, target matching,
Recall@k / HitRate@k / MRR, threshold-rejection analysis, and embedding truncation
statistics. Nothing here touches the database, the embedding model or the network, so it
is unit-tested in tests/test_retrieval_eval.py. scripts/eval_retrieval.py wires it to the
real database and the real Sentence Transformers tokenizer.

Definitions (used consistently so runs before/after each change are comparable)
-------------------------------------------------------------------------------
target        : {"file": path, "symbols": [..]?}. Satisfied by a retrieved chunk when the file
                matches and, if symbols are listed, the chunk symbol matches ANY of them.
symbol match  : strict. chunk symbol (with any " (part k/n)" suffix removed) equals the expected
                symbol, or is a member of it ("Class.method" satisfies expected "Class").
                A whole-class chunk does NOT satisfy an expected method symbol.
file match    : the chunk is in the expected file (symbol ignored). Reported as the "file_" view.
HitRate@k     : fraction of questions where at least one target is satisfied in the top k.
Recall@k      : mean over questions of (targets satisfied in top k) / (number of targets).
MRR           : mean over questions of 1 / rank of the first chunk satisfying any target
                (0 when none within the retrieved list).
reachable     : a target is "reachable" when the index contains a chunk that could satisfy it.
                *_reachable metrics ignore unreachable targets, separating "ranked badly" from
                "never indexed" (for example README, SQL and Docker files, which Phase 4 does not parse).
"""

import ast
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

DEFAULT_KS = (1, 3, 5, 10)
_PART_SUFFIX = re.compile(r"\s*\(part\s+\d+\s*/\s*\d+\)\s*$", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Gold set
# ---------------------------------------------------------------------------

def load_gold(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def validate_gold(gold: Dict[str, Any]) -> List[str]:
    """Return a list of problems (empty when the gold set is well formed)."""
    problems: List[str] = []
    questions = gold.get("questions")
    if not isinstance(questions, list) or not questions:
        return ["gold set has no 'questions' list"]
    seen = set()
    for i, q in enumerate(questions):
        qid = q.get("id")
        where = f"question #{i + 1} ({qid})"
        if not qid or qid in seen:
            problems.append(f"{where}: missing or duplicate id")
        seen.add(qid)
        if not (q.get("question") or "").strip():
            problems.append(f"{where}: empty question text")
        if not q.get("category"):
            problems.append(f"{where}: missing category")
        targets = q.get("targets")
        if not isinstance(targets, list) or not targets:
            problems.append(f"{where}: no targets")
            continue
        for t in targets:
            if not (t.get("file") or "").strip():
                problems.append(f"{where}: target without 'file'")
            if "symbols" in t and (not isinstance(t["symbols"], list) or not t["symbols"]):
                problems.append(f"{where}: 'symbols' must be a non-empty list when present")
    return problems


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

def normalize_path(path: Optional[str]) -> str:
    return re.sub(r"^(?:\./)+", "", (path or "").replace("\\", "/").strip())


def normalize_symbol(symbol: Optional[str]) -> str:
    return _PART_SUFFIX.sub("", symbol or "").strip()


def symbol_matches(chunk_symbol: Optional[str], expected: str) -> bool:
    cs = normalize_symbol(chunk_symbol)
    if not cs:
        return False
    return cs == expected or cs.startswith(expected + ".")


def chunk_matches_target(chunk: Dict[str, Any], target: Dict[str, Any], file_only: bool = False) -> bool:
    if normalize_path(chunk.get("file_path")) != normalize_path(target["file"]):
        return False
    symbols = target.get("symbols")
    if file_only or not symbols:
        return True
    return any(symbol_matches(chunk.get("symbol_name"), s) for s in symbols)


def first_match_rank(chunks: Sequence[Dict[str, Any]], target: Dict[str, Any], file_only: bool = False) -> Optional[int]:
    for rank, chunk in enumerate(chunks, 1):
        if chunk_matches_target(chunk, target, file_only):
            return rank
    return None


def target_status(index_chunks: Iterable[Dict[str, Any]], target: Dict[str, Any]) -> str:
    """
    Classify a target against the indexed chunks (dicts with file_path / symbol_name).
    One of: "indexed", "file_not_indexed", "symbol_has_no_chunk".
    """
    tfile = normalize_path(target["file"])
    in_file = [c for c in index_chunks if normalize_path(c.get("file_path")) == tfile]
    if not in_file:
        return "file_not_indexed"
    if not target.get("symbols"):
        return "indexed"
    if any(chunk_matches_target(c, target) for c in in_file):
        return "indexed"
    return "symbol_has_no_chunk"


# ---------------------------------------------------------------------------
# Per-question evaluation and aggregation
# ---------------------------------------------------------------------------

def evaluate_question(
    chunks: Sequence[Dict[str, Any]],
    targets: Sequence[Dict[str, Any]],
    statuses: Sequence[str],
    ks: Sequence[int] = DEFAULT_KS,
) -> Dict[str, Any]:
    """
    Score one question. `chunks` is the ranked retrieval list (best first), each with
    file_path, symbol_name and similarity.
    """
    per_target = []
    for tgt, status in zip(targets, statuses):
        rank = first_match_rank(chunks, tgt)
        frank = first_match_rank(chunks, tgt, file_only=True)
        sim = chunks[rank - 1].get("similarity") if rank else None
        per_target.append(
            {
                "file": tgt["file"],
                "symbols": tgt.get("symbols"),
                "status": status,
                "rank": rank,
                "file_rank": frank,
                "similarity_at_match": sim,
            }
        )
    return {"targets": per_target, "retrieved": len(chunks)}


def _metrics_for(per_question: List[List[Dict[str, Any]]], ks: Sequence[int], rank_key: str) -> Dict[str, Any]:
    """per_question: list (one per question) of per-target dicts to score. Empty lists are skipped."""
    scored = [pt for pt in per_question if pt]
    n = len(scored)
    out: Dict[str, Any] = {"questions": n}
    if n == 0:
        for k in ks:
            out[f"hit@{k}"] = None
            out[f"recall@{k}"] = None
        out["mrr"] = None
        return out
    for k in ks:
        hits = 0
        recall_sum = 0.0
        for targets in scored:
            found = sum(1 for t in targets if t[rank_key] is not None and t[rank_key] <= k)
            hits += 1 if found else 0
            recall_sum += found / len(targets)
        out[f"hit@{k}"] = round(hits / n, 4)
        out[f"recall@{k}"] = round(recall_sum / n, 4)
    rr = []
    for targets in scored:
        ranks = [t[rank_key] for t in targets if t[rank_key] is not None]
        rr.append(1.0 / min(ranks) if ranks else 0.0)
    out["mrr"] = round(sum(rr) / n, 4)
    return out


def aggregate(question_results: List[Dict[str, Any]], ks: Sequence[int] = DEFAULT_KS) -> Dict[str, Any]:
    """
    question_results: [{"id", "category", "targets": [...per-target dicts from evaluate_question...]}].
    Returns overall, reachable-only and per-category metrics at symbol level and file level.
    """
    all_targets = [q["targets"] for q in question_results]
    reachable = [[t for t in q["targets"] if t["status"] == "indexed"] for q in question_results]

    result: Dict[str, Any] = {
        "symbol_level": _metrics_for(all_targets, ks, "rank"),
        "file_level": _metrics_for(all_targets, ks, "file_rank"),
        "symbol_level_reachable": _metrics_for(reachable, ks, "rank"),
        "file_level_reachable": _metrics_for(reachable, ks, "file_rank"),
    }
    by_cat: Dict[str, List[List[Dict[str, Any]]]] = defaultdict(list)
    for q, r in zip(question_results, reachable):
        by_cat[q["category"]].append(r)
    result["by_category_reachable"] = {
        cat: _metrics_for(rows, ks, "rank") for cat, rows in sorted(by_cat.items())
    }
    n_targets = sum(len(q["targets"]) for q in question_results)
    unreachable = defaultdict(int)
    for q in question_results:
        for t in q["targets"]:
            if t["status"] != "indexed":
                unreachable[t["status"]] += 1
    result["targets"] = {
        "total": n_targets,
        "unreachable": dict(unreachable),
        "reachable": n_targets - sum(unreachable.values()),
    }
    return result


def threshold_rejection(
    question_results: List[Dict[str, Any]],
    thresholds: Dict[str, float],
) -> Dict[str, Any]:
    """
    Among reachable targets that WERE retrieved (strict rank found), how many would a similarity
    threshold have rejected? Answers "do the thresholds throw away useful results?".
    """
    matched = [
        t["similarity_at_match"]
        for q in question_results
        for t in q["targets"]
        if t["status"] == "indexed" and t["rank"] is not None and t["similarity_at_match"] is not None
    ]
    out: Dict[str, Any] = {"matched_targets": len(matched)}
    if not matched:
        return out
    ordered = sorted(matched)
    out["similarity_at_match"] = {
        "min": round(ordered[0], 4),
        "p25": round(percentile(ordered, 25), 4),
        "median": round(percentile(ordered, 50), 4),
        "p75": round(percentile(ordered, 75), 4),
        "max": round(ordered[-1], 4),
    }
    out["rejected_by_threshold"] = {
        name: {
            "threshold": thr,
            "rejected": sum(1 for s in matched if s < thr),
            "fraction": round(sum(1 for s in matched if s < thr) / len(matched), 4),
        }
        for name, thr in thresholds.items()
    }
    return out


# ---------------------------------------------------------------------------
# Truncation statistics
# ---------------------------------------------------------------------------

def percentile(sorted_values: Sequence[float], pct: float) -> float:
    """Linear-interpolated percentile of an ascending list."""
    if not sorted_values:
        return float("nan")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * pct / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    return float(sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo))


def chunk_truncation(total_tokens: int, header_tokens: int, max_seq_length: int) -> Dict[str, Any]:
    """
    How much of one embedding input the model actually reads.
    total_tokens includes special tokens and the structured header; the model keeps the first
    max_seq_length tokens and ignores the rest.
    """
    seen = min(total_tokens, max_seq_length)
    code_total = max(0, total_tokens - header_tokens)
    code_seen = max(0, seen - header_tokens)
    return {
        "truncated": total_tokens > max_seq_length,
        "tokens_dropped": max(0, total_tokens - max_seq_length),
        "code_tokens": code_total,
        "code_tokens_seen": code_seen,
        "code_fraction_seen": round(code_seen / code_total, 4) if code_total else 1.0,
    }


def truncation_report(
    chunks: Sequence[Dict[str, Any]],
    token_counts: Sequence[int],
    header_counts: Sequence[int],
    max_seq_length: int,
    worst_n: int = 10,
) -> Dict[str, Any]:
    """
    chunks: dicts with chunk_id, file_path, symbol_name, language. token_counts/header_counts are
    aligned with chunks and measured with the real tokenizer on the production embedding input.
    """
    n = len(chunks)
    if n == 0:
        return {"chunks": 0}
    rows = [chunk_truncation(t, h, max_seq_length) for t, h in zip(token_counts, header_counts)]
    truncated = [r["truncated"] for r in rows]
    totals = sorted(token_counts)
    fractions = [r["code_fraction_seen"] for r in rows]

    by_lang: Dict[str, Dict[str, Any]] = {}
    groups: Dict[str, List[int]] = defaultdict(list)
    for i, c in enumerate(chunks):
        groups[c.get("language") or "unknown"].append(i)
    for lang, idxs in sorted(groups.items()):
        by_lang[lang] = {
            "chunks": len(idxs),
            "truncated_pct": round(100.0 * sum(1 for i in idxs if truncated[i]) / len(idxs), 1),
        }

    worst_idx = sorted(range(n), key=lambda i: (-rows[i]["tokens_dropped"], chunks[i].get("chunk_id") or 0))[:worst_n]
    return {
        "chunks": n,
        "max_seq_length": max_seq_length,
        "truncated_chunks": sum(truncated),
        "truncated_pct": round(100.0 * sum(truncated) / n, 1),
        "chunks_seeing_less_than_half_of_code": sum(1 for f in fractions if f < 0.5),
        "chunks_seeing_less_than_half_of_code_pct": round(100.0 * sum(1 for f in fractions if f < 0.5) / n, 1),
        "mean_code_fraction_seen": round(sum(fractions) / n, 4),
        "tokens": {
            "median": round(percentile(totals, 50), 1),
            "p90": round(percentile(totals, 90), 1),
            "p99": round(percentile(totals, 99), 1),
            "max": totals[-1],
        },
        "header_tokens_median": round(percentile(sorted(header_counts), 50), 1),
        "by_language": by_lang,
        "worst_chunks": [
            {
                "chunk_id": chunks[i].get("chunk_id"),
                "file_path": chunks[i].get("file_path"),
                "symbol_name": chunks[i].get("symbol_name"),
                "total_tokens": token_counts[i],
                "tokens_dropped": rows[i]["tokens_dropped"],
                "code_fraction_seen": rows[i]["code_fraction_seen"],
            }
            for i in worst_idx
        ],
    }


# ---------------------------------------------------------------------------
# Gold-set check against a source tree (no database needed)
# ---------------------------------------------------------------------------

_TS_DECL = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?"
    r"(?:function\*?|class|interface|type|enum|const|let|var)\s+([A-Za-z_$][\w$]*)",
    re.MULTILINE,
)


def python_symbols(source: str) -> set:
    """Top-level functions, classes and 'Class.method' names defined in Python source."""
    names = set()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return names
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.ClassDef):
            names.add(node.name)
            for member in node.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    names.add(f"{node.name}.{member.name}")
    return names


def check_gold_against_tree(gold: Dict[str, Any], root: Path) -> List[str]:
    """Verify every target file exists under `root` and every Python/TS symbol is defined there."""
    problems: List[str] = []
    for q in gold.get("questions", []):
        for t in q.get("targets", []):
            path = Path(root) / t["file"]
            if not path.is_file():
                problems.append(f"{q['id']}: file not found: {t['file']}")
                continue
            symbols = t.get("symbols")
            if not symbols:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if path.suffix == ".py":
                defined = python_symbols(text)
            elif path.suffix in (".ts", ".tsx", ".js", ".jsx"):
                defined = set(_TS_DECL.findall(text))
            else:
                continue
            for s in symbols:
                if s not in defined:
                    problems.append(f"{q['id']}: symbol '{s}' not defined in {t['file']}")
    return problems
