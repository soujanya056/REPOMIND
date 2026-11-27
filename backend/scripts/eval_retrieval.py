"""
RepoMind retrieval evaluation baseline (Phase 7.1 / P1.0).

READ-ONLY. Measures, against a repository that is already imported, parsed and embedded in YOUR
database, using the SAME search function the API uses (search_code_chunks):

  * HitRate@k, Recall@k and MRR for the gold questions in eval/retrieval_gold.json
    (symbol-level and file-level, overall / reachable-only / per category)
  * how many useful results the configured similarity thresholds would have rejected
  * the embedding truncation rate, measured with the actual Sentence Transformers tokenizer on the
    exact text the embedding service produces (format_chunk_for_embedding)

It never writes to the database and never calls an LLM.

Run from the backend directory (PowerShell):

    python scripts/eval_retrieval.py --list-repositories
    python scripts/eval_retrieval.py --repository-id 1 --label baseline
    python scripts/eval_retrieval.py --check-gold            # offline: gold set vs the working tree
"""

import argparse
import json
import logging
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from scripts import retrieval_eval_core as core  # noqa: E402

DEFAULT_GOLD = BACKEND_DIR / "eval" / "retrieval_gold.json"
RESULTS_DIR = BACKEND_DIR / "eval" / "results"


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=BACKEND_DIR, capture_output=True, text=True, timeout=5
        )
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


def _fmt(value) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _print_metrics_block(title: str, m: dict, ks) -> None:
    print(f"  {title}  (questions scored: {m['questions']})")
    print("    " + "  ".join(f"hit@{k}={_fmt(m.get(f'hit@{k}'))}" for k in ks))
    print("    " + "  ".join(f"recall@{k}={_fmt(m.get(f'recall@{k}'))}" for k in ks) + f"  MRR={_fmt(m.get('mrr'))}")


def _resolve_repository(db, args):
    from app.models.repository import Repository

    if args.repository_id is not None:
        return db.query(Repository).filter(Repository.id == args.repository_id).first()
    if args.repository:
        owner, _, name = args.repository.partition("/")
        return (
            db.query(Repository)
            .filter(Repository.owner.ilike(owner), Repository.name.ilike(name))
            .first()
        )
    return None


def _load_index_chunks(db, repository_id: int):
    from app.models.code_chunk import CodeChunk
    from app.models.file import File

    rows = (
        db.query(CodeChunk.id, File.file_path, File.language, CodeChunk.symbol_name,
                 CodeChunk.start_line, CodeChunk.end_line, CodeChunk.content)
        .join(File, CodeChunk.file_id == File.id)
        .filter(File.repository_id == repository_id)
        .order_by(CodeChunk.id)
        .all()
    )
    return [
        {"chunk_id": r.id, "file_path": r.file_path, "language": r.language, "symbol_name": r.symbol_name,
         "start_line": r.start_line, "end_line": r.end_line, "content": r.content}
        for r in rows
    ]


def measure_truncation(index_chunks) -> dict:
    """Tokenize the production embedding input with the real model tokenizer."""
    from app.services.embedding_service import format_chunk_for_embedding, get_embedding_model

    model = get_embedding_model()
    tokenizer = model.tokenizer
    max_seq = int(model.max_seq_length)
    logging.getLogger("transformers").setLevel(logging.ERROR)

    texts, headers = [], []
    for c in index_chunks:
        text = format_chunk_for_embedding(
            file_path=c["file_path"], language=c["language"], symbol_name=c["symbol_name"],
            start_line=c["start_line"], end_line=c["end_line"], content=c["content"],
        )
        texts.append(text)
        headers.append(text.split("\n\n", 1)[0] + "\n\n")

    def count(batch):
        ids = tokenizer(batch, add_special_tokens=True, truncation=False, padding=False)["input_ids"]
        return [len(x) for x in ids]

    token_counts, header_counts = [], []
    for i in range(0, len(texts), 256):
        token_counts.extend(count(texts[i:i + 256]))
        # header alone, without the closing special token, approximates the tokens the header consumes
        header_counts.extend(max(0, n - 1) for n in count(headers[i:i + 256]))
    report = core.truncation_report(index_chunks, token_counts, header_counts, max_seq)
    report["tokenizer"] = type(tokenizer).__name__
    report["model_max_seq_length_source"] = "SentenceTransformer.max_seq_length"
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="RepoMind retrieval evaluation baseline (read-only).")
    ap.add_argument("--repository-id", type=int, help="ID of the imported repository to evaluate")
    ap.add_argument("--repository", help="owner/name of the imported repository (alternative to --repository-id)")
    ap.add_argument("--gold", type=Path, default=DEFAULT_GOLD, help="gold question file")
    ap.add_argument("--top-k", type=int, default=10, help="chunks retrieved per question (max SEARCH_MAX_TOP_K)")
    ap.add_argument("--threshold", type=float, default=0.0,
                    help="similarity threshold used while retrieving (0.0 measures ranking, not gating)")
    ap.add_argument("--label", default="baseline", help="label stored in the results file name and JSON")
    ap.add_argument("--output", type=Path, help="results JSON path (default: eval/results/<label>-<timestamp>.json)")
    ap.add_argument("--no-truncation", action="store_true", help="skip the tokenizer truncation measurement")
    ap.add_argument("--verbose", action="store_true", help="print the top results for every question")
    ap.add_argument("--list-repositories", action="store_true", help="list imported repositories and exit")
    ap.add_argument("--check-gold", action="store_true",
                    help="offline: validate the gold file and check it against the working tree, then exit")
    ap.add_argument("--tree-root", type=Path, default=BACKEND_DIR.parent,
                    help="source tree root for --check-gold (default: repository root)")
    args = ap.parse_args(argv)

    gold = core.load_gold(args.gold)
    problems = core.validate_gold(gold)
    if args.check_gold:
        problems += core.check_gold_against_tree(gold, args.tree_root)
        n = len(gold.get("questions", []))
        if problems:
            print(f"Gold set has {len(problems)} problem(s):")
            for p in problems:
                print("  -", p)
            return 1
        print(f"Gold set OK: {n} questions, every target file/symbol exists under {args.tree_root}")
        return 0
    if problems:
        print("Gold set is invalid:", *problems, sep="\n  - ")
        return 1

    # Heavy imports happen only now so --help and --check-gold work without the database or model.
    from app.core.config import settings
    from app.db.session import SessionLocal
    from app.models.embedding import Embedding  # noqa: F401  (ensures mappers are loaded)
    from app.services.search_service import get_embedding_availability, search_code_chunks

    ks = [k for k in core.DEFAULT_KS if k <= args.top_k] or [args.top_k]
    top_k = min(args.top_k, settings.SEARCH_MAX_TOP_K)
    if top_k != args.top_k:
        print(f"Note: --top-k {args.top_k} clamped to SEARCH_MAX_TOP_K={top_k}")

    db = SessionLocal()
    try:
        if args.list_repositories:
            from app.models.repository import Repository
            for r in db.query(Repository).order_by(Repository.id).all():
                print(f"  id={r.id}  {r.owner}/{r.name}  branch={r.default_branch}  status={r.status}")
            return 0

        repo = _resolve_repository(db, args)
        if repo is None:
            print("Repository not found. Use --list-repositories, then --repository-id N or --repository owner/name.")
            return 2

        availability = get_embedding_availability(db, repo.id)
        if not availability["has_active"]:
            print(f"Repository {repo.owner}/{repo.name} has no embeddings for the active model "
                  f"'{availability['active_model']}' (available: {availability['available_models']}). "
                  "Run parse + embed first.")
            return 2

        index_chunks = _load_index_chunks(db, repo.id)
        by_file = {}
        for c in index_chunks:
            by_file.setdefault(core.normalize_path(c["file_path"]), []).append(c)
        print(f"Repository: {repo.owner}/{repo.name} (id={repo.id}, branch={repo.default_branch}); "
              f"{len(index_chunks)} chunks in {len(by_file)} files; embedding model {availability['active_model']}")

        # Warm-up so model loading is not attributed to the first question.
        search_code_chunks(db, repo.id, "warm up", top_k=1, threshold=0.0)

        question_results = []
        latencies = []
        for q in gold["questions"]:
            statuses = [core.target_status(by_file.get(core.normalize_path(t["file"]), []), t) for t in q["targets"]]
            t0 = time.perf_counter()
            res = search_code_chunks(db, repo.id, q["question"], top_k=top_k, threshold=args.threshold)
            latencies.append((time.perf_counter() - t0) * 1000)
            chunks = res.get("results", [])
            ev = core.evaluate_question(chunks, q["targets"], statuses, ks)
            ev.update({
                "id": q["id"], "category": q["category"], "question": q["question"],
                "top_results": [
                    {"rank": i, "file_path": c["file_path"], "symbol_name": c.get("symbol_name"),
                     "lines": f"{c['start_line']}-{c['end_line']}", "similarity": c["similarity"]}
                    for i, c in enumerate(chunks[:5], 1)
                ],
            })
            question_results.append(ev)
            if args.verbose:
                print(f"\n{q['id']} [{q['category']}] {q['question']}")
                for tr in ev["targets"]:
                    print(f"   target {tr['file']} {tr['symbols'] or ''}: status={tr['status']} "
                          f"rank={tr['rank']} file_rank={tr['file_rank']}")
                for r in ev["top_results"]:
                    print(f"     {r['rank']}. {r['similarity']:.3f}  {r['file_path']}:{r['lines']}  {r['symbol_name'] or '-'}")

        metrics = core.aggregate(question_results, ks)
        thresholds = {
            "SEARCH_SIMILARITY_THRESHOLD": settings.SEARCH_SIMILARITY_THRESHOLD,
            "RAG_SIMILARITY_THRESHOLD": settings.RAG_SIMILARITY_THRESHOLD,
            "RAG_BROAD_QUERY_THRESHOLD": settings.RAG_BROAD_QUERY_THRESHOLD,
            "RAG_FALLBACK_MIN_SIMILARITY": getattr(settings, "RAG_FALLBACK_MIN_SIMILARITY", 0.05),
        }
        rejection = core.threshold_rejection(question_results, thresholds)

        truncation = None
        if not args.no_truncation:
            print("Measuring embedding truncation with the model tokenizer ...")
            truncation = measure_truncation(index_chunks)

        output = {
            "label": args.label,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "git_commit": _git_commit(),
            "repository": {"id": repo.id, "name": f"{repo.owner}/{repo.name}", "branch": repo.default_branch,
                           "chunks": len(index_chunks), "files_with_chunks": len(by_file)},
            "config": {
                "embedding_model": availability["active_model"], "top_k": top_k, "ks": ks,
                "retrieval_threshold": args.threshold, "thresholds": thresholds,
                "gold_file": str(args.gold.name), "gold_questions": len(gold["questions"]),
            },
            "metrics": metrics,
            "threshold_rejection": rejection,
            "truncation": truncation,
            "latency_ms": {"median": round(statistics.median(latencies), 1),
                           "max": round(max(latencies), 1)},
            "questions": question_results,
        }
    finally:
        db.close()

    out_path = args.output or RESULTS_DIR / f"{args.label}-{datetime.now():%Y%m%d-%H%M%S}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    # ---- console summary ----
    print("\n================ RETRIEVAL BASELINE ================")
    t = metrics["targets"]
    print(f"Targets: {t['total']} total, {t['reachable']} reachable, unreachable: {t['unreachable'] or 'none'}")
    print("\nSymbol-level (strict: right file AND right symbol)")
    _print_metrics_block("all targets", metrics["symbol_level"], ks)
    _print_metrics_block("reachable targets only", metrics["symbol_level_reachable"], ks)
    print("\nFile-level (right file, any chunk)")
    _print_metrics_block("all targets", metrics["file_level"], ks)
    _print_metrics_block("reachable targets only", metrics["file_level_reachable"], ks)
    print("\nBy category (symbol-level, reachable only)")
    for cat, m in metrics["by_category_reachable"].items():
        print(f"  {cat:11s} n={m['questions']:2d}  hit@5={_fmt(m.get('hit@5'))}  recall@5={_fmt(m.get('recall@5'))}  MRR={_fmt(m.get('mrr'))}")
    if rejection.get("matched_targets"):
        s = rejection["similarity_at_match"]
        print(f"\nSimilarity of correctly retrieved targets: min={s['min']} median={s['median']} max={s['max']}")
        for name, r in rejection["rejected_by_threshold"].items():
            print(f"  would be rejected by {name}={r['threshold']}: {r['rejected']} of {rejection['matched_targets']} ({r['fraction']:.0%})")
    if truncation and truncation.get("chunks"):
        tr = truncation
        print(f"\nEmbedding truncation (max_seq_length={tr['max_seq_length']}, tokenizer={tr['tokenizer']})")
        print(f"  chunks truncated: {tr['truncated_chunks']} of {tr['chunks']} ({tr['truncated_pct']}%)")
        print(f"  chunks whose model input shows < 50% of their code: {tr['chunks_seeing_less_than_half_of_code']} "
              f"({tr['chunks_seeing_less_than_half_of_code_pct']}%)")
        print(f"  mean fraction of code tokens seen: {tr['mean_code_fraction_seen']:.3f}; "
              f"header tokens (median): {tr['header_tokens_median']}")
        print(f"  tokens per input: median={tr['tokens']['median']} p90={tr['tokens']['p90']} max={tr['tokens']['max']}")
    print(f"\nMedian query latency: {output['latency_ms']['median']} ms")
    print(f"Full results written to: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
