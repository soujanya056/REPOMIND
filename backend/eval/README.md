# Retrieval evaluation (Phase 7.1 / P1.0)

Measures how well semantic search finds the right code for a fixed set of questions, so every
later change (chunking, embedding input, hybrid search, reranking) can be compared with a baseline.

- `retrieval_gold.json` – 44 questions about RepoMind with expected files and symbols.
- `../scripts/eval_retrieval.py` – read-only CLI (calls `search_code_chunks`; never writes to the DB).
- `results/` – JSON reports (git-ignored).

Metrics: HitRate@k, Recall@k (fraction of expected targets found in the top k), MRR, at symbol level
(strict) and file level (lenient); reachable-only views (targets that exist as indexed chunks);
threshold-rejection analysis; embedding truncation measurement is marked unavailable for the active
Gemini `gemini-embedding-001` (384-d) pipeline, where `format_chunk_for_embedding` caps code input at
`MAX_CODE_CHARS = 2000`.

## Prerequisite
The RepoMind repository itself must be imported, parsed and embedded in your database
(the gold paths are RepoMind paths). Targets whose file is not indexed are reported as
`file_not_indexed` rather than counted silently as misses.

## Commands (PowerShell, from `backend`)
```powershell
python scripts/eval_retrieval.py --check-gold            # validates gold vs working tree, no DB needed
python scripts/eval_retrieval.py --list-repositories
python scripts/eval_retrieval.py --repository-id <N> --label baseline
python scripts/eval_retrieval.py --repository-id <N> --label baseline --verbose   # per-question detail
python -m pytest tests/test_retrieval_eval.py -q
```
Send back the console summary or the `eval/results/baseline-*.json` file.
