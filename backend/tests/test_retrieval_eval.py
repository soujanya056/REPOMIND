"""
Tests for the retrieval evaluation tooling (Phase 7.1 / P1.0). Pure unit tests: no database,
no embedding model download and no network. The real measurements are produced by
`python scripts/eval_retrieval.py` against your own database.
"""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts import eval_retrieval
from scripts import retrieval_eval_core as core

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
GOLD_PATH = BACKEND_DIR / "eval" / "retrieval_gold.json"


def chunk(file, symbol=None, sim=0.5, language="python"):
    return {"file_path": file, "symbol_name": symbol, "similarity": sim, "language": language,
            "start_line": 1, "end_line": 5}


# ---------------------------------------------------------------------------
# Gold set
# ---------------------------------------------------------------------------

class TestGoldSet:
    def test_gold_file_is_well_formed_and_sized(self):
        gold = core.load_gold(GOLD_PATH)
        assert core.validate_gold(gold) == []
        n = len(gold["questions"])
        assert 30 <= n <= 50
        texts = [q["question"] for q in gold["questions"]]
        assert len(set(texts)) == n

    def test_gold_covers_the_intended_categories(self):
        cats = {q["category"] for q in core.load_gold(GOLD_PATH)["questions"]}
        assert {"identifier", "behavior", "cross_file", "config", "data_model", "frontend", "non_code"} <= cats

    def test_every_gold_target_exists_in_the_working_tree(self):
        """Keeps the gold set honest: expected files and symbols must really exist."""
        gold = core.load_gold(GOLD_PATH)
        assert core.check_gold_against_tree(gold, REPO_ROOT) == []

    def test_check_gold_reports_missing_file_and_symbol(self, tmp_path):
        (tmp_path / "pkg").mkdir()
        (tmp_path / "pkg" / "mod.py").write_text("def real():\n    pass\n\nclass A:\n    def m(self):\n        pass\n")
        gold = {"questions": [
            {"id": "Q1", "category": "x", "question": "q", "targets": [
                {"file": "pkg/mod.py", "symbols": ["real", "A.m", "missing_fn"]},
                {"file": "pkg/nope.py"}]},
        ]}
        problems = core.check_gold_against_tree(gold, tmp_path)
        assert any("missing_fn" in p for p in problems)
        assert any("nope.py" in p for p in problems)
        assert not any("A.m" in p or "'real'" in p for p in problems)

    def test_check_gold_understands_typescript_declarations(self, tmp_path):
        (tmp_path / "a.tsx").write_text("export default function Home() {}\nexport const metadata = {};\ninterface Foo {}\n")
        gold = {"questions": [{"id": "Q1", "category": "x", "question": "q",
                               "targets": [{"file": "a.tsx", "symbols": ["Home", "metadata", "Foo"]}]}]}
        assert core.check_gold_against_tree(gold, tmp_path) == []

    def test_validate_gold_detects_problems(self):
        bad = {"questions": [
            {"id": "Q1", "category": "c", "question": "ok", "targets": [{"file": "a.py"}]},
            {"id": "Q1", "category": "c", "question": "dup id", "targets": [{"file": "a.py"}]},
            {"id": "Q3", "category": "", "question": " ", "targets": []},
            {"id": "Q4", "category": "c", "question": "q", "targets": [{"file": "a.py", "symbols": []}]},
        ]}
        text = "\n".join(core.validate_gold(bad))
        assert "duplicate id" in text and "empty question" in text and "missing category" in text
        assert "no targets" in text and "non-empty list" in text
        assert core.validate_gold({}) == ["gold set has no 'questions' list"]


# ---------------------------------------------------------------------------
# Matching semantics
# ---------------------------------------------------------------------------

class TestMatching:
    def test_symbol_matching_is_strict(self):
        assert core.symbol_matches("search_code_chunks", "search_code_chunks")
        assert core.symbol_matches("Settings.get_database_url", "Settings")      # member of expected class
        assert not core.symbol_matches("Settings", "Settings.get_database_url")  # whole class != expected method
        assert not core.symbol_matches("search_code", "search_code_chunks")
        assert not core.symbol_matches(None, "x")
        assert not core.symbol_matches("SettingsX.y", "Settings")

    def test_part_suffix_is_ignored_so_results_stay_comparable_after_chunk_splitting(self):
        assert core.symbol_matches("parse_code_content (part 2/3)", "parse_code_content")
        assert core.symbol_matches("A.m (part 1/2)", "A.m")

    def test_paths_are_normalised(self):
        assert core.normalize_path("backend\\app\\x.py") == "backend/app/x.py"
        assert core.normalize_path("./backend/x.py") == "backend/x.py"
        assert core.normalize_path("backend/.env.example") == "backend/.env.example"
        assert core.normalize_path(".env.example") == ".env.example"

    def test_target_matching_any_symbol_and_file_only_mode(self):
        tgt = {"file": "a.py", "symbols": ["f", "g"]}
        assert core.chunk_matches_target(chunk("a.py", "g"), tgt)
        assert not core.chunk_matches_target(chunk("a.py", "h"), tgt)
        assert core.chunk_matches_target(chunk("a.py", "h"), tgt, file_only=True)
        assert not core.chunk_matches_target(chunk("b.py", "f"), tgt)
        assert core.chunk_matches_target(chunk("a.py", None), {"file": "a.py"})  # file-only target

    def test_first_match_rank(self):
        results = [chunk("x.py", "a"), chunk("a.py", "h"), chunk("a.py", "f")]
        tgt = {"file": "a.py", "symbols": ["f"]}
        assert core.first_match_rank(results, tgt) == 3
        assert core.first_match_rank(results, tgt, file_only=True) == 2
        assert core.first_match_rank(results[:1], tgt) is None

    def test_target_status_classification(self):
        index = [chunk("a.py", "f"), chunk("a.py", "C.m")]
        assert core.target_status(index, {"file": "a.py", "symbols": ["f"]}) == "indexed"
        assert core.target_status(index, {"file": "a.py", "symbols": ["C"]}) == "indexed"
        assert core.target_status(index, {"file": "a.py"}) == "indexed"
        assert core.target_status(index, {"file": "a.py", "symbols": ["CONSTANT"]}) == "symbol_has_no_chunk"
        assert core.target_status(index, {"file": "README.md"}) == "file_not_indexed"


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _qr(qid, cat, chunks, targets, statuses=None):
    statuses = statuses or ["indexed"] * len(targets)
    ev = core.evaluate_question(chunks, targets, statuses)
    ev.update({"id": qid, "category": cat})
    return ev


class TestMetrics:
    def test_hit_recall_mrr_exact_values(self):
        q1 = _qr("Q1", "identifier", [chunk("a.py", "f"), chunk("z.py", "z")], [{"file": "a.py", "symbols": ["f"]}])
        q2 = _qr("Q2", "behavior",
                 [chunk("z.py"), chunk("z.py"), chunk("b.py", "g"), chunk("c.py", "h")],
                 [{"file": "b.py", "symbols": ["g"]}, {"file": "c.py", "symbols": ["h"]}, {"file": "d.py", "symbols": ["k"]}])
        q3 = _qr("Q3", "behavior", [chunk("z.py")], [{"file": "a.py", "symbols": ["f"]}])
        m = core.aggregate([q1, q2, q3], ks=(1, 3, 5))["symbol_level"]
        assert m["questions"] == 3
        assert m["hit@1"] == round(1 / 3, 4)       # only Q1
        assert m["hit@3"] == round(2 / 3, 4)       # Q1, Q2 (rank 3)
        assert m["recall@3"] == round((1 + 1 / 3 + 0) / 3, 4)   # Q2 found b.py only within top 3
        assert m["recall@5"] == round((1 + 2 / 3 + 0) / 3, 4)   # Q2 finds b.py and c.py by rank 4
        assert m["mrr"] == round((1 + 1 / 3 + 0) / 3, 4)

    def test_file_level_is_more_lenient_than_symbol_level(self):
        q = _qr("Q1", "x", [chunk("a.py", "wrong")], [{"file": "a.py", "symbols": ["right"]}])
        agg = core.aggregate([q], ks=(1,))
        assert agg["symbol_level"]["hit@1"] == 0.0 and agg["symbol_level"]["mrr"] == 0.0
        assert agg["file_level"]["hit@1"] == 1.0 and agg["file_level"]["mrr"] == 1.0

    def test_unreachable_targets_are_separated(self):
        q1 = _qr("Q1", "identifier", [chunk("a.py", "f")], [{"file": "a.py", "symbols": ["f"]}])
        q2 = _qr("Q2", "non_code", [chunk("a.py", "f")], [{"file": "README.md"}], statuses=["file_not_indexed"])
        agg = core.aggregate([q1, q2], ks=(1,))
        assert agg["symbol_level"]["questions"] == 2 and agg["symbol_level"]["hit@1"] == 0.5
        assert agg["symbol_level_reachable"]["questions"] == 1 and agg["symbol_level_reachable"]["hit@1"] == 1.0
        assert agg["targets"] == {"total": 2, "unreachable": {"file_not_indexed": 1}, "reachable": 1}
        assert agg["by_category_reachable"]["non_code"]["questions"] == 0
        assert agg["by_category_reachable"]["non_code"]["mrr"] is None

    def test_empty_input(self):
        agg = core.aggregate([], ks=(1,))
        assert agg["symbol_level"]["questions"] == 0 and agg["symbol_level"]["mrr"] is None

    def test_threshold_rejection_counts(self):
        q = _qr("Q1", "x",
                [chunk("a.py", "f", sim=0.30), chunk("b.py", "g", sim=0.08)],
                [{"file": "a.py", "symbols": ["f"]}, {"file": "b.py", "symbols": ["g"]}])
        q2 = _qr("Q2", "x", [chunk("c.py", "h", sim=0.03)], [{"file": "c.py", "symbols": ["h"]}])
        out = core.threshold_rejection([q, q2], {"search": 0.20, "rag": 0.10, "broad": 0.04})
        assert out["matched_targets"] == 3
        assert out["rejected_by_threshold"]["search"]["rejected"] == 2
        assert out["rejected_by_threshold"]["rag"]["rejected"] == 2
        assert out["rejected_by_threshold"]["broad"]["rejected"] == 1
        assert out["similarity_at_match"]["min"] == 0.03 and out["similarity_at_match"]["max"] == 0.3
        assert core.threshold_rejection([], {"t": 0.1}) == {"matched_targets": 0}


# ---------------------------------------------------------------------------
# Truncation statistics
# ---------------------------------------------------------------------------

class TestTruncation:
    def test_percentile(self):
        assert core.percentile([1, 2, 3, 4], 50) == 2.5
        assert core.percentile([5], 90) == 5.0
        assert core.percentile([1, 2, 3, 4, 5], 100) == 5.0

    def test_chunk_truncation_fits(self):
        r = core.chunk_truncation(total_tokens=100, header_tokens=30, max_seq_length=256)
        assert r == {"truncated": False, "tokens_dropped": 0, "code_tokens": 70,
                     "code_tokens_seen": 70, "code_fraction_seen": 1.0}

    def test_chunk_truncation_cuts_tail(self):
        r = core.chunk_truncation(total_tokens=500, header_tokens=36, max_seq_length=256)
        assert r["truncated"] and r["tokens_dropped"] == 244
        assert r["code_tokens"] == 464 and r["code_tokens_seen"] == 220
        assert r["code_fraction_seen"] == round(220 / 464, 4)

    def test_truncation_report_aggregates(self):
        chunks = [{"chunk_id": 1, "file_path": "a.py", "symbol_name": "f", "language": "python"},
                  {"chunk_id": 2, "file_path": "b.py", "symbol_name": "g", "language": "python"},
                  {"chunk_id": 3, "file_path": "c.ts", "symbol_name": "h", "language": "typescript"},
                  {"chunk_id": 4, "file_path": "d.ts", "symbol_name": "k", "language": "typescript"}]
        rep = core.truncation_report(chunks, token_counts=[100, 300, 1000, 200], header_counts=[30, 30, 30, 30], max_seq_length=256)
        assert rep["chunks"] == 4 and rep["truncated_chunks"] == 2 and rep["truncated_pct"] == 50.0
        assert rep["by_language"]["python"] == {"chunks": 2, "truncated_pct": 50.0}
        assert rep["by_language"]["typescript"]["truncated_pct"] == 50.0
        assert rep["worst_chunks"][0]["chunk_id"] == 3 and rep["worst_chunks"][0]["tokens_dropped"] == 744
        assert rep["tokens"]["max"] == 1000
        assert rep["chunks_seeing_less_than_half_of_code"] == 1  # only the 1000-token chunk (226/970)

    def test_empty_report(self):
        assert core.truncation_report([], [], [], 256) == {"chunks": 0}


# ---------------------------------------------------------------------------
# Script wiring
# ---------------------------------------------------------------------------

class TestScript:
    def test_check_gold_cli_works_without_database_or_model(self, capsys):
        assert eval_retrieval.main(["--check-gold"]) == 0
        assert "Gold set OK" in capsys.readouterr().out

    def test_check_gold_cli_fails_on_bad_gold(self, tmp_path, capsys):
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({"questions": [{"id": "Q1", "category": "c", "question": "q",
                                                  "targets": [{"file": "backend/app/nope.py"}]}]}))
        assert eval_retrieval.main(["--check-gold", "--gold", str(bad)]) == 1
        assert "file not found" in capsys.readouterr().out

    def test_measure_truncation_uses_production_formatter_and_model_tokenizer(self):
        pytest.importorskip("fastapi")  # embedding_service imports the web stack
        from types import SimpleNamespace

        def fake_tokenizer(batch, add_special_tokens=True, truncation=False, padding=False):
            return {"input_ids": [list(range(len(t.split()) + 2)) for t in batch]}

        fake_model = SimpleNamespace(tokenizer=fake_tokenizer, max_seq_length=40)
        index = [
            {"chunk_id": 1, "file_path": "a.py", "language": "python", "symbol_name": "short",
             "start_line": 1, "end_line": 2, "content": "x = 1"},
            {"chunk_id": 2, "file_path": "b.py", "language": "python", "symbol_name": "long_fn",
             "start_line": 1, "end_line": 90, "content": " ".join(f"tok{i}" for i in range(200))},
        ]
        with patch("app.services.embedding_service.get_embedding_model", return_value=fake_model):
            rep = eval_retrieval.measure_truncation(index)
        assert rep["chunks"] == 2 and rep["max_seq_length"] == 40
        assert rep["truncated_chunks"] == 1
        assert rep["worst_chunks"][0]["chunk_id"] == 2
        assert rep["header_tokens_median"] > 0  # the structured header is counted as consumed budget
