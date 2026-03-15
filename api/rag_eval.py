"""
RAG Evaluation Runner
Natural Hazards Insurance Advisor

Evaluates retrieval quality against the ground truth corpus.

Metrics:
  Recall@3  — correct chunk in top 3 results
  Recall@5  — correct chunk in top 5 results
  MRR       — mean reciprocal rank (1/rank of first correct chunk)
  Keyword@3 — any top-3 chunk contains expected keywords

Usage:
  DB_DSN="..." python3 api/rag_eval.py

  # Run specific category only
  DB_DSN="..." python3 api/rag_eval.py --category flood_nfip

  # Run specific difficulty
  DB_DSN="..." python3 api/rag_eval.py --difficulty hard

  # Save report to file
  DB_DSN="..." python3 api/rag_eval.py --output eval_report.json
"""

import json
import logging
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone

import psycopg2
import psycopg2.extras

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

DB_DSN = os.environ.get("DB_DSN", "postgresql://postgres:postgres@localhost/hazard_advisor")

sys.path.insert(0, os.path.dirname(__file__))
from rag_eval_corpus import EVAL_QUESTIONS, CATEGORIES


# ============================================================
# RETRIEVAL — calls rag_service directly
# ============================================================

def retrieve(query: str, top_k: int = 5) -> list[dict]:
    """Run a RAG query and return chunks with metadata."""
    from rag_service import RAGRetrievalService
    svc = RAGRetrievalService(db_dsn=DB_DSN)
    results = svc.retrieve(query=query, top_k=top_k)
    chunks = []
    for r in results:
        if hasattr(r, '__dict__'):
            r = r.__dict__
        chunks.append({
            "doc_name": r.get("doc_name", ""),       # display_name from rag.documents
            "section":  r.get("section_title", ""),
            "excerpt":  r.get("chunk_text", ""),
            "similarity": float(r.get("similarity", 0.0)),
        })
    return chunks


# ============================================================
# SCORING
# ============================================================

def score_result(
    question: dict,
    chunks: list[dict],
    top_k_recall: int = 3,
) -> dict:
    """
    Score retrieved chunks against ground truth.

    Returns dict with:
      recall_at_3, recall_at_5, mrr, keyword_hit_at_3,
      matched_rank, matched_doc, details
    """
    expected_doc = question.get("expected_doc")
    expected_section = question.get("expected_section")
    expected_keywords = [k.lower() for k in question.get("expected_keywords", [])]

    # Check each chunk
    recall_at_3 = False
    recall_at_5 = False
    mrr = 0.0
    keyword_hit_at_3 = False
    matched_rank = None
    matched_doc = None

    for rank, chunk in enumerate(chunks, 1):
        doc_name = chunk.get("doc_name", "")
        doc_name_lower = doc_name.lower()
        section = chunk.get("section", "")
        excerpt = chunk.get("excerpt", "").lower()

        # Match short_name against display_name
        doc_match = False
        if expected_doc:
            short_keywords = [w for w in expected_doc.replace("_", " ").split()
                              if len(w) > 3]
            doc_match = any(kw in doc_name_lower for kw in short_keywords)

        # Section match (partial)
        section_match = (
            not expected_section or
            any(word.lower() in section.lower() for word in expected_section.split()[:3])
        )

        # Keyword match in excerpt
        kw_match = all(kw in excerpt for kw in expected_keywords[:2])

        # Combined match
        is_match = doc_match and (section_match or kw_match)

        if not is_match and kw_match and rank <= 3:
            keyword_hit_at_3 = True

        if is_match and matched_rank is None:
            matched_rank = rank
            matched_doc = doc_name
            mrr = 1.0 / rank
            if rank <= 3:
                recall_at_3 = True
                keyword_hit_at_3 = True
            if rank <= 5:
                recall_at_5 = True

        # Keyword hit at 3
        if rank <= 3 and all(kw in excerpt for kw in expected_keywords):
            keyword_hit_at_3 = True

    return {
        "recall_at_3": recall_at_3,
        "recall_at_5": recall_at_5,
        "mrr": mrr,
        "keyword_hit_at_3": keyword_hit_at_3,
        "matched_rank": matched_rank,
        "matched_doc": matched_doc,
        "top_docs_retrieved": [c.get("doc_name", "") for c in chunks[:3]],
        "top_similarities": [round(c.get("similarity", 0), 3) for c in chunks[:3]],
    }


# ============================================================
# EVAL RUNNER
# ============================================================

def run_eval(
    questions: list[dict] = None,
    top_k: int = 5,
    verbose: bool = True,
) -> dict:
    """
    Run full evaluation. Returns report dict.
    """
    questions = questions or EVAL_QUESTIONS
    results = []
    category_scores = defaultdict(lambda: {
        "recall_at_3": [], "recall_at_5": [], "mrr": [], "keyword_hit_at_3": []
    })
    difficulty_scores = defaultdict(lambda: {
        "recall_at_3": [], "recall_at_5": [], "mrr": [], "keyword_hit_at_3": []
    })

    failures = []

    print(f"\nRunning {len(questions)} eval questions...")
    print("-" * 60)

    for i, q in enumerate(questions, 1):
        qid = q["id"]
        query = q["question"]
        category = q["category"]
        difficulty = q["difficulty"]

        try:
            t0 = time.time()
            chunks = retrieve(query, top_k=top_k)
            latency = round(time.time() - t0, 3)

            score = score_result(q, chunks)
            score["id"] = qid
            score["question"] = query
            score["category"] = category
            score["difficulty"] = difficulty
            score["latency_s"] = latency
            results.append(score)

            # Accumulate per-category and per-difficulty
            for metric in ["recall_at_3", "recall_at_5", "mrr", "keyword_hit_at_3"]:
                category_scores[category][metric].append(float(score[metric]))
                difficulty_scores[difficulty][metric].append(float(score[metric]))

            # Console output
            status = "✓" if score["recall_at_3"] else ("~" if score["keyword_hit_at_3"] else "✗")
            rank_str = f"rank {score['matched_rank']}" if score["matched_rank"] else "not found"
            if verbose:
                print(f"[{status}] {qid:<15} {rank_str:<12} sim={score['top_similarities'][:1]} | {query[:60]}")

            if not score["recall_at_3"]:
                failures.append({
                    "id": qid,
                    "question": query,
                    "expected_doc": q.get("expected_doc"),
                    "expected_section": q.get("expected_section"),
                    "got": score["top_docs_retrieved"],
                    "keyword_hit": score["keyword_hit_at_3"],
                    "difficulty": difficulty,
                })

        except Exception as e:
            logger.error(f"Error evaluating {qid}: {e}")
            results.append({
                "id": qid,
                "question": query,
                "error": str(e),
                "recall_at_3": False,
                "recall_at_5": False,
                "mrr": 0.0,
                "keyword_hit_at_3": False,
            })

    # Overall scores
    def avg(lst): return round(sum(lst) / len(lst), 3) if lst else 0.0

    overall = {
        "recall_at_3": avg([r["recall_at_3"] for r in results if "error" not in r]),
        "recall_at_5": avg([r["recall_at_5"] for r in results if "error" not in r]),
        "mrr": avg([r["mrr"] for r in results if "error" not in r]),
        "keyword_hit_at_3": avg([r["keyword_hit_at_3"] for r in results if "error" not in r]),
        "total_questions": len(questions),
        "passed_recall_at_3": sum(1 for r in results if r.get("recall_at_3")),
        "passed_keyword_at_3": sum(1 for r in results if r.get("keyword_hit_at_3")),
    }

    # Per-category breakdown
    by_category = {}
    for cat, scores in category_scores.items():
        by_category[cat] = {
            "name": CATEGORIES.get(cat, cat),
            "recall_at_3": avg(scores["recall_at_3"]),
            "recall_at_5": avg(scores["recall_at_5"]),
            "mrr": avg(scores["mrr"]),
            "keyword_hit_at_3": avg(scores["keyword_hit_at_3"]),
            "n": len(scores["recall_at_3"]),
        }

    # Per-difficulty breakdown
    by_difficulty = {}
    for diff, scores in difficulty_scores.items():
        by_difficulty[diff] = {
            "recall_at_3": avg(scores["recall_at_3"]),
            "mrr": avg(scores["mrr"]),
            "n": len(scores["recall_at_3"]),
        }

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "overall": overall,
        "by_category": by_category,
        "by_difficulty": by_difficulty,
        "failures": failures,
        "results": results,
    }

    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"  Recall@3:       {overall['recall_at_3']:.1%}  ({overall['passed_recall_at_3']}/{overall['total_questions']} questions)")
    print(f"  Recall@5:       {overall['recall_at_5']:.1%}")
    print(f"  MRR:            {overall['mrr']:.3f}")
    print(f"  Keyword Hit@3:  {overall['keyword_hit_at_3']:.1%}  ({overall['passed_keyword_at_3']}/{overall['total_questions']} questions)")

    print("\nBy Category:")
    for cat, scores in sorted(by_category.items(), key=lambda x: x[1]["recall_at_3"]):
        bar = "█" * int(scores["recall_at_3"] * 10) + "░" * (10 - int(scores["recall_at_3"] * 10))
        print(f"  {scores['name']:<40} {bar} {scores['recall_at_3']:.0%} (n={scores['n']})")

    print("\nBy Difficulty:")
    for diff in ["easy", "medium", "hard"]:
        if diff in by_difficulty:
            s = by_difficulty[diff]
            print(f"  {diff:<10} Recall@3={s['recall_at_3']:.0%}  MRR={s['mrr']:.3f}  (n={s['n']})")

    if failures:
        print(f"\nFailed ({len(failures)}):")
        for f in failures[:10]:  # show first 10
            kw = "~keyword" if f["keyword_hit"] else "✗"
            print(f"  [{kw}] {f['id']:<15} expected={f['expected_doc']}")
            print(f"         got={f['got'][:2]}")
        if len(failures) > 10:
            print(f"  ... and {len(failures) - 10} more")

    return report


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RAG Evaluation Runner")
    parser.add_argument("--category", help="Filter by category")
    parser.add_argument("--difficulty", help="Filter by difficulty (easy/medium/hard)")
    parser.add_argument("--output", help="Save JSON report to file")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-question output")
    args = parser.parse_args()

    questions = EVAL_QUESTIONS
    if args.category:
        questions = [q for q in questions if q["category"] == args.category]
        print(f"Filtering to category: {args.category} ({len(questions)} questions)")
    if args.difficulty:
        questions = [q for q in questions if q["difficulty"] == args.difficulty]
        print(f"Filtering to difficulty: {args.difficulty} ({len(questions)} questions)")

    report = run_eval(questions=questions, verbose=not args.quiet)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"\nReport saved to {args.output}")