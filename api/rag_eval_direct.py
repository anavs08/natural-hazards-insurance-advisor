"""
RAG Evaluation — Direct Claude Judge (no RAGAS, no LangChain)
=============================================================
Implements faithfulness, answer_relevancy, context_precision, context_recall
directly with the Anthropic SDK. No markdown fence issues.

Usage:
  ANTHROPIC_API_KEY="..." DB_DSN="postgresql://..." \
    python3 api/rag_eval_direct.py evaluate --limit 5 --output ragas_test.json
"""

import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone

import anthropic
import psycopg2
import psycopg2.extras

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DB_DSN = os.environ.get("DB_DSN", "postgresql://postgres:postgres@localhost/hazard_advisor")
try:
    from dotenv import load_dotenv; load_dotenv()
except ImportError:
    pass

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
JUDGE_MODEL = "claude-haiku-4-5-20251001"   # fast + cheap for bulk judging
ANSWER_MODEL = "claude-haiku-4-5-20251001"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ─────────────────────────────────────────────
# Anthropic judge — raw SDK, no LangChain
# ─────────────────────────────────────────────

def _call(prompt: str, max_tokens: int = 300) -> str:
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    resp = client.messages.create(
        model=JUDGE_MODEL,
        max_tokens=max_tokens,
        system=(
            "You are an evaluation judge. "
            "Respond ONLY with raw JSON — no markdown, no backticks, no explanation."
        ),
        messages=[{"role": "user", "content": prompt}],
    )
    text = resp.content[0].text.strip()
    # Defensive strip
    import re
    text = re.sub(r'^```(?:json)?\n?', '', text)
    text = re.sub(r'\n?```$', '', text).strip()
    return text


def _float(text: str, key: str) -> float:
    try:
        return float(json.loads(text).get(key, 0))
    except Exception:
        import re
        nums = re.findall(r'0?\.\d+|\d+\.?\d*', text)
        return float(nums[0]) if nums else 0.5


# ─────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────

def faithfulness(question: str, answer: str, contexts: list[str]) -> float:
    ctx = "\n\n---\n\n".join(contexts[:3])[:2000]
    # Step 1: extract claims
    try:
        claims_raw = _call(
            f'List every factual claim made in this answer.\n\nAnswer: {answer}\n\n'
            f'Respond with JSON: {{"claims":["claim 1","claim 2"]}}',
            max_tokens=400,
        )
        claims = json.loads(claims_raw).get("claims", [])
    except Exception:
        return 0.5
    if not claims:
        return 1.0
    # Step 2: verify each claim
    supported = 0
    for claim in claims[:6]:
        try:
            r = _call(
                f'Is this claim directly supported by the context?\n\n'
                f'Claim: {claim}\n\nContext:\n{ctx}\n\n'
                f'Respond: {{"supported":true}} or {{"supported":false}}',
                max_tokens=60,
            )
            if json.loads(r).get("supported", False):
                supported += 1
        except Exception:
            supported += 0.5
    return round(supported / len(claims), 3)


def answer_relevancy(question: str, answer: str) -> float:
    r = _call(
        f'Rate 0.0–1.0: does this answer address the question?\n\n'
        f'Question: {question}\nAnswer: {answer}\n\n'
        f'1.0=fully addresses, 0.5=partially, 0.0=not at all\n\n'
        f'Respond: {{"score":0.0}}',
        max_tokens=60,
    )
    return round(_float(r, "score"), 3)


def context_precision(question: str, contexts: list[str]) -> float:
    relevant = 0
    for ctx in contexts[:5]:
        try:
            r = _call(
                f'Is this chunk relevant to answering the question?\n\n'
                f'Question: {question}\nChunk: {ctx[:600]}\n\n'
                f'Respond: {{"relevant":true}} or {{"relevant":false}}',
                max_tokens=40,
            )
            if json.loads(r).get("relevant", False):
                relevant += 1
        except Exception:
            relevant += 0.5
    return round(relevant / min(len(contexts), 5), 3)


def context_recall(question: str, reference: str, contexts: list[str]) -> float:
    if not reference:
        return 0.0
    ctx = "\n\n---\n\n".join(contexts[:3])[:2000]
    r = _call(
        f'Rate 0.0–1.0: how much of the reference answer could be derived '
        f'from the context alone?\n\n'
        f'Reference: {reference}\n\nContext:\n{ctx}\n\n'
        f'1.0=all key info present, 0.5=some, 0.0=none\n\n'
        f'Respond: {{"score":0.0}}',
        max_tokens=60,
    )
    return round(_float(r, "score"), 3)


def score_sample(sample: dict) -> dict:
    q  = sample["user_input"]
    a  = sample["response"]
    cs = sample["retrieved_contexts"]
    ref = sample.get("reference", "")
    scores = {}
    scores["faithfulness"]      = faithfulness(q, a, cs);     time.sleep(0.15)
    scores["answer_relevancy"]  = answer_relevancy(q, a);     time.sleep(0.15)
    scores["context_precision"] = context_precision(q, cs);   time.sleep(0.15)
    if ref:
        scores["context_recall"] = context_recall(q, ref, cs); time.sleep(0.15)
    return scores


# ─────────────────────────────────────────────
# RAG pipeline
# ─────────────────────────────────────────────

def retrieve(query: str, top_k: int = 5) -> list[dict]:
    from rag_service import RAGRetrievalService
    svc = RAGRetrievalService(db_dsn=DB_DSN)
    results = svc.retrieve(query=query, top_k=top_k)
    out = []
    for r in results:
        if hasattr(r, "__dict__"): r = r.__dict__
        out.append({
            "doc_name": r.get("doc_name", ""),
            "section":  r.get("section_title", ""),
            "text":     r.get("chunk_text", ""),
        })
    return out


def answer(question: str, chunks: list[dict]) -> str:
    if not chunks:
        return "No relevant information found."
    ctx = "\n\n---\n\n".join(
        f"[{c['doc_name']} — {c['section']}]\n{c['text']}" for c in chunks
    )
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    resp = client.messages.create(
        model=ANSWER_MODEL,
        max_tokens=400,
        system=(
            "You are a natural hazard insurance advisor. "
            "Answer using ONLY the provided context. Be concise."
        ),
        messages=[{"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {question}"}],
    )
    return resp.content[0].text


def build_samples(questions: list[dict]) -> list[dict]:
    samples = []
    for i, q in enumerate(questions, 1):
        question = q.get("question", "")
        reference = q.get("reference") or q.get("expected_answer", "")
        logger.info(f"[{i}/{len(questions)}] {question[:70]}")
        try:
            chunks  = retrieve(question, top_k=5)
            ans     = answer(question, chunks)
            samples.append({
                "user_input":          question,
                "retrieved_contexts":  [c["text"] for c in chunks],
                "response":            ans,
                "reference":           reference,
            })
            time.sleep(0.1)
        except Exception as e:
            logger.error(f"Pipeline error: {e}")
    return samples


# ─────────────────────────────────────────────
# Evaluation runner
# ─────────────────────────────────────────────

def run_evaluate(questions: list[dict], output_file: str = None) -> dict:
    logger.info(f"Building RAG samples for {len(questions)} questions...")
    samples = build_samples(questions)
    if not samples:
        print("No samples — check API key and DB.")
        return {}

    print(f"\nScoring {len(samples)} samples (sequential, ~{len(samples)*2}s)...")
    print("-" * 70)

    all_scores = defaultdict(list)
    per_sample = []

    for i, sample in enumerate(samples, 1):
        q = sample["user_input"][:50]
        try:
            scores = score_sample(sample)
            per_sample.append({"question": sample["user_input"], **scores})
            for k, v in scores.items():
                all_scores[k].append(v)
            line = "  ".join(f"{k[:5]}={v:.2f}" for k, v in scores.items())
            print(f"[{i:2d}] {q:<50} {line}")
        except Exception as e:
            logger.error(f"Scoring error sample {i}: {e}")

    def avg(lst): return round(sum(lst)/len(lst), 3) if lst else 0.0
    overall = {k: avg(v) for k, v in all_scores.items()}

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    for metric, score in overall.items():
        bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
        print(f"  {metric:<22} {bar} {score:.3f}")
    print(f"\n  n={len(per_sample)}  judge={JUDGE_MODEL}")
    print(f"  {datetime.now(timezone.utc).isoformat()}")

    if output_file:
        report = {
            "timestamp":  datetime.now(timezone.utc).isoformat(),
            "judge":      JUDGE_MODEL,
            "n":          len(per_sample),
            "overall":    overall,
            "per_sample": per_sample,
        }
        with open(output_file, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nSaved → {output_file}")

    return overall


# ─────────────────────────────────────────────
# Question generation
# ─────────────────────────────────────────────

def load_chunks() -> list[dict]:
    conn = psycopg2.connect(DB_DSN, cursor_factory=psycopg2.extras.RealDictCursor)
    cur  = conn.cursor()
    cur.execute("""
        SELECT c.chunk_text, c.section_title, d.short_name, d.display_name
        FROM rag.chunks c JOIN rag.documents d ON c.doc_id = d.doc_id
        ORDER BY d.short_name, c.chunk_index
    """)
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def gen_questions(chunk: dict, n: int = 5) -> list[dict]:
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    resp = client.messages.create(
        model=JUDGE_MODEL,
        max_tokens=800,
        system="Return only a raw JSON array. No markdown. No backticks.",
        messages=[{"role": "user", "content":
            f"Generate {n} insurance questions this excerpt directly answers.\n"
            f"Source: {chunk['display_name']} — {chunk['section_title']}\n"
            f"Excerpt: {chunk['chunk_text'][:1200]}\n\n"
            f'Return: [{{"question":"...","reference":"2-3 sentence answer"}}]'
        }],
    )
    text = resp.content[0].text.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
    try:
        items = json.loads(text)
        return [{"question": i["question"], "reference": i["reference"],
                 "source_doc": chunk["short_name"], "source_section": chunk["section_title"]}
                for i in items if "question" in i]
    except Exception as e:
        logger.warning(f"Gen failed {chunk['short_name']}: {e}")
        return []


def generate_all(chunks_per_doc=3, questions_per_chunk=5, output="generated_questions.json"):
    chunks = load_chunks()
    by_doc = defaultdict(list)
    for c in chunks:
        by_doc[c["short_name"]].append(c)
    sampled = []
    for dc in by_doc.values():
        dc.sort(key=lambda x: len(x["chunk_text"]), reverse=True)
        sampled.extend(dc[:chunks_per_doc])
    logger.info(f"Generating ~{len(sampled)*questions_per_chunk} questions...")
    all_q = []
    for i, chunk in enumerate(sampled, 1):
        logger.info(f"[{i}/{len(sampled)}] {chunk['short_name']} — {chunk['section_title'][:40]}")
        all_q.extend(gen_questions(chunk, n=questions_per_chunk))
        time.sleep(0.3)
    with open(output, "w") as f:
        json.dump(all_q, f, indent=2)
    logger.info(f"Saved {len(all_q)} questions → {output}")
    return all_q


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["evaluate", "generate"])
    parser.add_argument("--output", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--questions-only", action="store_true")
    parser.add_argument("--questions-file", default="generated_questions.json")
    parser.add_argument("--chunks-per-doc", type=int, default=3)
    parser.add_argument("--questions-per-chunk", type=int, default=5)
    args = parser.parse_args()

    if not ANTHROPIC_API_KEY:
        print("Error: ANTHROPIC_API_KEY not set"); sys.exit(1)

    if args.mode == "evaluate":
        from rag_eval_corpus import EVAL_QUESTIONS
        qs = EVAL_QUESTIONS[:args.limit] if args.limit else EVAL_QUESTIONS
        if args.limit: logger.info(f"Limited to {args.limit} questions")
        run_evaluate(qs, output_file=args.output)

    elif args.mode == "generate":
        qs = generate_all(args.chunks_per_doc, args.questions_per_chunk, args.questions_file)
        if args.questions_only:
            print(f"Generated {len(qs)} questions → {args.questions_file}")
        else:
            run_evaluate(qs[:args.limit] if args.limit else qs, output_file=args.output)