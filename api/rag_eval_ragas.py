"""
RAGAS Evaluation for Natural Hazards Insurance Advisor
=======================================================

Evaluates the full RAG pipeline end-to-end using Claude as the judge.

Metrics:
  faithfulness       — does the answer stick to retrieved context? (no hallucination)
  answer_relevancy   — does the answer actually address the question?
  context_precision  — are retrieved chunks relevant to the question?
  context_recall     — did retrieval capture everything needed to answer?

Two modes:
  1. evaluate   — run RAGAS on the existing 47-question eval corpus
  2. generate   — use Claude to generate ~400 questions from corpus chunks,
                  then run RAGAS on those

Usage:
  pip install ragas anthropic

  # Evaluate existing 47 questions
  ANTHROPIC_API_KEY="..." DB_DSN="..." python3 api/rag_eval_ragas.py evaluate

  # Generate questions from corpus + evaluate
  ANTHROPIC_API_KEY="..." DB_DSN="..." python3 api/rag_eval_ragas.py generate

  # Generate questions only (save for inspection)
  ANTHROPIC_API_KEY="..." DB_DSN="..." python3 api/rag_eval_ragas.py generate --questions-only

  # Save full report
  ANTHROPIC_API_KEY="..." DB_DSN="..." python3 api/rag_eval_ragas.py evaluate --output ragas_report.json
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone

import anthropic
import psycopg2
import psycopg2.extras

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DB_DSN = os.environ.get("DB_DSN", "postgresql://postgres:postgres@localhost/hazard_advisor")
# Load .env if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
JUDGE_MODEL = "claude-sonnet-4-6"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ============================================================
# RAG PIPELINE — retrieve + generate answer
# ============================================================

def retrieve_chunks(query: str, top_k: int = 5) -> list[dict]:
    """Retrieve top-k chunks from pgvector."""
    from rag_service import RAGRetrievalService
    svc = RAGRetrievalService(db_dsn=DB_DSN)
    results = svc.retrieve(query=query, top_k=top_k)
    chunks = []
    for r in results:
        if hasattr(r, '__dict__'):
            r = r.__dict__
        chunks.append({
            "doc_name": r.get("doc_name", ""),
            "section":  r.get("section_title", ""),
            "text":     r.get("chunk_text", ""),
            "similarity": float(r.get("similarity", 0.0)),
        })
    return chunks


def generate_answer(question: str, chunks: list[dict]) -> str:
    """Generate an answer using Claude given question + retrieved chunks."""
    if not chunks:
        return "I could not find relevant information in the knowledge base to answer this question."

    context = "\n\n---\n\n".join([
        f"[{c['doc_name']} — {c['section']}]\n{c['text']}"
        for c in chunks
    ])

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    response = client.messages.create(
        model=JUDGE_MODEL,
        max_tokens=600,
        system=(
            "You are a natural hazard insurance advisor. "
            "Answer the question using ONLY the provided context. "
            "Be concise and factual. If the context does not contain the answer, say so."
        ),
        messages=[{
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}"
        }]
    )
    return response.content[0].text


# ============================================================
# RAGAS SCORING
# ============================================================

def score_with_ragas(samples: list[dict]) -> dict:
    """
    Score a list of RAG samples using RAGAS metrics.

    Each sample must have:
      user_input     — the question
      retrieved_contexts — list of chunk text strings
      response       — the generated answer
      reference      — ground truth answer (optional, needed for context_recall)
    """
    from ragas import evaluate, EvaluationDataset
    # Try new import path first, fall back to legacy
    try:
        from ragas.metrics.collections import (
            Faithfulness, AnswerRelevancy, ContextPrecision, LLMContextRecall,
        )
    except ImportError:
        try:
            from ragas.metrics import (
                Faithfulness, AnswerRelevancy, ContextPrecision, LLMContextRecall,
            )
        except ImportError as e:
            logger.error(f"Could not import ragas metrics: {e}")
            sys.exit(1)

    # Configure RAGAS to use Claude via LangChain
    # Wrapped to strip ```json fences that Claude adds but RAGAS can't parse
    from langchain_anthropic import ChatAnthropic
    from langchain_core.messages import AIMessage
    import re as _re

    def _strip_fences(result):
        """Strip markdown fences from AIMessage content."""
        if hasattr(result, "content") and isinstance(result.content, str):
            text = result.content.strip()
            cleaned = _re.sub(r"^```(?:json)?\n?", "", text)
            cleaned = _re.sub(r"\n?```$", "", cleaned).strip()
            if cleaned != text:
                return AIMessage(content=cleaned)
        return result

    class CleanChatAnthropic(ChatAnthropic):
        def invoke(self, *args, **kwargs):
            return _strip_fences(super().invoke(*args, **kwargs))

        async def ainvoke(self, *args, **kwargs):
            return _strip_fences(await super().ainvoke(*args, **kwargs))

        def _generate(self, *args, **kwargs):
            result = super()._generate(*args, **kwargs)
            # Also patch generations inside ChatResult
            for gen in result.generations:
                if hasattr(gen, "message"):
                    gen.message = _strip_fences(gen.message)
            return result

    llm = CleanChatAnthropic(
        model=JUDGE_MODEL,
        api_key=ANTHROPIC_API_KEY,
        temperature=0,
    )

    # Use local sentence-transformers for embeddings — avoids OpenAI requirement
    from ragas.embeddings import BaseRagasEmbeddings
    from rag_service import get_embedding, get_embeddings_batch

    class LocalEmbeddings(BaseRagasEmbeddings):
        def embed_query(self, text: str) -> list[float]:
            return get_embedding(text) or [0.0] * 768
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [e or [0.0] * 768 for e in get_embeddings_batch(texts)]
        async def aembed_query(self, text: str) -> list[float]:
            return self.embed_query(text)
        async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
            return self.embed_documents(texts)

    embeddings = LocalEmbeddings()

    # Build RAGAS dataset
    dataset = EvaluationDataset.from_list(samples)

    metrics = [
        Faithfulness(llm=llm),
        AnswerRelevancy(llm=llm, embeddings=embeddings),
        ContextPrecision(llm=llm),
    ]

    # Only add context recall if we have reference answers
    if any(s.get("reference") for s in samples):
        metrics.append(LLMContextRecall(llm=llm))

    # Run sequentially to avoid concurrent rate limits
    # and configure timeout to handle slow responses
    from ragas import RunConfig
    run_config = RunConfig(
        max_workers=1,        # sequential — avoids 429 concurrent limit
        max_retries=3,
        timeout=60,
    )

    logger.info(f"Running RAGAS on {len(samples)} samples with {len(metrics)} metrics...")
    results = evaluate(
        dataset=dataset,
        metrics=metrics,
        run_config=run_config,
    )
    return results


# ============================================================
# QUESTION GENERATION FROM CORPUS
# ============================================================

def load_all_chunks() -> list[dict]:
    """Load all chunks from the database."""
    conn = psycopg2.connect(DB_DSN, cursor_factory=psycopg2.extras.RealDictCursor)
    cur = conn.cursor()
    cur.execute("""
        SELECT c.chunk_text, c.section_title, d.short_name, d.display_name, d.doc_type
        FROM rag.chunks c
        JOIN rag.documents d ON c.doc_id = d.doc_id
        ORDER BY d.short_name, c.chunk_index
    """)
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    logger.info(f"Loaded {len(rows)} chunks from database")
    return rows


def generate_questions_from_chunk(chunk: dict, n_questions: int = 5) -> list[dict]:
    """
    Use Claude to generate eval questions from a single corpus chunk.
    Returns list of {question, reference, doc_name, section} dicts.
    """
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    prompt = f"""You are building an evaluation dataset for an insurance RAG system.

Given this excerpt from an insurance knowledge base, generate {n_questions} diverse questions
that this excerpt would directly answer. Include a mix of:
- Simple factual questions (what, how much, who)
- Conceptual questions (why, how does X work)
- Practical questions (should I, what happens if)

Source: {chunk['display_name']} — {chunk['section_title']}

Excerpt:
{chunk['chunk_text'][:1500]}

Respond ONLY with a JSON array. Each item must have:
  "question": the question string
  "reference": a concise ground-truth answer based strictly on the excerpt (2-3 sentences max)

Example format:
[
  {{"question": "...", "reference": "..."}},
  {{"question": "...", "reference": "..."}}
]

JSON only, no preamble, no markdown fences."""

    try:
        response = client.messages.create(
            model=JUDGE_MODEL,
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}]
        )
        text = response.content[0].text.strip()
        # Strip any accidental markdown fences
        text = text.replace("```json", "").replace("```", "").strip()
        items = json.loads(text)
        return [
            {
                "question": item["question"],
                "reference": item["reference"],
                "source_doc": chunk["short_name"],
                "source_section": chunk["section_title"],
            }
            for item in items
            if "question" in item and "reference" in item
        ]
    except Exception as e:
        logger.warning(f"Failed to generate questions for chunk {chunk['short_name']}/{chunk['section_title']}: {e}")
        return []


def generate_all_questions(
    chunks_per_doc: int = 3,
    questions_per_chunk: int = 5,
    output_file: str = "generated_eval_questions.json",
) -> list[dict]:
    """
    Generate questions from corpus chunks using Claude.
    Samples up to chunks_per_doc chunks per document to control cost.
    """
    chunks = load_all_chunks()

    # Group by doc, sample up to chunks_per_doc per doc
    from collections import defaultdict
    import random
    by_doc = defaultdict(list)
    for c in chunks:
        by_doc[c["short_name"]].append(c)

    sampled = []
    for doc_name, doc_chunks in by_doc.items():
        # Prefer chunks with longer text (more substance)
        doc_chunks.sort(key=lambda x: len(x["chunk_text"]), reverse=True)
        sampled.extend(doc_chunks[:chunks_per_doc])

    logger.info(f"Generating questions for {len(sampled)} chunks across {len(by_doc)} documents...")
    logger.info(f"Expected ~{len(sampled) * questions_per_chunk} questions total")
    logger.info(f"Estimated cost: ~${len(sampled) * 0.003:.2f} (rough)")

    all_questions = []
    for i, chunk in enumerate(sampled, 1):
        logger.info(f"[{i}/{len(sampled)}] {chunk['short_name']} — {chunk['section_title'][:50]}")
        questions = generate_questions_from_chunk(chunk, n_questions=questions_per_chunk)
        all_questions.extend(questions)
        time.sleep(0.3)  # rate limit courtesy

    logger.info(f"Generated {len(all_questions)} questions total")

    with open(output_file, "w") as f:
        json.dump(all_questions, f, indent=2)
    logger.info(f"Saved to {output_file}")

    return all_questions


# ============================================================
# EVALUATION PIPELINES
# ============================================================

def build_ragas_samples(questions: list[dict]) -> list[dict]:
    """
    For each question, retrieve chunks and generate an answer.
    Returns RAGAS-formatted sample list.
    """
    samples = []
    total = len(questions)

    for i, q in enumerate(questions, 1):
        question = q.get("question") or q.get("question", "")
        reference = q.get("reference") or q.get("expected_answer", "")

        logger.info(f"[{i}/{total}] {question[:70]}")

        try:
            chunks = retrieve_chunks(question, top_k=5)
            answer = generate_answer(question, chunks)

            samples.append({
                "user_input": question,
                "retrieved_contexts": [c["text"] for c in chunks],
                "response": answer,
                "reference": reference,
            })
            time.sleep(0.2)  # rate limit courtesy

        except Exception as e:
            logger.error(f"Error processing question '{question[:50]}': {e}")

    return samples


def run_evaluate(questions: list[dict], output_file: str = None):
    """Run full RAGAS evaluation on provided questions."""
    logger.info(f"Building RAG samples for {len(questions)} questions...")
    samples = build_ragas_samples(questions)

    if not samples:
        print("No samples to evaluate — check API key and retrieval.")
        return {}

    logger.info(f"Scoring {len(samples)} samples with RAGAS...")
    results = score_with_ragas(samples)

    # Print summary
    print("\n" + "=" * 60)
    print("RAGAS EVALUATION RESULTS")
    print("=" * 60)

    scores = {}
    try:
        # RAGAS results can be accessed as a dict or dataframe
        if hasattr(results, 'to_pandas'):
            df = results.to_pandas()
            metric_cols = [c for c in df.columns if c not in
                          ['user_input', 'retrieved_contexts', 'response', 'reference']]
            for col in metric_cols:
                mean_score = df[col].mean()
                scores[col] = round(float(mean_score), 3)
                print(f"  {col:<30} {mean_score:.3f}")
        else:
            for k, v in results.items():
                if isinstance(v, (int, float)):
                    scores[k] = round(float(v), 3)
                    print(f"  {k:<30} {v:.3f}")
    except Exception as e:
        logger.error(f"Error parsing RAGAS results: {e}")
        print(f"  Raw results: {results}")

    print(f"\n  Questions evaluated: {len(samples)}")
    print(f"  Timestamp: {datetime.now(timezone.utc).isoformat()}")

    if output_file:
        report = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "n_questions": len(samples),
            "scores": scores,
            "samples": samples[:10],  # save first 10 as examples
        }
        with open(output_file, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nReport saved to {output_file}")

    return scores


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAGAS Evaluation for Hazard Advisor RAG")
    parser.add_argument("mode", choices=["evaluate", "generate"],
                        help="evaluate: score existing questions | generate: create + score new questions")
    parser.add_argument("--output", help="Save JSON report to file")
    parser.add_argument("--questions-only", action="store_true",
                        help="generate mode: save questions without running RAGAS")
    parser.add_argument("--questions-file", default="generated_eval_questions.json",
                        help="File to load/save generated questions")
    parser.add_argument("--chunks-per-doc", type=int, default=3,
                        help="Chunks to sample per document when generating (default: 3)")
    parser.add_argument("--questions-per-chunk", type=int, default=5,
                        help="Questions to generate per chunk (default: 5)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of questions to evaluate (for quick tests)")
    args = parser.parse_args()

    if not ANTHROPIC_API_KEY:
        print("Error: ANTHROPIC_API_KEY not set")
        sys.exit(1)

    if args.mode == "evaluate":
        from rag_eval_corpus import EVAL_QUESTIONS
        questions = EVAL_QUESTIONS
        if args.limit:
            questions = questions[:args.limit]
            logger.info(f"Limited to {args.limit} questions")
        run_evaluate(questions, output_file=args.output)

    elif args.mode == "generate":
        # Generate questions from corpus
        questions = generate_all_questions(
            chunks_per_doc=args.chunks_per_doc,
            questions_per_chunk=args.questions_per_chunk,
            output_file=args.questions_file,
        )

        if args.questions_only:
            print(f"\nGenerated {len(questions)} questions saved to {args.questions_file}")
            print("Run again without --questions-only to evaluate them with RAGAS")
        else:
            if args.limit:
                questions = questions[:args.limit]
            run_evaluate(questions, output_file=args.output)