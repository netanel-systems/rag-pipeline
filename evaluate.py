"""
evaluate.py — RAGAS evaluation runner.

Measures four dimensions of RAG quality:
  Faithfulness      — does the answer stick to the retrieved context?
  Answer Relevancy  — does the answer address the question?
  Context Precision — are the retrieved chunks relevant to the question?
  Context Recall    — did we retrieve everything needed to answer?

Why RAGAS?
  Standard LLM evaluation asks "is the answer good?" — too subjective.
  RAGAS measures specific failure modes:
    Low faithfulness  → agent is hallucinating (making up facts)
    Low context prec  → retrieval is noisy (sending irrelevant chunks to LLM)
    Low context recall → retrieval is missing chunks (important info not found)
  Each metric points to a specific component to fix.

How to use:
  1. Add your test questions to EVAL_QUESTIONS below
  2. Run: python evaluate.py
  3. Results print to terminal + saved to eval_results.json

Note: RAGAS uses an LLM to judge faithfulness and relevancy.
Each eval question costs ~3-5 LLM calls. 20 questions ≈ 80-100 API calls.
Run evaluation weekly or after major retrieval changes.
"""

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Test question set
# ---------------------------------------------------------------------------

# Golden dataset: question + ground truth answer.
# Ground truth = the correct answer, written by a domain expert.
# RAGAS uses ground truth to measure context recall
# (did we retrieve what was needed to answer correctly?).
#
# Add your own questions here — cover the full range of query types:
# - Precise (exact property values)
# - Vague (general material properties)
# - Multi-hop (requires connecting info from multiple chunks)
# - Out-of-scope (tests graceful "I don't know" handling)

EVAL_QUESTIONS = [
    {
        "question": "What are the key mechanical properties of Kevlar fiber?",
        "ground_truth": "Kevlar fiber has high tensile strength, low weight, and maintains performance at elevated temperatures. It is used in ballistic protection and structural reinforcement applications.",
    },
    {
        "question": "How does temperature affect the tensile strength of aramid fibers?",
        "ground_truth": "Aramid fibers generally maintain tensile strength up to 250°C, with gradual degradation at higher temperatures. The exact temperature profile depends on the specific fiber grade.",
    },
    {
        "question": "What chemical resistance properties does Tyvek demonstrate?",
        "ground_truth": "Tyvek provides effective barrier protection against a wide range of chemicals including acids, bases, and particulates. It is used in protective garments and building wrap applications.",
    },
]

# ---------------------------------------------------------------------------
# Evaluation runner
# ---------------------------------------------------------------------------


def run_evaluation(output_file: str = "eval_results.json") -> dict:
    """
    Run RAGAS evaluation against the golden question set.

    Steps:
      1. Build retrieval + agent components
      2. For each question: run the full pipeline, collect (question, answer, contexts, ground_truth)
      3. Pass the dataset to RAGAS for scoring
      4. Print and save results

    Returns: dict with metric scores.
    """
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    import agent as agent_module
    import retrieval

    logger.info("Building retrieval components for evaluation...")
    embeddings = retrieval.build_embeddings()
    vectorstore = retrieval.build_vectorstore(embeddings)
    bm25_retriever = retrieval.build_bm25_retriever(vectorstore)
    reranker = retrieval.build_reranker()
    llm = retrieval.build_llm()
    compiled_agent = agent_module.build_agent(
        bm25_retriever, vectorstore, reranker, llm, embeddings
    )

    logger.info(f"Running {len(EVAL_QUESTIONS)} evaluation questions...")

    questions = []
    answers = []
    contexts = []
    ground_truths = []

    for i, item in enumerate(EVAL_QUESTIONS, 1):
        q = item["question"]
        gt = item["ground_truth"]
        logger.info(f"[{i}/{len(EVAL_QUESTIONS)}] {q[:60]}...")

        try:
            # Run full pipeline
            result = agent_module.ask(q, compiled_agent)
            answer = result["answer"]

            # Retrieve contexts separately for RAGAS
            # (the agent may not expose the raw chunks directly)
            chunks = retrieval.retrieve(
                question=q,
                bm25_retriever=bm25_retriever,
                vectorstore=vectorstore,
                reranker=reranker,
                llm=llm,
            )
            chunk_texts = [c.page_content for c in chunks]

            questions.append(q)
            answers.append(answer)
            contexts.append(chunk_texts)
            ground_truths.append(gt)

        except Exception as e:
            logger.error(f"Failed on question {i}: {e}")
            # Include failed questions with empty answer so RAGAS scores them low
            questions.append(q)
            answers.append("Error: evaluation failed for this question.")
            contexts.append([])
            ground_truths.append(gt)

    # Build RAGAS dataset
    dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    })

    logger.info("Running RAGAS scoring...")
    start = time.time()

    result = evaluate(
        dataset=dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
    )

    elapsed = time.time() - start

    scores = {
        "faithfulness": round(float(result["faithfulness"]), 4),
        "answer_relevancy": round(float(result["answer_relevancy"]), 4),
        "context_precision": round(float(result["context_precision"]), 4),
        "context_recall": round(float(result["context_recall"]), 4),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "num_questions": len(EVAL_QUESTIONS),
        "elapsed_s": round(elapsed, 1),
    }

    # Print results
    print("\n" + "=" * 40)
    print("RAGAS Evaluation Results")
    print("=" * 40)
    print(f"Faithfulness:        {scores['faithfulness']:.2f}")
    print(f"Answer Relevancy:    {scores['answer_relevancy']:.2f}")
    print(f"Context Precision:   {scores['context_precision']:.2f}")
    print(f"Context Recall:      {scores['context_recall']:.2f}")
    print("=" * 40)
    print(f"Questions:  {scores['num_questions']}")
    print(f"Time:       {scores['elapsed_s']}s")
    print()

    # Save results
    output_path = Path(output_file)
    with open(output_path, "w") as f:
        json.dump(scores, f, indent=2)
    logger.info(f"Results saved to {output_path}")

    return scores


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    run_evaluation()
