import csv
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List

from datasets import Dataset
from langchain_community.embeddings import HuggingFaceEmbeddings
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from rag_core import (
    EmbeddingManager,
    VectorStore,
    add_documents_to_store,
    generate_answer,
    init_optional_llm,
    load_new_documents,
    retrieve,
)

DATASET_PATH = ROOT / "dataset.json"
DOCUMENTS_DIR = ROOT / "documents"
RESULTS_PATH = ROOT / "results.csv"
METRIC_NAMES = ("context_precision", "context_recall", "faithfulness", "answer_relevancy")


def load_dataset() -> List[Dict[str, str]]:
    examples = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    expected_documents = {example["expected_document"] for example in examples}
    available_documents = {path.name for path in DOCUMENTS_DIR.glob("*.txt")}
    missing = expected_documents - available_documents
    if len(examples) != 10 or missing:
        raise ValueError(f"Expected 10 examples and all source documents; missing: {sorted(missing)}")
    return examples


def evaluate_examples() -> List[Dict[str, Any]]:
    if not os.environ.get("GROQ_API_KEY"):
        raise RuntimeError("Set GROQ_API_KEY to generate answers and run RAGAS judge metrics.")

    examples = load_dataset()
    llm = init_optional_llm()
    if llm is None:
        raise RuntimeError("Could not initialize the Groq model. Check GROQ_API_KEY and langchain-groq.")

    embedding_manager = EmbeddingManager()
    docs = load_new_documents([str(path) for path in sorted(DOCUMENTS_DIR.glob("*.txt"))])
    if not docs:
        raise RuntimeError(f"No evaluation documents could be loaded from {DOCUMENTS_DIR}.")

    with tempfile.TemporaryDirectory(prefix="smartrag-eval-") as temp_dir:
        vector_store = VectorStore(
            collection_name="smartrag_evaluation",
            persist_directory=Path(temp_dir),
        )
        added = add_documents_to_store(vector_store.collection, docs, embedding_manager)
        if added == 0:
            raise RuntimeError("The evaluation documents did not produce any indexed chunks.")

        rows: List[Dict[str, Any]] = []
        ragas_rows = []
        for example in examples:
            retrieved = retrieve(vector_store, embedding_manager, example["question"], top_k=3)
            contexts = [item["content"] for item in retrieved]
            answer = generate_answer(llm, example["question"], "\n\n".join(contexts))
            if not contexts:
                raise RuntimeError(f"No chunks were retrieved for {example['id']}.")
            ragas_rows.append(
                {
                    "question": example["question"],
                    "answer": answer,
                    "contexts": contexts,
                    "ground_truth": example["reference_answer"],
                }
            )
            rows.append(
                {
                    "id": example["id"],
                    "question": example["question"],
                    "reference_answer": example["reference_answer"],
                    "expected_document": example["expected_document"],
                    "retrieved_chunks": [
                        {
                            "id": item["id"],
                            "content": item["content"],
                            "source": (item.get("metadata") or {}).get("source", ""),
                            "similarity": item.get("similarity"),
                            "rank": item["rank"],
                        }
                        for item in retrieved
                    ],
                    "answer": answer,
                }
            )

        evaluator_embeddings = LangchainEmbeddingsWrapper(
            HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        )
        scores = evaluate(
            Dataset.from_list(ragas_rows),
            metrics=[context_precision, context_recall, faithfulness, answer_relevancy],
            llm=LangchainLLMWrapper(llm),
            embeddings=evaluator_embeddings,
        ).to_pandas()

    score_rows = scores.to_dict(orient="records")
    if len(score_rows) != len(rows):
        raise RuntimeError(f"RAGAS returned {len(score_rows)} scores for {len(rows)} questions.")
    for row, score_row in zip(rows, score_rows):
        for metric in METRIC_NAMES:
            score = score_row.get(metric)
            numeric_score = None if score is None else float(score)
            row[metric] = numeric_score if numeric_score is not None and math.isfinite(numeric_score) else None
        available_scores = [row[name] for name in METRIC_NAMES if row[name] is not None]
        row["average_score"] = mean(available_scores) if available_scores else None
        row["retrieved_chunks"] = json.dumps(row["retrieved_chunks"], ensure_ascii=False)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "question",
        "reference_answer",
        "expected_document",
        "retrieved_chunks",
        "answer",
        *METRIC_NAMES,
        "average_score",
    ]
    with RESULTS_PATH.open("w", newline="", encoding="utf-8") as result_file:
        writer = csv.DictWriter(result_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    weakest = sorted(
        (row for row in rows if row["average_score"] is not None),
        key=lambda row: row["average_score"],
    )[:2]
    print(f"Saved evaluation results to {RESULTS_PATH}")
    print("Two weakest questions (lowest mean across available RAGAS metrics):")
    for row in weakest:
        print(f"- {row['id']} ({row['average_score']:.3f}): {row['question']}")
    return rows


if __name__ == "__main__":
    evaluate_examples()
