"""
Step 4: Recall@10 Statistics

Aggregates the per-sample retrieval scores from step 3 and reports:
  - Recall@10 (Fact):    fraction of ground-truth factual fragments
                         matched above threshold in the top-10 retrieved entries
  - Recall@10 (Insight): fraction of ground-truth insights matched above threshold

These are the two primary retrieval metrics reported in Table 2 of the paper,
macro-averaged across queries with cosine similarity threshold 0.70.

Usage:
    python 4_calculate_recall.py --scores data/retrieval_scores.json
"""

import argparse
import json
from pathlib import Path

FACT_THRESHOLD    = 0.70
INSIGHT_THRESHOLD = 0.70


def compute_recall(scores: list[dict]) -> dict:
    fact_query_recalls = []
    insight_query_recalls = []

    for sample in scores:
        frag_results = sample.get("fragment_results", [])
        if frag_results:
            hits = sum(1 for r in frag_results if r["similarity"] >= FACT_THRESHOLD)
            fact_query_recalls.append(hits / len(frag_results))

        insight_result = sample.get("insight_result", {})
        if insight_result:
            hit = 1.0 if insight_result["similarity"] >= INSIGHT_THRESHOLD else 0.0
            insight_query_recalls.append(hit)

    fact_recall = (
        sum(fact_query_recalls) / len(fact_query_recalls)
        if fact_query_recalls
        else 0.0
    )
    insight_recall = (
        sum(insight_query_recalls) / len(insight_query_recalls)
        if insight_query_recalls
        else 0.0
    )

    return {
        "recall@10_fact": {
            "score": round(fact_recall, 4),
            "queries": len(fact_query_recalls),
        },
        "recall@10_insight": {
            "score": round(insight_recall, 4),
            "queries": len(insight_query_recalls),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True, help="Path to retrieval scores JSON (output of step 3)")
    args = parser.parse_args()

    scores = json.loads(Path(args.scores).read_text(encoding="utf-8"))
    results = compute_recall(scores)

    print(f"\n{'='*40}")
    print(f"  Recall@10 (Fact):    {results['recall@10_fact']['score']:.4f}"
          f"  (macro-avg over {results['recall@10_fact']['queries']} queries)")
    print(f"  Recall@10 (Insight): {results['recall@10_insight']['score']:.4f}"
          f"  (macro-avg over {results['recall@10_insight']['queries']} queries)")
    print(f"{'='*40}\n")


if __name__ == "__main__":
    main()
