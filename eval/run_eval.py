"""Measure how well the matcher finds relevant candidates.

Scores every (CV, job) pair against the LLM summary of the job and against the raw
description, so the run also shows whether summarising helps. With --embeddings it also
scores each pair by embedding similarity, to compare against TF-IDF.

    python run_eval.py
    python run_eval.py --embeddings
"""

import argparse
import json

from common import EVAL_DIR, SCORE_THRESHOLD, load_cvs, load_golden, load_jds, match_score
from metrics import hit_at_k, precision_at_k, precision_recall_f1, reciprocal_rank

THRESHOLDS = range(5, 96)  # every whole score; the report prints every fifth
JOB_TEXTS = ("summary", "description")


def evaluate(golden, scores):
    labels = golden["label"].tolist()

    at_app_threshold = precision_recall_f1(labels, [s >= SCORE_THRESHOLD for s in scores])
    sweep = [
        (t, *precision_recall_f1(labels, [s >= t for s in scores])) for t in THRESHOLDS
    ]
    best = max(sweep, key=lambda row: row[3])
    sweep = [row for row in sweep if row[0] % 5 == 0]

    scored = golden.assign(score=scores)

    # How the app uses scores: top 3 jobs per candidate.
    per_cv = [
        group.sort_values("score", ascending=False)["label"].tolist()
        for _, group in scored.groupby("cv_file")
        if group["label"].any()
    ]
    # How a recruiter would use them: top candidates per job.
    per_jd = [
        group.sort_values("score", ascending=False)["label"].tolist()
        for _, group in scored.groupby("jd_id")
    ]

    return {
        "at_app_threshold": dict(zip(("precision", "recall", "f1"), at_app_threshold)),
        "best_threshold": {"threshold": best[0], "precision": best[1], "recall": best[2], "f1": best[3]},
        "sweep": [dict(zip(("threshold", "precision", "recall", "f1"), row)) for row in sweep],
        "cv_hit_at_3": sum(hit_at_k(r, 3) for r in per_cv) / len(per_cv),
        "cv_mrr": sum(reciprocal_rank(r) for r in per_cv) / len(per_cv),
        "jd_precision_at_5": sum(precision_at_k(r, 5) for r in per_jd) / len(per_jd),
    }


def print_report(name, result):
    app, best = result["at_app_threshold"], result["best_threshold"]
    print(f"\n=== {name} ===")
    print(f"At the app's threshold ({SCORE_THRESHOLD}): "
          f"precision {app['precision']:.2f}  recall {app['recall']:.2f}  F1 {app['f1']:.2f}")
    print(f"Best threshold ({best['threshold']}):  "
          f"precision {best['precision']:.2f}  recall {best['recall']:.2f}  F1 {best['f1']:.2f}")
    print(f"Candidates with a relevant job in their top 3: {result['cv_hit_at_3']:.1%}")
    print(f"Mean reciprocal rank per candidate: {result['cv_mrr']:.2f}")
    print(f"Precision@5 per job: {result['jd_precision_at_5']:.2f}")
    print("Threshold sweep:")
    for row in result["sweep"]:
        print(f"  {row['threshold']:>3}  P {row['precision']:.2f}  R {row['recall']:.2f}  F1 {row['f1']:.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", action="store_true", help="also score with embeddings")
    args = parser.parse_args()

    golden = load_golden()
    cvs = load_cvs()
    jds = load_jds()

    scorers = {"tfidf": match_score}
    if args.embeddings:
        from embeddings import Embedder, embedding_score

        embedder = Embedder()
        scorers["embedding"] = lambda jd, cv: embedding_score(embedder, jd, cv)

    results = {}
    for scorer_name, score in scorers.items():
        for job_text in JOB_TEXTS:
            name = f"{scorer_name} / {job_text}"
            scores = [
                score(jds[row.jd_id][job_text], cvs[row.cv_file]) for row in golden.itertuples()
            ]
            results[name] = evaluate(golden, scores)
            print_report(name, results[name])

    if args.embeddings:
        embedder.save()

    with open(EVAL_DIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {EVAL_DIR / 'results.json'}")


if __name__ == "__main__":
    main()
