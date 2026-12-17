"""Use the LLM as a judge on a sample of (CV, job) pairs and check the judge against the labels.

The judge must answer in JSON. Answers that fail validation are retried once and then counted
as invalid, so a run reports how often the model broke the format as well as how right it was.
Needs Ollama running with gemma:2b pulled.

    python llm_judge.py --sample 40
"""

import argparse
import json
import re

import pandas as pd

from common import EVAL_DIR, load_cvs, load_golden, load_jds, match_score
from metrics import precision_recall_f1

MODEL = "gemma:2b"
RELEVANT_FROM = 4  # judge scores of 4 or 5 count as "relevant"

PROMPT = """You are screening candidates for a job.

Job summary:
{jd}

Candidate CV:
{cv}

Rate how well the candidate fits the job from 1 (no fit) to 5 (strong fit).
Base the rating on matching skills and past roles only.
Answer with JSON only, in exactly this shape:
{{"score": <integer 1-5>, "reason": "<one sentence>"}}"""


def parse_judgement(text):
    """Return {"score", "reason"} from the model's reply, or None if it broke the format."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    score = data.get("score")
    if not isinstance(score, int) or not 1 <= score <= 5:
        return None
    return {"score": score, "reason": str(data.get("reason", "")).strip()}


def judge(jd_text, cv_text, chat):
    prompt = PROMPT.format(jd=jd_text, cv=cv_text)
    for _ in range(2):
        reply = chat(model=MODEL, messages=[{"role": "user", "content": prompt}])
        judgement = parse_judgement(reply["message"]["content"])
        if judgement:
            return judgement
    return None


def sample_pairs(golden, size, seed):
    """Half relevant, half not, so a small sample still tests both sides."""
    half = size // 2
    positives = golden[golden["label"] == 1].sample(n=half, random_state=seed)
    negatives = golden[golden["label"] == 0].sample(n=size - half, random_state=seed)
    return pd.concat([positives, negatives]).sample(frac=1, random_state=seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=40)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    import ollama

    golden = load_golden()
    cvs = load_cvs()
    jds = load_jds()

    rows = []
    for row in sample_pairs(golden, args.sample, args.seed).itertuples():
        jd_text, cv_text = jds[row.jd_id]["summary"], cvs[row.cv_file]
        judgement = judge(jd_text, cv_text, ollama.chat)
        rows.append({
            "cv_file": row.cv_file,
            "jd_id": row.jd_id,
            "label": row.label,
            "tfidf_score": match_score(jd_text, cv_text),
            "judge_score": judgement["score"] if judgement else None,
            "judge_reason": judgement["reason"] if judgement else None,
        })
        print(f"{row.cv_file} x job {row.jd_id}: label {row.label}, judge {rows[-1]['judge_score']}")

    results = pd.DataFrame(rows)
    valid = results.dropna(subset=["judge_score"])
    precision, recall, f1 = precision_recall_f1(
        valid["label"].tolist(), (valid["judge_score"] >= RELEVANT_FROM).tolist()
    )

    print(f"\nInvalid answers: {len(results) - len(valid)} of {len(results)}")
    print(f"Judge vs labels: precision {precision:.2f}  recall {recall:.2f}  F1 {f1:.2f}")
    print(f"Judge score spread: {valid['judge_score'].value_counts().sort_index().to_dict()}")
    if valid["judge_score"].nunique() > 1:
        print(f"Spearman correlation, judge vs TF-IDF: "
              f"{valid['judge_score'].corr(valid['tfidf_score'], method='spearman'):.2f}")
    else:
        print("Spearman correlation, judge vs TF-IDF: n/a (the judge gave every pair the same score)")

    results.to_csv(EVAL_DIR / "judge_results.csv", index=False)
    print(f"Saved per-pair judgements to {EVAL_DIR / 'judge_results.csv'}")


if __name__ == "__main__":
    main()
