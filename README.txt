# Enhancing Job Screening with AI and Data Intelligence

Welcome to the project repository for "Enhancing Job Screening with AI and Data Intelligence." This solution automates job screening by parsing CVs, summarizing job descriptions with AI, and matching candidates using TF-IDF similarity. It includes a batch processing script, a pre-computation tool, and an interactive Streamlit UI.

## Project Overview
- **Idea Title**: AI-Powered Job Screening Revolution

- **Problem Statement**: Manual screening of job applications is time-consuming and inefficient, especially for large datasets (e.g., 20 job descriptions and 200 CVs). This leads to delays in hiring and potential mismatches between candidates and roles.
- **Proposed Solution**: An AI-powered system that parses CVs, summarizes job descriptions using the Gemma:2b model, and matches candidates to roles with TF-IDF. Features include a Streamlit interface for real-time uploads, batch processing for bulk analysis, and email scheduling for top matches (≥30% score).

## Project Structure
JobScreening/
├── data/
│   ├── job_description.csv    # 20 job descriptions
│   ├── CVs1/                 # 200 CV PDFs
│   └── jd_summaries.json     # Pre-computed JD summaries
├── scripts/
│   ├── job_screening.py      # Batch processing script
│   ├── precompute_summaries.py # JD summarization script
│   └── app.py               # Streamlit UI script
├── output/
│   ├── recruitment.db       # SQLite database
│   ├── demo_log.txt         # Batch processing log
│   └── email_cvX_jdY.txt    # Scheduled interview emails
├── requirements.txt         # Python dependencies
├── README.txt               # This file

## Evaluation
The `eval/` folder measures how good the matcher actually is, instead of trusting its scores.

- **Golden dataset** (`build_golden.py`): all 4,000 CV-job pairs, labelled relevant when the candidate has already held that job title. The labels come from the CVs, not the matcher, so they can judge it fairly.
- **Metrics** (`run_eval.py`): precision, recall and F1 at the app's 30% cut-off; a threshold sweep to find the best-calibrated cut-off; hit@3 and mean reciprocal rank per candidate; precision@5 per job. Every pair is scored against the LLM summary and against the raw description, to test whether summarising helps.
- **Embeddings** (`embeddings.py`, `run_eval.py --embeddings`): scores every pair by cosine similarity of nomic-embed-text embeddings, cached on disk, to compare semantic matching against TF-IDF. Needs Ollama running.
- **LLM-as-judge** (`llm_judge.py`): gemma:2b rates a balanced sample of pairs from 1 to 5 in validated JSON, with one retry on a malformed answer. The judge is scored against the labels and correlated with TF-IDF. Needs Ollama running.
- **Tests** (`test_eval.py`): metrics, label parsing and judge-output validation.

Run from `eval/`:
    python build_golden.py
    python run_eval.py
    python run_eval.py --embeddings
    python llm_judge.py --sample 40
    python -m pytest test_eval.py

### Results (matchers)
| Matcher / job text          | Best F1 (cut-off) | Hit@3 per CV | MRR  | Precision@5 per job |
|-----------------------------|-------------------|--------------|------|---------------------|
| TF-IDF / LLM summary        | 0.49 (28)         | 84%          | 0.79 | 0.14                |
| TF-IDF / raw description    | 0.30 (31)         | 57%          | 0.44 | 0.11                |
| Embedding / LLM summary     | 0.18 (68)         | 36%          | 0.33 | 0.14                |
| Embedding / raw description | 0.23 (68)         | 48%          | 0.37 | 0.13                |

Summarising job descriptions with the LLM first lifts hit@3 from 57% to 84%. At the 30% cut-off the matcher is precise but misses two thirds of relevant candidates, so lowering the cut-off to 28 gives a better balance.

Embeddings did worse than TF-IDF here, and the reason matters more than the number. The labels come from past job titles, and the summaries name the title, so exact word overlap is what TF-IDF rewards. Each CV's embedding is pulled towards its skills and education, which in this dataset often belong to other roles. The JSON-formatted summaries also hurt embeddings more than raw text. So this result says embeddings don't fit these labels; it doesn't prove that embeddings are worse matchers. A fairer test needs human labels for skill fit, not just title history.

### Results (LLM-as-judge, gemma:2b, 40 balanced pairs)
- Invalid JSON answers: 0 of 40
- Score spread: 39 pairs scored 4, 1 scored 5
- Against the labels: precision 0.50, recall 1.00, F1 0.67, which is no better than calling every pair relevant
- Spearman correlation with TF-IDF: 0.06

gemma:2b follows the output format reliably but approves almost everything, so it can't be trusted as a judge here. A larger model or a stricter, example-based rubric is the next thing to try. The harness makes that comparison a one-line change (`MODEL`).
