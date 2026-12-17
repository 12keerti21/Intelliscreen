# IntelliScreen

AI-assisted job screening that matches CVs to job descriptions, and an evaluation harness that measures whether the matching is any good.

**Headline result:** summarising each job description with an LLM before matching lifts the share of candidates with a relevant job in their top 3 from **57% to 84%**.

## What it does

1. **Parses CVs** from PDF with pdfplumber.
2. **Summarises job descriptions** into key skills, experience and qualifications with a local LLM (gemma:2b via Ollama).
3. **Matches** each CV against each job with TF-IDF and cosine similarity, giving a 0–100 score.
4. **Shortlists** the top 3 jobs per candidate and drafts an interview invite when a score passes the cut-off.

It runs as a batch script over the whole dataset, or as a Streamlit dashboard where a signed-in recruiter uploads a CV, sees matching jobs and schedules an interview by email.

## Evaluation

Model scores mean little until they're checked against something independent. The `eval/` folder does that.

| Part | File | What it does |
|---|---|---|
| Golden dataset | `build_golden.py` | All 4,000 CV-job pairs, labelled relevant when the candidate has already held that job title. Labels come from the CVs, not the matcher. |
| Metrics | `run_eval.py` | Precision, recall and F1 at the app's cut-off; a threshold sweep for calibration; hit@3 and mean reciprocal rank per candidate; precision@5 per job. |
| Ablation | `run_eval.py` | Scores every pair against the LLM summary and the raw description, to test whether summarising helps. |
| Embeddings | `embeddings.py` | Scores pairs by cosine similarity of nomic-embed-text embeddings (cached), to compare semantic matching with TF-IDF. |
| LLM-as-judge | `llm_judge.py` | gemma:2b rates a balanced sample of pairs from 1 to 5 in validated JSON, retrying once on a malformed answer. The judge is scored against the labels. |
| Tests | `test_eval.py` | Metrics, label parsing, judge-output validation, embedding cache. |

### Matcher results

| Matcher / job text | Best F1 (cut-off) | Hit@3 per CV | MRR | Precision@5 per job |
|---|---|---|---|---|
| **TF-IDF / LLM summary** | **0.49 (28)** | **84%** | **0.79** | **0.14** |
| TF-IDF / raw description | 0.30 (31) | 57% | 0.44 | 0.11 |
| Embedding / LLM summary | 0.18 (68) | 36% | 0.33 | 0.14 |
| Embedding / raw description | 0.23 (68) | 48% | 0.37 | 0.13 |

### LLM-as-judge results (gemma:2b, 40 balanced pairs)

| Measure | Result |
|---|---|
| Invalid JSON answers | 0 of 40 |
| Score spread | 39 pairs scored 4, 1 scored 5 |
| Precision / recall / F1 against labels | 0.50 / 1.00 / 0.67 |
| Spearman correlation with TF-IDF | 0.06 |

### What the numbers say

- **Summarising helps.** The LLM summary strips boilerplate and keeps the skills, so TF-IDF matches on what matters.
- **The 30% cut-off is too strict.** It gives precision 0.75 but recall 0.33, missing two thirds of relevant candidates. A cut-off of 28 balances the two better.
- **Embeddings lost, but read that carefully.** The labels reward naming the right job title, which favours exact word overlap. Embeddings capture each CV's broader skills, which in this dataset often belong to other roles. A fair comparison needs human labels for skill fit.
- **gemma:2b is not a usable judge.** It always returns valid JSON but approves nearly everything, which is no better than saying yes to every pair. A larger model or an example-based rubric is the next test; the harness makes it a one-line change.

## Getting started

### Requirements
- Python 3.9+
- [Ollama](https://ollama.com) with the models pulled, either installed locally or in Docker:

```bash
docker run -d --name ollama -p 11434:11434 -v ollama:/root/.ollama ollama/ollama
docker exec ollama ollama pull gemma:2b
docker exec ollama ollama pull nomic-embed-text   # only for the embeddings comparison
```

### Install
```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### Run the evaluation
The evaluation uses the precomputed summaries in `data/jd_summaries.json`, so only the embeddings and judge steps need Ollama.

```bash
cd eval
python build_golden.py               # build the labelled pairs
python run_eval.py                   # TF-IDF metrics, summary vs raw description
python run_eval.py --embeddings      # add the embeddings comparison
python llm_judge.py --sample 40      # LLM-as-judge on a balanced sample
python -m pytest test_eval.py
```

### Run the app
The batch script and dashboard store results in Firebase Firestore and send invites through SendGrid. They need:

- `scripts/firebase_credentials.json`: a Firebase service account key (never commit it)
- a `.env` file with `SENDGRID_API_KEY` and the Firebase web config: `FIREBASE_API_KEY`, `FIREBASE_AUTH_DOMAIN`, `FIREBASE_DATABASE_URL`, `FIREBASE_PROJECT_ID`, `FIREBASE_STORAGE_BUCKET`, `FIREBASE_MESSAGING_SENDER_ID`, `FIREBASE_APP_ID`

```bash
cd scripts
python precompute_summaries.py   # refresh job summaries with gemma:2b
python job_screening.py          # batch matching over the dataset
streamlit run app.py             # dashboard
```

## Project structure

```
data/
  job_description.csv      20 job descriptions
  CVs1/                    200 CV PDFs
  jd_summaries.json        LLM summaries of the job descriptions
scripts/
  job_screening.py         batch matching and interview scheduling
  precompute_summaries.py  job summarisation with gemma:2b
  app.py                   Streamlit dashboard
  firebase_config.py       Firebase auth and Firestore setup
eval/
  build_golden.py          labelled CV-job pairs
  run_eval.py              matcher metrics and comparisons
  embeddings.py            embedding scorer with cache
  llm_judge.py             LLM-as-judge
  metrics.py               precision, recall, F1, ranking metrics
  test_eval.py             tests
  golden.csv, results.json, judge_results.csv   latest outputs
```

## Limitations

- The CVs are synthetic, so results show how the method behaves rather than how it would perform on real applicants.
- Labels come from past job titles, which measure role history, not skill fit.
- The app scripts connect to Firebase when they load, so they need credentials even for a dry run.

## Tech stack

Python, scikit-learn, pandas, NumPy, pdfplumber, Ollama (gemma:2b, nomic-embed-text), Streamlit, Firebase Firestore, SendGrid, pytest, Docker.
