import json
import re
from pathlib import Path

import pdfplumber
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CV_DIR = DATA_DIR / "CVs1"
EVAL_DIR = ROOT / "eval"
GOLDEN_FILE = EVAL_DIR / "golden.csv"

SCORE_THRESHOLD = 30  # same cut-off the app uses to schedule an interview

# "Data Scientist at ABC Inc. (2019-2023)"
ROLE_LINE = re.compile(r"^(?P<title>.+?) at .+?\(\d{4}\s*-\s*(?:\d{4}|Present)\)", re.MULTILINE)


def parse_cv(pdf_path):
    with pdfplumber.open(pdf_path) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)


def load_cvs():
    """Return {cv_file: cv_text} for every CV in the dataset."""
    return {f.name: parse_cv(f) for f in sorted(CV_DIR.glob("*.pdf"))}


def past_titles(cv_text):
    """Job titles listed under the CV's Work Experience section."""
    section = cv_text.split("Work Experience", 1)[-1].split("Skills", 1)[0]
    return {m.group("title").strip().lower() for m in ROLE_LINE.finditer(section)}


def load_jds():
    """Return {jd_id: {"title", "description", "summary"}} from the precomputed summaries."""
    with open(DATA_DIR / "jd_summaries.json", encoding="utf-8") as f:
        raw = json.load(f)
    return {
        int(jd_id): {
            "title": jd["title"],
            "description": jd["description"],
            "summary": jd.get("summary") or jd["description"],
        }
        for jd_id, jd in raw.items()
    }


def match_score(jd_text, cv_text):
    """The app's matching logic: TF-IDF over the pair, cosine similarity as a percentage."""
    tfidf = TfidfVectorizer().fit_transform([jd_text, cv_text])
    return cosine_similarity(tfidf[0], tfidf[1])[0][0] * 100


def load_golden():
    return pd.read_csv(GOLDEN_FILE)
