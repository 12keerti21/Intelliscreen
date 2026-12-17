"""Build the golden dataset: one row per (CV, job) pair, labelled from the CV's own history.

A pair is relevant (label 1) when the candidate has already held that job title. The labels
come from the data, not from the matcher, so they can judge the matcher fairly.
"""

import pandas as pd

from common import GOLDEN_FILE, load_cvs, load_jds, past_titles


def build():
    cvs = load_cvs()
    jds = load_jds()

    rows = []
    for cv_file, cv_text in cvs.items():
        titles = past_titles(cv_text)
        for jd_id, jd in jds.items():
            rows.append({
                "cv_file": cv_file,
                "jd_id": jd_id,
                "job_title": jd["title"],
                "past_titles": "; ".join(sorted(titles)),
                "label": int(jd["title"].lower() in titles),
            })

    golden = pd.DataFrame(rows)
    golden.to_csv(GOLDEN_FILE, index=False)

    no_history = sum(1 for text in cvs.values() if not past_titles(text))
    print(f"Wrote {len(golden)} pairs to {GOLDEN_FILE.name}")
    print(f"Relevant pairs: {golden['label'].sum()} ({golden['label'].mean():.1%})")
    print(f"CVs with no parsable work history: {no_history} of {len(cvs)}")


if __name__ == "__main__":
    build()
