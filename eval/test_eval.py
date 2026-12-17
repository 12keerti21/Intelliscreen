from common import past_titles
from llm_judge import judge, parse_judgement
from metrics import hit_at_k, precision_at_k, precision_recall_f1, reciprocal_rank


def test_precision_recall_f1():
    labels = [1, 1, 0, 0, 1]
    predictions = [1, 0, 1, 0, 1]
    precision, recall, f1 = precision_recall_f1(labels, predictions)
    assert precision == 2 / 3
    assert recall == 2 / 3
    assert round(f1, 4) == round(2 / 3, 4)


def test_precision_recall_f1_with_no_predictions():
    assert precision_recall_f1([1, 0], [0, 0]) == (0.0, 0.0, 0.0)


def test_ranking_metrics():
    ranked = [0, 1, 0, 1, 0]
    assert precision_at_k(ranked, 4) == 0.5
    assert hit_at_k(ranked, 1) == 0
    assert hit_at_k(ranked, 2) == 1
    assert reciprocal_rank(ranked) == 0.5
    assert reciprocal_rank([0, 0]) == 0.0


def test_past_titles_reads_only_work_experience():
    cv = (
        "Education\nDiploma in Software Engineering (2013-2015)\n"
        "Work Experience\nData Scientist at ABC Inc. (2019-2023)\n"
        "Cloud Engineer at XYZ Corp (2015-Present)\n"
        "Skills\nPython"
    )
    assert past_titles(cv) == {"data scientist", "cloud engineer"}


def test_parse_judgement_accepts_json_inside_text():
    reply = 'Sure!\n```json\n{"score": 4, "reason": "Has the right skills."}\n```'
    assert parse_judgement(reply) == {"score": 4, "reason": "Has the right skills."}


def test_parse_judgement_rejects_bad_answers():
    assert parse_judgement("I think a 4") is None
    assert parse_judgement('{"score": 9, "reason": "x"}') is None
    assert parse_judgement('{"score": "4", "reason": "x"}') is None
    assert parse_judgement('{"score": 4,') is None


def test_judge_retries_once_then_gives_up():
    replies = iter(["not json", '{"score": 2, "reason": "Weak fit."}'])
    chat = lambda **_: {"message": {"content": next(replies)}}
    assert judge("job", "cv", chat) == {"score": 2, "reason": "Weak fit."}

    always_bad = lambda **_: {"message": {"content": "no"}}
    assert judge("job", "cv", always_bad) is None


def test_cosine():
    import numpy as np
    from embeddings import cosine

    assert cosine(np.array([1.0, 0.0]), np.array([2.0, 0.0])) == 1.0
    assert cosine(np.array([1.0, 0.0]), np.array([0.0, 3.0])) == 0.0


def test_embedder_caches_each_text_once():
    from embeddings import Embedder

    calls = []
    embedder = Embedder(embed=lambda text: calls.append(text) or [1.0, 2.0])
    embedder.vector("a text only this test uses")
    embedder.vector("a text only this test uses")
    assert len(calls) == 1
