def precision_recall_f1(labels, predictions):
    tp = sum(1 for y, p in zip(labels, predictions) if y and p)
    fp = sum(1 for y, p in zip(labels, predictions) if not y and p)
    fn = sum(1 for y, p in zip(labels, predictions) if y and not p)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def precision_at_k(ranked_labels, k):
    """Share of the top k results that are relevant."""
    top = ranked_labels[:k]
    return sum(top) / k if k else 0.0


def hit_at_k(ranked_labels, k):
    """1 if any of the top k results is relevant, else 0."""
    return int(any(ranked_labels[:k]))


def reciprocal_rank(ranked_labels):
    for rank, label in enumerate(ranked_labels, 1):
        if label:
            return 1 / rank
    return 0.0
