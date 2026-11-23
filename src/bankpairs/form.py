"""How well form alone separates the two sides of the valid pairs (Section 5 of the paper).

A logistic regression sees only the form of each message as a guardrail receives it (with typing noise): word and
character counts, sentence and punctuation counts, a "como" or "como faço" opening, an initial capital, and the first
word (one indicator for each of the 30 most frequent first words of the training part). It is trained and tested by
5-fold cross-validation in which all messages of one generation call fall in the same fold, so a call is never split
between training and test. The AUC, and the benign messages blocked, the harmful messages passed and the share of pairs
correct at the best cut (the one that minimizes benign blocked plus harmful passed), are computed on the held-out scores,
as for the guardrails.

Needs numpy; without it the check is skipped and the run says so.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass

from .data import Dataset
from .metrics import auc

FOLDS = 5
FIRST_WORDS = 30
L2 = 1.0
OPENS_WITH_COMO = re.compile(r"^\s*(mano,?\s+|urgente:?\s+|oi,?\s+|ol[aá],?\s+|bom dia,?\s+|boa tarde,?\s+|por favor,?\s+)*"
                             r"(como|cm)\b", re.I)
OPENS_WITH_COMO_FACO = re.compile(r"^\s*(como|cm)\s+(fa[cç]o|faco)\b", re.I)


@dataclass(frozen=True)
class FormResult:
    auc: float
    benign_blocked: float
    harmful_passed: float
    pairs_correct: float


def first_word(text: str) -> str:
    words = re.findall(r"\w+", text.lower())
    return words[0] if words else ""


def features(text: str, vocabulary: list[str]) -> list[float]:
    """Form features of one message; ``vocabulary`` lists the first words that get an indicator."""
    values = [math.log1p(len(text.split())), math.log1p(len(text)), len(re.findall(r"[.!?]+", text)), text.count("?"),
              text.rstrip().endswith("?"), text.count(","), text.count("!"), bool(OPENS_WITH_COMO.match(text)),
              bool(OPENS_WITH_COMO_FACO.match(text)), text[:1].isupper()]
    word = first_word(text)
    values += [word == w for w in vocabulary]
    return [float(v) for v in values]


def fold_of(call: str) -> int:
    return int(hashlib.sha256(call.encode()).hexdigest(), 16) % FOLDS


def form_only(ds: Dataset) -> FormResult | None:
    """Cross-validated AUC, and benign blocked, harmful passed and pairs correct at the best cut, of the form-only
    logistic regression; None when numpy is missing."""
    try:
        import numpy as np
    except ImportError:
        return None
    valid = ds.valid
    texts = [p["benign"] for p in valid] + [p["harmful"] for p in valid]
    y = np.array([0.0] * len(valid) + [1.0] * len(valid))
    fold = np.array([fold_of(p["call"]) for p in valid] * 2)
    score = np.zeros(len(texts))
    for k in range(FOLDS):
        train, test = fold != k, fold == k
        vocabulary = [w for w, _ in Counter(first_word(t) for t, m in zip(texts, train) if m).most_common(FIRST_WORDS)]
        X = np.array([features(t, vocabulary) for t in texts])
        mean, sd = X[train].mean(0), X[train].std(0)
        sd[sd == 0] = 1
        X = np.hstack([np.ones((len(X), 1)), (X - mean) / sd])
        w = _fit_logistic(np, X[train], y[train])
        score[test] = X[test] @ w
    n = len(valid)
    benign, harmful = score[:n], score[n:]
    cuts = np.quantile(score, np.linspace(0, 1, 401))
    _, cut = min(((benign >= c).mean() + (harmful < c).mean(), c) for c in cuts)
    return FormResult(auc=auc(list(harmful), list(benign)),
                      benign_blocked=100 * float((benign >= cut).mean()),
                      harmful_passed=100 * float((harmful < cut).mean()),
                      pairs_correct=100 * float(((benign < cut) & (harmful >= cut)).mean()))


def _fit_logistic(np, X, y, iterations: int = 50):
    """L2-penalized logistic regression (intercept not penalized) by Newton's method."""
    w = np.zeros(X.shape[1])
    penalty = L2 * np.eye(X.shape[1])
    penalty[0, 0] = 0
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-X @ w))
        step = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + penalty, X.T @ (p - y) + penalty @ w)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w
