"""Independent support check: a small NLI model judges whether a quote entails a claim."""

import numpy as np
from pydantic import BaseModel
from sentence_transformers import CrossEncoder


class SupportScore(BaseModel):
    entailment: float
    neutral: float
    contradiction: float


class RelevanceChecker:
    """Reranker score for (information need, claim): does the claim address the question?"""

    def __init__(self, model_name: str):
        self.model = CrossEncoder(model_name, device="cpu")

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        return [float(s) for s in self.model.predict(pairs, apply_softmax=False)]


class SupportChecker:
    def __init__(self, model_name: str):
        self.model = CrossEncoder(model_name, device="cpu")
        id2label = self.model.model.config.id2label
        self._index = {label.lower(): int(i) for i, label in id2label.items()}

    def score(self, pairs: list[tuple[str, str]]) -> list[SupportScore]:
        """pairs are (premise = source quote, hypothesis = claim)."""
        if not pairs:
            return []
        logits = np.asarray(self.model.predict(pairs, apply_softmax=False))
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        return [
            SupportScore(
                entailment=float(p[self._index["entailment"]]),
                neutral=float(p[self._index["neutral"]]),
                contradiction=float(p[self._index["contradiction"]]),
            )
            for p in probs
        ]
