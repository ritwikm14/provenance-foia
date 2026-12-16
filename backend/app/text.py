"""Keyword tokenizer shared by BM25 search and the evaluation scripts.

Kept apart from retrieval.py so that light scripts can tokenize without importing
PyTorch and the embedding models (several GB of memory on Windows).
"""

import bm25s
import Stemmer

_stemmer = Stemmer.Stemmer("english")


def tokenize(texts: list[str] | str, **kwargs):
    return bm25s.tokenize(texts, stopwords="en", stemmer=_stemmer, show_progress=False, **kwargs)
