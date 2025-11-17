import logging
import re
from collections import Counter, defaultdict
from typing import List, Tuple, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from ..vectorstore import vector_store

logger = logging.getLogger("app.suggestions_service")

# In-memory caches
_ngram_index = None      
_corpus_texts = None     
_tfidf_keywords = None    

CLEAN_RE = re.compile(r"[^\w\s]")


def _get_corpus_texts() -> List[str]:
    """
    Returns a list of chunk texts from the vector store.
    Cached in _corpus_texts for efficiency.
    """
    global _corpus_texts
    if _corpus_texts is None:
        logger.info("Building corpus from vector_store.chunks")
        # vector_store.chunks is dict: vector_id -> chunk_text
        texts = []
        try:
            # It's a potentially large dict; we only use values()
            for vid, text in vector_store.chunks.items():
                if text and isinstance(text, str) and text.strip():
                    texts.append(text.strip())
        except Exception as e:
            logger.error("Error reading vector_store.chunks", exc_info=True)
            texts = []
        _corpus_texts = texts
    return _corpus_texts


def extract_top_keywords(top_k: int = 20, refresh: bool = False, max_features: int = 20000) -> List[Tuple[str, float]]:
    """
    Extract top global keywords across entire corpus using TF-IDF.
    - top_k: number of keywords to return
    - refresh: rebuild cached tfidf results
    - max_features: TfidfVectorizer max features
    Returns list of (term, score) sorted desc by score.
    """
    global _tfidf_keywords, _corpus_texts
    if _tfidf_keywords is not None and not refresh:
        return _tfidf_keywords[:top_k]

    texts = _get_corpus_texts()
    if not texts:
        return []

    try:
        logger.info("Computing TF-IDF across %d documents", len(texts))
        # Use basic preprocessing: lowercase + token pattern words only
        vectorizer = TfidfVectorizer(
            input="content",
            lowercase=True,
            analyzer="word",
            token_pattern=r"(?u)\b\w\w+\b",
            max_features=max_features,
            stop_words="english",
        )
        X = vectorizer.fit_transform(texts)  
        # Compute average TF-IDF score for each term across documents
        # sum across rows and divide by n_docs -> mean score
        import numpy as np

        # Sum tf-idf per term:
        term_sums = np.asarray(X.sum(axis=0)).ravel()
        # Alternatively average:
        # term_means = np.asarray(X.mean(axis=0)).ravel()
        terms = vectorizer.get_feature_names_out()
        term_scores = list(zip(terms, term_sums))
        term_scores.sort(key=lambda x: x[1], reverse=True)
        _tfidf_keywords = term_scores
        return term_scores[:top_k]
    except Exception as e:
        logger.error("TF-IDF extraction failed", exc_info=True)
        return []
