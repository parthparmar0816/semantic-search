import re
from typing import List, Dict
from ..vectorstore import vector_store
from ..db import SessionLocal
from ..models import Document

def highlight_snippet(text: str, query: str, window: int = 200) -> str:

    tokens = [t for t in re.findall(r"\w+", query) if len(t) > 0]
    lowered = text.lower()
    if not tokens:
        return text[:window] + ("..." if len(text) > window else "")
    for tok in tokens:
        idx = lowered.find(tok.lower())
        if idx != -1:
            start = max(0, idx - window // 2)
            end = min(len(text), idx + window // 2)
            snippet = text[start:end]
            pattern = re.compile(r"(" + "|".join(re.escape(t) for t in tokens) + r")", re.IGNORECASE)
            snippet = pattern.sub(lambda m: f"<em>{m.group(0)}</em>", snippet)
            if start > 0:
                snippet = "..." + snippet
            if end < len(text):
                snippet = snippet + "..."
            return snippet
    return text[:window] + ("..." if len(text) > window else "")


def search(query: str, top_k: int = 5, filters: Dict = None):
    # Overfetch to allow reranking and aggregation
    overfetch_k = max(top_k * 3, 20)
    vec_results = vector_store.search(query, top_k=overfetch_k)

    if not vec_results:
        return []

    # apply filters and gather hits
    db = SessionLocal()
    try:
        hits = []
        for vid, score in vec_results:
            meta = vector_store.get_meta(vid)
            if meta is None:
                continue
            doc_id, filename, chunk_index = meta
            # filter checks
            if filters:
                doc = db.query(Document).filter(Document.id == doc_id).first()
                if not doc:
                    continue
                # filename_contains
                if 'filename_contains' in filters:
                    if filters['filename_contains'].lower() not in (doc.filename or "").lower():
                        continue
                # tag equal or contained
                if 'tag' in filters:
                    if filters['tag'].lower() not in (doc.tags or "").lower():
                        continue
            chunk_text = vector_store.get_chunk(vid) or ""
            hits.append({
                "document_id": doc_id,
                "filename": filename,
                "chunk_index": chunk_index,
                "chunk_text": chunk_text,
                "score": score
            })

        # Aggregate: choose highest scoring chunk per document
        doc_best = {}
        for h in hits:
            did = h["document_id"]
            cur = doc_best.get(did)
            if (cur is None) or (h["score"] > cur["score"]):
                doc_best[did] = h

        # Rerank documents by best chunk score
        ranked = sorted(doc_best.values(), key=lambda x: x["score"], reverse=True)[:top_k]

        # Format results
        results = []
        for r in ranked:
            snippet = highlight_snippet(r["chunk_text"], query)
            results.append({
                "document_id": int(r["document_id"]),
                "filename": r["filename"],
                "score": float(r["score"]),
                "chunk_index": int(r["chunk_index"]),
                "snippet": snippet
            })
        return results
    finally:
        db.close()
