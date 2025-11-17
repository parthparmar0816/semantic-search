from fastapi import APIRouter, Query, HTTPException
from typing import Optional
from app.schemas import SearchRequest
from app.services.search_service import search
from app.services.suggestions import  extract_top_keywords

router = APIRouter(prefix="/search", tags=["search"])

@router.post("")
def run_search(req: SearchRequest):
    res = search(req.query, top_k=req.top_k, filters=req.filters)
    return {"query": req.query, "results": res}

@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/suggestions/keywords")
def keyword_suggestions(
    top_k: int = Query(20, ge=1, le=200),
    refresh: bool = Query(False, description="Recompute TF-IDF keywords"),
):

    keywords = extract_top_keywords(top_k=top_k, refresh=refresh)
    return {"top_k": top_k, "keywords": [{"term": t, "score": float(s)} for t, s in keywords]}