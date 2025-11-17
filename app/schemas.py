from pydantic import BaseModel
from datetime import datetime
from typing import Optional, List, Dict

class DocumentCreate(BaseModel):
    filename: str
    filepath: str
    content: str
    chunks: int
    tags: Optional[str] = ""

class DocumentOut(BaseModel):
    id: int
    filename: str
    filepath: str
    chunks: int
    tags: str
    uploaded_at: datetime

    class Config:
        orm_mode = True

class SearchRequest(BaseModel):
    query: str
    top_k: Optional[int] = 5
    filters: Optional[Dict] = None

class SearchHit(BaseModel):
    document_id: int
    filename: str
    score: float
    snippet: str
    chunk_index: int
