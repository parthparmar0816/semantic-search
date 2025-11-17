import os
from pathlib import Path
import faiss
import numpy as np
import pickle
from typing import List, Tuple, Optional
from .config import INDEX_DIR
from app.utils.gen_embeddings import embedding_generator

INDEX_FILE = Path(INDEX_DIR) / "index.faiss"
META_FILE = Path(INDEX_DIR) / "meta.pkl"
CHUNKS_FILE = Path(INDEX_DIR) / "chunks.pkl"
NEXT_ID_FILE = Path(INDEX_DIR) / "next_id.pkl"

class VectorStore:
    def __init__(self):
        self.dim = embedding_generator.dimension
        self.index = None  
        self.meta = {}     
        self.chunks = {}   
        self.next_id = 1   
        self._load_or_create()

    def _load_or_create(self):
        if INDEX_FILE.exists() and META_FILE.exists() and CHUNKS_FILE.exists() and NEXT_ID_FILE.exists():
            self.index = faiss.read_index(str(INDEX_FILE))
            with open(META_FILE, "rb") as f:
                self.meta = pickle.load(f)
            with open(CHUNKS_FILE, "rb") as f:
                self.chunks = pickle.load(f)
            with open(NEXT_ID_FILE, "rb") as f:
                self.next_id = pickle.load(f)
        else:
            quant_index = faiss.IndexFlatIP(self.dim)  
            self.index = faiss.IndexIDMap(quant_index)
            self._save()

    def _save(self):
        faiss.write_index(self.index, str(INDEX_FILE))
        with open(META_FILE, "wb") as f:
            pickle.dump(self.meta, f)
        with open(CHUNKS_FILE, "wb") as f:
            pickle.dump(self.chunks, f)
        with open(NEXT_ID_FILE, "wb") as f:
            pickle.dump(self.next_id, f)

    def add_documents(self, document_id: int, filename: str, chunks: List[str]) -> List[int]:
        vectors = []
        ids = []
        for i, c in enumerate(chunks):
            vec = embedding_generator.embed_query(c).astype("float32")
            vectors.append(vec)
            vid = int(self.next_id)
            ids.append(vid)
            self.meta[vid] = (document_id, filename, i)
            self.chunks[vid] = c
            self.next_id += 1
        if len(vectors) == 0:
            return []
        arr = np.vstack(vectors)
        id_arr = np.array(ids, dtype="int64")
        self.index.add_with_ids(arr, id_arr)
        self._save()
        return ids

    def search(self, query: str, top_k: int = 5) -> List[Tuple[int, float]]:
        q_vec = embedding_generator.embed_query(query).astype("float32").reshape(1, -1)
        # if index is empty, return empty
        if self.index.ntotal == 0:
            return []
        D, I = self.index.search(q_vec, top_k)
        results = []
        for score, vid in zip(D[0], I[0]):
            if vid == -1:
                continue
            results.append((int(vid), float(score)))
        return results

    def get_chunk(self, vector_id: int) -> Optional[str]:
        return self.chunks.get(vector_id)

    def get_meta(self, vector_id: int) -> Optional[Tuple[int, str, int]]:
        return self.meta.get(vector_id)

    def delete_document(self, document_id: int) -> int:
        to_remove = [vid for vid, meta in self.meta.items() if meta[0] == document_id]
        if not to_remove:
            return 0
        id_arr = np.array(to_remove, dtype="int64")
        # faiss remove_ids works on IndexIDMap
        self.index.remove_ids(id_arr)
        # remove from meta/chunks
        removed = 0
        for vid in to_remove:
            self.meta.pop(vid, None)
            self.chunks.pop(vid, None)
            removed += 1
        self._save()
        return removed


vector_store = VectorStore()
