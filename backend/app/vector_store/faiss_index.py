"""
FAISS vector index for semantic image search.

Fixes from Phase 3:
- store_vector() takes a real property_image_id (not a bare counter)
- search_vector() returns real PropertyImage IDs
- Index is persisted to disk (faiss_index.bin + metadata.json) on every write
  so the index survives server restarts
"""
import os
import json
import numpy as np
from typing import Optional, List

DIMENSION = 512
INDEX_PATH = "faiss_index.bin"
META_PATH = "faiss_index_meta.json"

# ── Load or create index ──────────────────────────────────────────────────────
try:
    import faiss
    _faiss_available = True
except ImportError:
    _faiss_available = False


def _load_index():
    if not _faiss_available:
        return None, []
    if os.path.exists(INDEX_PATH):
        idx = faiss.read_index(INDEX_PATH)
        with open(META_PATH, "r") as f:
            meta = json.load(f)
        return idx, meta
    return faiss.IndexFlatIP(DIMENSION), []   # Inner product (cosine after normalisation)


_index, _property_image_ids = _load_index()


def _save_index():
    if not _faiss_available or _index is None:
        return
    faiss.write_index(_index, INDEX_PATH)
    with open(META_PATH, "w") as f:
        json.dump(_property_image_ids, f)


def store_vector(vector: np.ndarray, property_image_id: int = -1) -> None:
    """Store a CLIP embedding with its PropertyImage ID. Persists index to disk."""
    if not _faiss_available or _index is None:
        return
    vector = np.array([vector]).astype("float32")
    # Normalise for cosine similarity via inner product
    faiss.normalize_L2(vector)
    _index.add(vector)
    _property_image_ids.append(property_image_id)
    _save_index()


def search_vector(
    query_vector: np.ndarray,
    top_k: int = 10,
    candidate_image_ids: Optional[list[int]] = None
) -> list[int]:
    """
    Search for similar images.
    If candidate_image_ids is provided, restricts search space to only pre-filtered candidate IDs.
    Returns a list of real PropertyImage IDs.
    """
    if not _faiss_available or _index is None or _index.ntotal == 0:
        return []

    candidate_set = set(candidate_image_ids) if candidate_image_ids is not None else None

    # If candidate filter set is provided and empty, return empty immediately
    if candidate_set is not None and len(candidate_set) == 0:
        return []

    query = np.array(query_vector).astype("float32")
    if query.ndim == 1:
        query = np.expand_dims(query, axis=0)
    faiss.normalize_L2(query)

    sel = None
    if candidate_set is not None and hasattr(faiss, "IDSelectorBatch"):
        try:
            matching_indices = [
                idx for idx, pid in enumerate(_property_image_ids)
                if pid in candidate_set
            ]
            if not matching_indices:
                return []
            sel = faiss.IDSelectorBatch(np.array(matching_indices, dtype=np.int64))
        except Exception:
            sel = None

    if sel is not None and hasattr(faiss, "SearchParameters"):
        try:
            params = faiss.SearchParameters(sel=sel)
            D, I = _index.search(query, min(top_k, _index.ntotal), params=params)
        except Exception:
            fetch_k = min(max(top_k * 5, len(candidate_set)), _index.ntotal)
            D, I = _index.search(query, fetch_k)
    else:
        fetch_k = min(top_k * 10 if candidate_set else top_k, _index.ntotal)
        D, I = _index.search(query, fetch_k)

    results = []
    for idx in I[0]:
        if 0 <= idx < len(_property_image_ids):
            pid = _property_image_ids[idx]
            if pid != -1:
                if candidate_set is None or pid in candidate_set:
                    results.append(pid)
                    if len(results) >= top_k:
                        break
    return results