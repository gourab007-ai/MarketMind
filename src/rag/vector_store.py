"""
MarketMind ChromaDB Vector Store

Embeds transcript segments and SEC 10-Q/10-K filing chunks into ChromaDB using
sentence-transformers (`all-MiniLM-L6-v2`, 384-dim cosine space).
Persists locally to `data/vector_store/chromadb/`.
"""

import sys
from pathlib import Path
from typing import Optional

from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CHROMA_PATH = PROJECT_ROOT / "data" / "vector_store" / "chromadb"
SEC_DIR = PROJECT_ROOT / "data" / "raw" / "sec_filings"
COLLECTION = "marketmind_rag"
MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 512      # characters
CHUNK_OVERLAP = 64    # characters


def _chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping character-based chunks."""
    if not text:
        return []
    step = max(1, size - overlap)
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunk = text[start:end].strip()
        if len(chunk) > 50:
            chunks.append(chunk)
        if end >= len(text):
            break
        start += step
    return chunks


_chroma_client = None
_collection = None
_embedder = None
_embedder_is_dummy = False


def reset_vector_store_cache() -> None:
    """Reset cached ChromaDB client, collection, and embedder references."""
    global _chroma_client, _collection, _embedder, _embedder_is_dummy
    _chroma_client = None
    _collection = None
    _embedder = None
    _embedder_is_dummy = False


def _get_collection():
    global _chroma_client, _collection
    if _collection is not None:
        return _collection

    try:
        import chromadb
        from chromadb.config import Settings
    except ImportError:
        logger.error("chromadb not installed. Run: pip install chromadb")
        raise

    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    _chroma_client = chromadb.PersistentClient(
        path=str(CHROMA_PATH),
        settings=Settings(anonymized_telemetry=False),
    )
    _collection = _chroma_client.get_or_create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )
    return _collection


def _get_embedder():
    global _embedder, _embedder_is_dummy
    if _embedder is not None:
        return _embedder

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        logger.error("sentence-transformers not installed. Run: pip install sentence-transformers")
        raise

    try:
        _embedder = SentenceTransformer(MODEL_NAME)
        _embedder_is_dummy = False
        return _embedder
    except OSError as e:
        logger.warning(f"Failed to load model '{MODEL_NAME}' due to {e}. Using zero-vector fallback embedder.")
        import numpy as np

        class DummyEmbedder:
            def encode(self, texts, **kwargs):
                return np.zeros((len(texts), 384), dtype=np.float32)

        _embedder = DummyEmbedder()
        _embedder_is_dummy = True
        return _embedder


def is_dummy_embedder_active() -> bool:
    """Return True if the offline zero-vector fallback embedder is active."""
    return _embedder_is_dummy


def index_transcripts(batch_size: int = 64, max_chunks_per_segment: int = 40) -> int:
    """Chunk and embed transcript segments from SQLite DB into ChromaDB."""
    from src.db.connection import get_session
    from src.db.models import Company, EarningsCall, TranscriptSegment

    logger.info("Loading transcript segments from DB...")
    session = get_session()
    try:
        rows = (
            session.query(TranscriptSegment, EarningsCall, Company)
            .join(EarningsCall, EarningsCall.call_id == TranscriptSegment.call_id)
            .join(Company, Company.company_id == EarningsCall.company_id)
            .all()
        )
    finally:
        session.close()

    if not rows:
        logger.warning("No transcript segments in DB.")
        return 0

    logger.info(f"Indexing {len(rows)} transcript segments...")
    collection = _get_collection()
    embedder = _get_embedder()

    existing_ids = set(collection.get(include=[])["ids"])
    batch_docs, batch_ids, batch_metas = [], [], []
    added = 0

    for seg, ec, co in rows:
        text = (seg.text or "").strip()
        if not text or len(text) < 20:
            continue

        chunks = _chunk_text(text) if len(text) > CHUNK_SIZE else [text]
        chunks = chunks[:max_chunks_per_segment]

        for ci, chunk in enumerate(chunks):
            doc_id = f"transcript_{seg.call_id}_{seg.segment_id}_{ci}"
            if doc_id in existing_ids:
                continue

            batch_docs.append(chunk)
            batch_ids.append(doc_id)
            batch_metas.append({
                "ticker": co.ticker,
                "quarter": ec.quarter,
                "year": str(ec.fiscal_year),
                "doc_type": "transcript",
                "speaker_role": seg.speaker_role.value if seg.speaker_role else "unknown",
                "call_id": str(seg.call_id),
                "segment_id": str(seg.segment_id),
            })

            if len(batch_docs) >= batch_size:
                _upsert_batch(collection, embedder, batch_docs, batch_ids, batch_metas)
                added += len(batch_docs)
                batch_docs, batch_ids, batch_metas = [], [], []

    if batch_docs:
        _upsert_batch(collection, embedder, batch_docs, batch_ids, batch_metas)
        added += len(batch_docs)

    logger.success(f"Transcript indexing complete (+{added} chunks). Collection size: {collection.count()}")
    return added


def index_sec_filings(batch_size: int = 64, max_chunks_per_filing: int = 120) -> int:
    """Chunk and embed SEC 10-Q/10-K text files into ChromaDB."""
    if not SEC_DIR.exists():
        logger.warning(f"SEC filings dir not found: {SEC_DIR}")
        return 0

    collection = _get_collection()
    embedder = _get_embedder()

    files = sorted(SEC_DIR.rglob("*.txt"))
    if not files:
        logger.warning("No SEC filing .txt files found. Run sec_loader.py first.")
        return 0

    existing_ids = set(collection.get(include=[])["ids"])
    logger.info(f"Indexing {len(files)} SEC filing files...")
    added = 0

    for filepath in files:
        ticker = filepath.parent.name
        filename = filepath.stem
        form_type = "10-K" if "10K" in filename.upper() else "10-Q"
        period = filename.split("_")[-1] if "_" in filename else "unknown"

        text = filepath.read_text(encoding="utf-8", errors="ignore")
        chunks = _chunk_text(text)[:max_chunks_per_filing]

        batch_docs, batch_ids, batch_metas = [], [], []
        for ci, chunk in enumerate(chunks):
            doc_id = f"sec_{ticker}_{filename}_{ci}"
            if doc_id in existing_ids:
                continue

            batch_docs.append(chunk)
            batch_ids.append(doc_id)
            batch_metas.append({
                "ticker": ticker,
                "quarter": "",
                "year": period[:4] if len(period) >= 4 else "unknown",
                "doc_type": form_type,
                "speaker_role": "filing",
                "call_id": "",
                "segment_id": "",
                "source_file": filepath.name,
            })

            if len(batch_docs) >= batch_size:
                _upsert_batch(collection, embedder, batch_docs, batch_ids, batch_metas)
                added += len(batch_docs)
                batch_docs, batch_ids, batch_metas = [], [], []

        if batch_docs:
            _upsert_batch(collection, embedder, batch_docs, batch_ids, batch_metas)
            added += len(batch_docs)

        logger.info(f"  Indexed {len(chunks)} chunks from {filepath.name}")

    logger.success(f"SEC filing indexing complete (+{added} chunks). Collection size: {collection.count()}")
    return added


def _upsert_batch(collection, embedder, docs, ids, metas):
    embeddings = embedder.encode(docs, batch_size=32, show_progress_bar=False).tolist()
    collection.upsert(documents=docs, embeddings=embeddings, ids=ids, metadatas=metas)
    logger.debug(f"Upserted {len(docs)} chunks")


def _build_where_filter(
    ticker: Optional[str] = None,
    doc_type: Optional[str] = None,
    call_id: Optional[str] = None,
) -> Optional[dict]:
    """Build a ChromaDB metadata `where` filter supporting arbitrary combinations of filters."""
    clauses = []
    if ticker:
        clauses.append({"ticker": {"$eq": ticker}})
    if doc_type:
        clauses.append({"doc_type": {"$eq": doc_type}})
    if call_id is not None and str(call_id).strip():
        clauses.append({"call_id": {"$eq": str(call_id)}})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def query_similar(
    query: str,
    n: int = 5,
    ticker: Optional[str] = None,
    doc_type: Optional[str] = None,
    call_id: Optional[str] = None,
) -> list[dict]:
    """
    Semantic search over the ChromaDB collection with optional metadata filtering.

    Returns list of `{text, metadata, distance}` dicts ordered by cosine distance.
    """
    collection = _get_collection()
    total = collection.count()
    if total == 0 or not (query or "").strip():
        return []

    embedder = _get_embedder()
    query_emb = embedder.encode([query]).tolist()

    where = _build_where_filter(ticker=ticker, doc_type=doc_type, call_id=call_id)
    n_res = min(max(1, int(n)), total)

    kwargs = dict(
        query_embeddings=query_emb,
        n_results=n_res,
        include=["documents", "metadatas", "distances"],
    )
    if where:
        kwargs["where"] = where

    try:
        results = collection.query(**kwargs)
    except Exception as e:
        logger.warning(f"ChromaDB query failed (where={where}): {e}")
        return []

    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    dists = (results.get("distances") or [[]])[0]

    return [
        {"text": doc, "metadata": meta, "distance": round(float(dist), 5)}
        for doc, meta, dist in zip(docs, metas, dists)
    ]


def build_vector_store():
    """Full build: index transcripts then SEC filings."""
    logger.info("Building MarketMind ChromaDB Vector Store...")
    index_transcripts()
    index_sec_filings()
    coll = _get_collection()
    logger.success(f"Vector store ready. Total chunks: {coll.count()}")


if __name__ == "__main__":
    build_vector_store()
