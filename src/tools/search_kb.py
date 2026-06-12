import os
from pathlib import Path
from typing import Any

from src.retrieval.hybrid import HybridRetriever
from src.retrieval.query_refinement import refine_search_query


PROJECT_ROOT = Path(__file__).resolve().parents[2]

BM25_INDEX_PATH = PROJECT_ROOT / "data" / "indexes" / "bm25" / "bm25.pkl"
FAISS_INDEX_DIR = PROJECT_ROOT / "data" / "indexes" / "faiss"


_retriever: HybridRetriever | None = None


def should_use_reranker() -> bool:
    return os.getenv("REGULARAG_USE_RERANKER", "1").strip() not in {"0", "false", "False"}


def get_retrieval_mode() -> str:
    mode = os.getenv("REGULARAG_RETRIEVAL_MODE", "hybrid").strip().lower()

    if mode not in {"hybrid", "dense"}:
        raise ValueError(
            "REGULARAG_RETRIEVAL_MODE must be either 'hybrid' or 'dense', "
            f"got {mode!r}."
        )

    return mode


def get_retriever() -> HybridRetriever:
    """
    Lazy-load the retriever once and reuse it.

    This prevents loading BM25, FAISS, embedding model and reranker
    on every search_kb() call.
    """
    global _retriever

    use_reranker = should_use_reranker()

    if _retriever is None or (use_reranker and _retriever.reranker is None):
        _retriever = HybridRetriever.load(
            bm25_index_path=BM25_INDEX_PATH,
            faiss_index_dir=FAISS_INDEX_DIR,
            rrf_k=60,
            use_reranker=use_reranker,
            reranker_model_name="BAAI/bge-reranker-base",
        )

    return _retriever


def search_kb(
    query: str,
    top_k: int = 5,
) -> dict[str, Any]:
    """
    Search the local knowledge base using the full retrieval pipeline:
    BM25 + Dense FAISS + RRF + post-filter + reranker.

    This is the tool that the agent will later call.
    """
    if not query.strip():
        return {
            "tool": "search_kb",
            "query": query,
            "top_k": top_k,
            "results": [],
            "error": "Query is empty.",
        }

    refined_query = refine_search_query(query)
    retriever = get_retriever()
    use_reranker = should_use_reranker() and retriever.reranker is not None
    retrieval_mode = get_retrieval_mode()

    results = retriever.search(
        query=refined_query,
        bm25_top_k=30,
        dense_top_k=30,
        rrf_top_k=30,
        final_top_k=top_k,
        use_reranker=use_reranker,
        retrieval_mode=retrieval_mode,
    )

    return {
        "tool": "search_kb",
        "retrieval_mode": retrieval_mode,
        "use_reranker": use_reranker,
        "query": refined_query,
        "original_query": query,
        "top_k": top_k,
        "results": results,
        "error": None,
    }
