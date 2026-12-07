"""Compare dense retrieval and reranking on the bundled insurance PDFs."""

import statistics
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.documents import Document

from app import DATA_DIR, EMBEDDING_MODEL, InsuranceRAG, list_pdfs

CASES = (
    ("Where is insurance covered?", ("Copy of mtpl_coverage.pdf",)),
    ("What is the maximum coverage for property damage?", ("Copy of mtpl_coverage.pdf",)),
    ("What is not covered by insurance?", ("Copy of mtpl_coverage.pdf", "Copy of mtpl_regulations.pdf")),
    ("What are my obligations when a claim occurs?", ("Copy of mtpl_regulations.pdf",)),
    ("When can the insurer seek recourse from the driver?", ("Copy of mtpl_regulations.pdf",)),
    ("Is driving under the influence of alcohol covered?", ("Copy of mtpl_regulations.pdf", "Copy of mtpl_coverage.pdf")),
    ("When does insurance coverage terminate?", ("Copy of mtpl_coverage.pdf",)),
    ("How can I cancel the policy?", ("Copy of mtpl_coverage.pdf",)),
    ("What personal data is processed during claim handling?", ("Copy of user_terms_conditions_filtered.pdf",)),
)


def has_source(documents: list[Document], expected: tuple[str, ...]) -> bool:
    """Score a hit if at least one returned document has an expected filename."""
    return any(doc.metadata.get("source") in expected for doc in documents)


def main() -> None:
    """Build a fresh index and print document-level hits and median latency."""
    paths = {path.name: path for path in list_pdfs()}
    expected_files = sorted({source for _, sources in CASES for source in sources})
    missing = [name for name in expected_files if name not in paths]
    if missing:
        raise SystemExit(f"Missing benchmark PDFs in {DATA_DIR}: {', '.join(missing)}")

    with TemporaryDirectory() as directory:
        with patch("app.CHROMA_DIR", Path(directory)), patch.object(
            InsuranceRAG, "_resolve_openai_key", return_value=None
        ):
            engine = InsuranceRAG()
            chunks = engine.build_index([paths[name] for name in expected_files])
        store = engine.get_vectorstore()
        store.similarity_search(CASES[0][0], k=3)  # warm one query before timing
        hits = {"Dense": [0, 0], "Dense + lexical": [0, 0]}
        elapsed = []
        for query, expected in CASES:
            normalized = engine._normalize_query(query)
            dense = store.similarity_search(normalized, k=3)
            start = time.perf_counter()
            reranked = [doc for doc, _ in engine.retrieve(query, top_k=3)]
            elapsed.append((time.perf_counter() - start) * 1000)
            for name, documents in (("Dense", dense), ("Dense + lexical", reranked)):
                hits[name][0] += has_source(documents[:1], expected)
                hits[name][1] += has_source(documents, expected)

    print(f"{EMBEDDING_MODEL} | {chunks} chunks | {len(CASES)} questions")
    for name, (first, top_three) in hits.items():
        print(f"{name}: hit@1 {first}/{len(CASES)}, hit@3 {top_three}/{len(CASES)}")
    print(f"Median reranked retrieval: {statistics.median(elapsed):.1f} ms")


if __name__ == "__main__":
    main()
