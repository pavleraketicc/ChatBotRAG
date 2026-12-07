"""Offline regression tests for retrieval and index safety."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from app import DATA_DIR, InsuranceRAG


class InsuranceRAGTest(TestCase):
    """Exercise the application without model downloads or a provider key."""

    @patch.object(InsuranceRAG, "_resolve_openai_key", return_value=None)
    def setUp(self, resolve_key: Mock) -> None:
        """Build the engine with a local vector-store double."""
        self.engine = InsuranceRAG()
        self.store = Mock()
        self.engine.vectorstore = self.store

    def test_reranking_prefers_smaller_distance_when_overlap_matches(self) -> None:
        """A farther candidate cannot outrank a closer one on distance alone."""
        near = Document(page_content="vehicle coverage in Italy")
        far = Document(page_content="vehicle coverage in Serbia")
        self.store.similarity_search_with_score.return_value = [(near, 0.2), (far, 0.9)]

        self.assertEqual(self.engine.retrieve("vehicle coverage", top_k=1)[0][0], near)

    def test_generation_does_not_invoke_service_without_evidence(self) -> None:
        """Return the no-evidence status without invoking Ollama."""
        self.engine.ollama_llm = Mock()

        self.assertEqual(self.engine.generate("What's covered?", [], "Auto"), ("No evidence retrieved.", "none"))
        self.engine.ollama_llm.invoke.assert_not_called()

    def test_build_index_refuses_to_overwrite_existing_collection(self) -> None:
        """Changing corpora must not erase a previously built index."""
        self.store.get.return_value = {"ids": ["existing"]}
        with self.assertRaisesRegex(RuntimeError, "Index already exists"):
            self.engine.build_index([])

        self.store.add_documents.assert_not_called()
        self.store.delete_collection.assert_not_called()

    def test_pdf_ingestion_keeps_source_and_one_indexed_page(self) -> None:
        """Index a bundled PDF in real Chroma with no network or model download."""
        self.engine.vectorstore = None
        self.engine.embeddings = DeterministicFakeEmbedding(size=16)
        pdf = DATA_DIR / "Copy of mtpl_coverage.pdf"

        with TemporaryDirectory() as directory, patch("app.CHROMA_DIR", Path(directory)):
            self.assertGreater(self.engine.build_index([pdf]), 0)
            document, _ = self.engine.retrieve("property damage", top_k=1)[0]

        self.assertEqual(document.metadata["source"], pdf.name)
        self.assertGreaterEqual(document.metadata["page"], 1)
