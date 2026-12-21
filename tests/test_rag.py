"""
Tests for ChromaDB Vector Store & Retrieval
"""

import unittest
from pathlib import Path
from src.rag.vector_store import query_similar, _get_collection


class TestVectorStore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import chromadb
        except ImportError:
            raise unittest.SkipTest("chromadb not installed")

        cls.collection = _get_collection()
        # In clean CI environments where data/vector_store/ is not committed,
        # self-seed a single test chunk so vector store and search contracts can be verified.
        if cls.collection.count() == 0:
            from src.rag.vector_store import _get_embedder
            embedder = _get_embedder()
            sample_doc = "NVIDIA reported Q4 revenue of $22.1 billion, up 265% year-over-year driven by Data Center growth."
            sample_emb = embedder.encode([sample_doc]).tolist()
            cls.collection.add(
                documents=[sample_doc],
                embeddings=sample_emb,
                metadatas=[{
                    "ticker": "NVDA",
                    "quarter": "Q4",
                    "year": "2024",
                    "doc_type": "transcript",
                    "speaker_role": "CFO",
                    "call_id": "1",
                    "segment_id": "1",
                }],
                ids=["test_ci_nvda_chunk_1"],
            )

    def test_vector_store_collection_exists(self):
        """Assert ChromaDB collection is created and populated with chunks."""
        count = self.collection.count()
        self.assertGreater(count, 0, "ChromaDB collection should not be empty")

    def test_semantic_query_retrieval(self):
        """Verify semantic search returns relevant documents with expected metadata."""
        query = "revenue growth data center guidance"
        results = query_similar(query, n=3, ticker="NVDA")

        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0)

        top_match = results[0]
        self.assertIn("text", top_match)
        self.assertIn("metadata", top_match)
        self.assertIn("distance", top_match)

        # Distance should be a reasonable cosine distance
        self.assertGreaterEqual(top_match["distance"], 0.0)
        self.assertLess(top_match["distance"], 1.5)

        # Metadata should contain ticker NVDA
        self.assertEqual(top_match["metadata"].get("ticker"), "NVDA")

    def test_chunking_and_combined_metadata_filters(self):
        """Verify character chunking bounds and combined metadata filter builder."""
        from src.rag.vector_store import _build_where_filter, _chunk_text

        chunks = _chunk_text("Semiconductor demand and margin expansion. " * 30, size=512, overlap=64)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(all(50 < len(c) <= 512 for c in chunks))
        self.assertEqual(_chunk_text(""), [])

        wf = _build_where_filter(ticker="NVDA", doc_type="10-K", call_id="62")
        self.assertIn("$and", wf)
        self.assertEqual(len(wf["$and"]), 3)

        # Empty query and unknown ticker should return [] cleanly without raising
        self.assertEqual(query_similar("", n=3), [])
        self.assertEqual(query_similar("revenue", n=3, ticker="NONEXISTENT_TICKER"), [])

    def test_agent_mocked_gemini_and_error_handling(self):
        """Verify MarketMindAgent source attribution under mocked Gemini and graceful fallback when key missing."""
        from unittest.mock import MagicMock, patch
        from src.rag.agent import MarketMindAgent, _call_gemini

        agent = MarketMindAgent(use_rag=True)
        with patch("src.rag.agent.GEMINI_API_KEY", ""):
            self.assertIn("GEMINI_API_KEY", _call_gemini("hello"))
            fb = agent.chat(call_id=1, question="What drove revenue this quarter?")
            self.assertTrue(fb.get("used_fallback"))
            self.assertIn("answer", fb)

        mock_resp = MagicMock()
        mock_resp.text = "Grounded answer citing Source 1. Confidence Level: 80%. Educational use only. Not financial advice."
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_resp
        with patch("src.rag.agent.GEMINI_API_KEY", "mock-key"), \
             patch("src.rag.agent._MIN_INTERVAL", 0.0), \
             patch("google.genai.Client", return_value=mock_client):
            res = agent.chat(call_id=1, question="Summarize revenue and gross margin.")
            self.assertFalse(res.get("used_fallback"))
            self.assertIn("Grounded answer", res["answer"])
            self.assertIsInstance(res["sources"], list)


if __name__ == "__main__":
    unittest.main()
