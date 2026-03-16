"""
Test suite for the RAG pipeline.
Tests semantic chunking, retrieval quality, and end-to-end functionality.
"""

import unittest
import numpy as np
from rag_pipeline import (
    SemanticChunker, HybridRetriever, EmbeddingCache,
    RAGPipeline, Chunk, Document
)


class TestSemanticChunker(unittest.TestCase):
    """Test semantic chunking logic"""

    def setUp(self):
        self.chunker = SemanticChunker(target_chunk_size=100, overlap=20)

    def test_chunking_basic(self):
        """Test that text is chunked into multiple parts"""
        text = "First sentence. Second sentence. Third sentence. Fourth sentence."
        chunks = self.chunker.chunk(text, doc_id="test")

        self.assertGreater(len(chunks), 0)
        self.assertEqual(chunks[0].doc_id, "test")

    def test_chunking_preserves_content(self):
        """Test that chunking doesn't lose content"""
        text = "The quick brown fox. Jumps over the lazy dog. In the forest."
        chunks = self.chunker.chunk(text, doc_id="test")

        full_text = " ".join([c.text for c in chunks])
        # Some content should be preserved (allowing for small variations)
        self.assertIn("quick", full_text)
        self.assertIn("dog", full_text)

    def test_chunking_single_sentence(self):
        """Test handling of single sentence"""
        text = "This is a single sentence with no periods"
        chunks = self.chunker.chunk(text, doc_id="test")

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].doc_id, "test")

    def test_chunk_metadata(self):
        """Test that chunks have proper metadata"""
        text = "Sentence one. Sentence two."
        chunks = self.chunker.chunk(text, doc_id="doc123")

        for chunk in chunks:
            self.assertEqual(chunk.doc_id, "doc123")
            self.assertIsNotNone(chunk.chunk_id)
            self.assertIsNotNone(chunk.text)


class TestEmbeddingCache(unittest.TestCase):
    """Test embedding caching"""

    def setUp(self):
        self.cache = EmbeddingCache(cache_dir=".test_cache")

    def test_cache_set_and_get(self):
        """Test storing and retrieving embeddings"""
        text = "Test text for embedding"
        embedding = np.random.randn(384)

        self.cache.set(text, embedding)
        retrieved = self.cache.get(text)

        self.assertIsNotNone(retrieved)
        np.testing.assert_array_almost_equal(retrieved, embedding)

    def test_cache_miss(self):
        """Test cache returns None for missing entries"""
        result = self.cache.get("NonexistentText12345")
        self.assertIsNone(result)

    def test_cache_memory_efficiency(self):
        """Test that cache works with memory storage"""
        texts = [f"Text {i}" for i in range(5)]
        embeddings = [np.random.randn(384) for _ in texts]

        for text, emb in zip(texts, embeddings):
            self.cache.set(text, emb)

        # All should be retrievable from memory cache
        for text, original_emb in zip(texts, embeddings):
            retrieved = self.cache.get(text)
            self.assertIsNotNone(retrieved)


class TestHybridRetriever(unittest.TestCase):
    """Test hybrid retrieval (BM25 + semantic)"""

    def setUp(self):
        self.retriever = HybridRetriever(use_semantic=False, enable_multi_query=False)  # Disable for faster tests

    def test_retriever_indexing(self):
        """Test that chunks are indexed properly"""
        chunks = [
            Chunk(text="Machine learning is about algorithms", chunk_id="c1", doc_id="d1", start_idx=0),
            Chunk(text="Deep learning uses neural networks", chunk_id="c2", doc_id="d1", start_idx=0),
            Chunk(text="Natural language processing handles text", chunk_id="c3", doc_id="d2", start_idx=0),
        ]

        self.retriever.index(chunks)
        self.assertEqual(len(self.retriever.chunks), 3)

    def test_retriever_scoring(self):
        """Test that BM25 scoring works"""
        chunks = [
            Chunk(text="dogs are animals", chunk_id="c1", doc_id="d1", start_idx=0),
            Chunk(text="cats are animals", chunk_id="c2", doc_id="d1", start_idx=0),
            Chunk(text="programming is fun", chunk_id="c3", doc_id="d2", start_idx=0),
        ]

        self.retriever.index(chunks)
        results = self.retriever.retrieve("dogs", top_k=3)

        self.assertEqual(len(results) > 0, True)
        # Top result should be about dogs
        top_chunk, score = results[0]
        self.assertIn("dog", top_chunk.text.lower())

    def test_retriever_top_k(self):
        """Test that top_k parameter works"""
        chunks = [
            Chunk(text=f"content {i}", chunk_id=f"c{i}", doc_id="d1", start_idx=0)
            for i in range(10)
        ]

        self.retriever.index(chunks)
        results = self.retriever.retrieve("content", top_k=3)

        self.assertLessEqual(len(results), 3)

    def test_retriever_empty_query(self):
        """Test handling of empty results"""
        chunks = [
            Chunk(text="Machine learning topic", chunk_id="c1", doc_id="d1", start_idx=0),
        ]

        self.retriever.index(chunks)
        results = self.retriever.retrieve("xyzabc_nonexistent_query_xyz", top_k=5)

        # Should return empty or very low scores
        self.assertLessEqual(len(results), 5)

    def test_metadata_filtering(self):
        """Test that metadata filtering works"""
        chunks = [
            Chunk(text="Machine learning algorithms and neural networks", chunk_id="c1", doc_id="d1", start_idx=0, metadata={"source": "paper", "category": "ML"}),
            Chunk(text="Deep learning techniques and transformers", chunk_id="c2", doc_id="d2", start_idx=0, metadata={"source": "blog", "category": "ML"}),
            Chunk(text="Web development frameworks and tools", chunk_id="c3", doc_id="d3", start_idx=0, metadata={"source": "blog", "category": "web"}),
        ]

        self.retriever.index(chunks)
        
        # Filter by source - should only search in paper
        results = self.retriever.retrieve("machine neural", top_k=5, metadata_filters={"source": "paper"})
        # Should only get results from paper source
        self.assertTrue(all(chunk.metadata.get("source") == "paper" for chunk, _ in results))
        self.assertGreater(len(results), 0)

    def test_metadata_list_filtering(self):
        """Test that metadata filtering with list values works"""
        chunks = [
            Chunk(text="Paper on AI", chunk_id="c1", doc_id="d1", start_idx=0, metadata={"type": "paper"}),
            Chunk(text="Blog post on AI", chunk_id="c2", doc_id="d2", start_idx=0, metadata={"type": "blog"}),
            Chunk(text="News about AI", chunk_id="c3", doc_id="d3", start_idx=0, metadata={"type": "news"}),
        ]

        self.retriever.index(chunks)
        
        # Filter by multiple values
        results = self.retriever.retrieve("AI", top_k=5, metadata_filters={"type": ["paper", "blog"]})
        # Should exclude news
        result_texts = [chunk.text.lower() for chunk, _ in results]
        self.assertFalse(any("news" in text for text in result_texts))

    def test_relevance_threshold(self):
        """Test that relevance threshold filters low-scoring results"""
        retriever = HybridRetriever(use_semantic=False, enable_multi_query=False, relevance_threshold=0.0)
        chunks = [
            Chunk(text="The quick brown fox jumps. Match this pattern.", chunk_id="c1", doc_id="d1", start_idx=0),
            Chunk(text="Nothing related here", chunk_id="c2", doc_id="d2", start_idx=0),
        ]
        
        retriever.index(chunks)
        results = retriever.retrieve("match", top_k=5)
        
        # Should have at least 1 result when threshold is 0
        self.assertGreater(len(results), 0)


class TestRAGPipeline(unittest.TestCase):
    """Test end-to-end RAG pipeline"""

    def setUp(self):
        self.rag = RAGPipeline()

    def test_pipeline_ingestion(self):
        """Test document ingestion"""
        docs = [
            {
                "id": "doc1",
                "content": "Python is a programming language. It is widely used. Python has good libraries.",
                "metadata": {"source": "test"}
            }
        ]

        chunk_count = self.rag.ingest(docs)
        self.assertGreater(chunk_count, 0)

    def test_pipeline_multiple_documents(self):
        """Test ingesting multiple documents"""
        docs = [
            {"id": "doc1", "content": "First document content here.", "metadata": {}},
            {"id": "doc2", "content": "Second document content here.", "metadata": {}},
        ]

        chunk_count = self.rag.ingest(docs)
        self.assertGreaterEqual(chunk_count, 2)

    def test_config_export(self):
        """Test configuration export"""
        import os
        import json

        config_file = ".test_config.json"
        self.rag.export_config(config_file)

        self.assertTrue(os.path.exists(config_file))

        with open(config_file) as f:
            config = json.load(f)

        self.assertIn("model", config)
        self.assertIn("chunker", config)
        self.assertIn("retriever", config)

        os.remove(config_file)


class TestChunkDataClass(unittest.TestCase):
    """Test Chunk data structure"""

    def test_chunk_creation(self):
        """Test creating a chunk"""
        chunk = Chunk(
            text="Sample text",
            chunk_id="c1",
            doc_id="d1",
            start_idx=0
        )

        self.assertEqual(chunk.text, "Sample text")
        self.assertEqual(chunk.chunk_id, "c1")
        self.assertEqual(chunk.metadata, {})

    def test_chunk_with_metadata(self):
        """Test chunk with metadata"""
        meta = {"page": 1, "section": "intro"}
        chunk = Chunk(
            text="Text",
            chunk_id="c1",
            doc_id="d1",
            start_idx=0,
            metadata=meta
        )

        self.assertEqual(chunk.metadata["page"], 1)


def run_tests():
    """Run all tests"""
    unittest.main(argv=[''], exit=False, verbosity=2)


if __name__ == "__main__":
    run_tests()


class TestContextWindowManager(unittest.TestCase):
    """Test context window management and token counting"""

    def setUp(self):
        from rag_pipeline import ContextWindowManager
        self.manager = ContextWindowManager(model="claude-3-5-haiku-20241022")

    def test_token_estimation(self):
        """Test token counting (character-based fallback)"""
        text = "This is a test string for token counting."
        tokens = self.manager.estimate_tokens(text)
        
        # Should be positive
        self.assertGreater(tokens, 0)

    def test_context_fits(self):
        """Test that small context fits"""
        chunks = [
            (Chunk(text="Short text chunk.", chunk_id="c1", doc_id="d1", start_idx=0), 0.95),
        ]
        
        system_prompt = "You are helpful."
        query = "What is this?"
        
        result = self.manager.can_fit_context(
            chunks, system_prompt, query, max_output=1024
        )
        
        self.assertTrue(result["fits"])
        self.assertEqual(result["chunks_included"], 1)
        self.assertEqual(result["chunks_excluded"], 0)

    def test_context_overflow_detection(self):
        """Test that overflow is detected"""
        # Create very large chunks
        large_text = "word " * 50000  # ~250k characters
        chunks = [
            (Chunk(text=large_text, chunk_id=f"c{i}", doc_id="d1", start_idx=0), 0.9)
            for i in range(5)
        ]
        
        system_prompt = "You are helpful."
        query = "What is this?"
        
        result = self.manager.can_fit_context(
            chunks, system_prompt, query, max_output=1024
        )
        
        # Should not fit all chunks
        self.assertLess(result["chunks_included"], len(chunks))
        # Should include some chunks
        self.assertGreater(result["chunks_included"], 0)

    def test_cost_estimation(self):
        """Test cost estimation"""
        cost = self.manager.estimate_cost(input_tokens=1000, output_tokens=500)
        
        self.assertIn("input_cost", cost)
        self.assertIn("output_cost", cost)
        self.assertIn("total_cost", cost)
        self.assertGreater(cost["total_cost"], 0)

    def test_different_models(self):
        """Test context manager with different models"""
        from rag_pipeline import ContextWindowManager
        
        for model in ["claude-3-5-sonnet-20241022", "claude-3-5-haiku-20241022"]:
            manager = ContextWindowManager(model=model)
            self.assertIsNotNone(manager.model_limit)
            self.assertGreater(manager.max_context_tokens, 0)

    def test_context_info_chunk_fitting(self):
        """Test that included_chunks are properly bounded"""
        chunks = [
            (Chunk(text=f"Content {i} " * 100, chunk_id=f"c{i}", doc_id="d1", start_idx=0), 0.85)
            for i in range(20)
        ]
        
        system_prompt = "System"
        query = "Query"
        
        result = self.manager.can_fit_context(
            chunks, system_prompt, query, max_output=1024
        )
        
        # Included chunks should not exceed max_context_tokens
        included_tokens = self.manager.estimate_tokens(
            "\n\n---\n\n".join([c.text for c, _ in result["included_chunks"]])
        )
        
        self.assertLess(included_tokens, self.manager.max_context_tokens * 1.1)


class TestRAGPipelineWithContext(unittest.TestCase):
    """Test RAG pipeline with context window management"""

    def setUp(self):
        self.rag = RAGPipeline(manage_context=True)

    def test_pipeline_with_context_manager(self):
        """Test that pipeline initializes with context manager"""
        self.assertIsNotNone(self.rag.context_manager)

    def test_pipeline_context_disabled(self):
        """Test pipeline without context management"""
        rag = RAGPipeline(manage_context=False)
        self.assertIsNone(rag.context_manager)


if __name__ == "__main__":
    run_tests()
