"""
Production-ready RAG Pipeline with Semantic Chunking & Hybrid Retrieval

Features:
- Semantic chunking using sentence transformers (avoids breaking semantic units)
- Hybrid retrieval: BM25 lexical search + dense semantic similarity
- Streaming generation with token callbacks
- Caching layer for embeddings & responses
- Context window management with token counting & adaptive retrieval
- Comprehensive error handling & logging
"""

import logging
import hashlib
import json
from typing import Iterator, Optional, TypedDict
from dataclasses import dataclass, asdict, field
from pathlib import Path
import re

import numpy as np
from anthropic import Anthropic

# Token counting (approximate)
try:
    import tiktoken
    HAS_TIKTOKEN = True
except ImportError:
    HAS_TIKTOKEN = False

# Optional: for semantic chunking
try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False

# BM25 for lexical search
try:
    from rank_bm25 import BM25Okapi
    HAS_BM25 = True
except ImportError:
    HAS_BM25 = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Document(TypedDict):
    """Document representation"""
    id: str
    content: str
    metadata: dict


@dataclass
class Chunk:
    """Text chunk with embedding cache"""
    text: str
    chunk_id: str
    doc_id: str
    start_idx: int
    embedding: Optional[np.ndarray] = None
    metadata: dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class SemanticChunker:
    """
    Split documents into semantic units (sentences/paragraphs) rather than fixed sizes.
    Prevents breaking up conceptually related content.
    """

    def __init__(self, target_chunk_size: int = 512, overlap: int = 128):
        """
        Args:
            target_chunk_size: Target characters per chunk (soft limit)
            overlap: Character overlap between chunks to maintain context
        """
        self.target_chunk_size = target_chunk_size
        self.overlap = overlap

    def chunk(self, text: str, doc_id: str = "doc_0") -> list[Chunk]:
        """
        Semantically chunk text by sentences, respecting soft size limits.
        
        Strategy:
        1. Split into sentences (period, !, ?, newline)
        2. Group sentences until approaching target_chunk_size
        3. Create overlapping chunks
        """
        # Normalize whitespace
        text = re.sub(r'\n+', '\n', text.strip())

        # Split into sentences (simple regex; production code might use spaCy)
        sentence_pattern = r'(?<=[.!?])\s+(?=[A-Z])|(?<=\n)(?=[A-Z])|(?<=[.!?])\n+'
        sentences = [s.strip() for s in re.split(sentence_pattern, text) if s.strip()]

        if not sentences:
            # Fallback: single chunk
            return [
                Chunk(
                    text=text,
                    chunk_id=f"{doc_id}_0",
                    doc_id=doc_id,
                    start_idx=0,
                )
            ]

        chunks = []
        current_chunk = []
        current_length = 0
        chunk_count = 0

        for sentence in sentences:
            sentence_length = len(sentence)

            # Start new chunk if adding this sentence would exceed limit
            if current_length + sentence_length > self.target_chunk_size and current_chunk:
                chunk_text = ' '.join(current_chunk)
                chunks.append(
                    Chunk(
                        text=chunk_text,
                        chunk_id=f"{doc_id}_{chunk_count}",
                        doc_id=doc_id,
                        start_idx=len(' '.join(sentences[:sentences.index(current_chunk[0])])),
                    )
                )
                chunk_count += 1

                # Overlap: keep last sentence(s) from previous chunk
                if len(current_chunk) > 1 and self.overlap > 0:
                    # Find how many sentences fit in overlap window
                    overlap_text = ' '.join(current_chunk[-1:])
                    overlap_count = 1
                    while overlap_count < len(current_chunk) and len(overlap_text) < self.overlap:
                        overlap_text = ' '.join(current_chunk[-(overlap_count + 1):])
                        overlap_count += 1
                    current_chunk = current_chunk[-(overlap_count):]
                    current_length = len(' '.join(current_chunk))
                else:
                    current_chunk = []
                    current_length = 0

            current_chunk.append(sentence)
            current_length += sentence_length + 1  # +1 for space

        # Final chunk
        if current_chunk:
            chunks.append(
                Chunk(
                    text=' '.join(current_chunk),
                    chunk_id=f"{doc_id}_{chunk_count}",
                    doc_id=doc_id,
                    start_idx=0,
                )
            )

        logger.info(f"Chunked {len(sentences)} sentences into {len(chunks)} semantic chunks")
        return chunks


class EmbeddingCache:
    """Simple file-based embedding cache to avoid re-embedding identical text"""

    def __init__(self, cache_dir: str = ".embedding_cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.memory_cache = {}

    def _hash_text(self, text: str) -> str:
        """Create deterministic hash of text"""
        return hashlib.sha256(text.encode()).hexdigest()

    def get(self, text: str) -> Optional[np.ndarray]:
        """Retrieve embedding from cache"""
        text_hash = self._hash_text(text)

        # Check memory first
        if text_hash in self.memory_cache:
            return self.memory_cache[text_hash]

        # Check disk
        cache_file = self.cache_dir / f"{text_hash}.npy"
        if cache_file.exists():
            embedding = np.load(cache_file)
            self.memory_cache[text_hash] = embedding
            return embedding

        return None

    def set(self, text: str, embedding: np.ndarray) -> None:
        """Store embedding in cache"""
        text_hash = self._hash_text(text)
        self.memory_cache[text_hash] = embedding
        np.save(self.cache_dir / f"{text_hash}.npy", embedding)


class HybridRetriever:
    """
    Hybrid retrieval combining:
    1. BM25 (lexical/keyword search) - good for specific terms
    2. Semantic similarity - good for meaning-based queries
    3. Metadata filtering - filter chunks by document attributes
    4. Multi-query expansion - generate alternative query formulations
    """

    def __init__(
        self,
        use_semantic: bool = True,
        semantic_weight: float = 0.6,
        enable_multi_query: bool = True,
        relevance_threshold: float = 0.1
    ):
        """
        Args:
            use_semantic: Whether to use semantic similarity (requires embeddings)
            semantic_weight: Weight for semantic scores (0-1); lexical gets 1-weight
            enable_multi_query: Generate alternative query phrasings for better recall
            relevance_threshold: Minimum score to include a chunk (0-1)
        """
        self.use_semantic = use_semantic and HAS_SENTENCE_TRANSFORMERS
        self.semantic_weight = semantic_weight
        self.enable_multi_query = enable_multi_query
        self.relevance_threshold = relevance_threshold
        self.chunks: list[Chunk] = []
        self.bm25_index = None
        self.embedding_model = None
        self.embedding_cache = EmbeddingCache()
        self.client = Anthropic()

        if self.use_semantic:
            logger.info("Loading sentence-transformers model...")
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

    def index(self, chunks: list[Chunk]) -> None:
        """Build retrieval indices"""
        self.chunks = chunks

        # Build BM25 index
        tokenized_chunks = [chunk.text.lower().split() for chunk in chunks]
        self.bm25_index = BM25Okapi(tokenized_chunks)
        logger.info(f"Indexed {len(chunks)} chunks with BM25")

        # Pre-compute semantic embeddings
        if self.use_semantic:
            logger.info("Computing semantic embeddings...")
            for chunk in chunks:
                cached = self.embedding_cache.get(chunk.text)
                if cached is not None:
                    chunk.embedding = cached
                else:
                    embedding = self.embedding_model.encode(
                        chunk.text, convert_to_numpy=True
                    )
                    chunk.embedding = embedding
                    self.embedding_cache.set(chunk.text, embedding)

    def _expand_query(self, query: str) -> list[str]:
        """
        Generate alternative phrasings of the query using Claude.
        Improves recall by retrieving chunks matching different formulations.
        
        Returns: List of 3 alternative query phrasings (including original)
        """
        if not self.enable_multi_query:
            return [query]

        try:
            expansion_prompt = f"""Generate 2 alternative phrasings of this search query.
Keep them concise (under 15 words each).
Return only the 2 alternative phrasings, one per line. Do not include explanations.

Original query: {query}"""

            response = self.client.messages.create(
                model="claude-3-5-haiku-20241022",  # Fast, cheap
                max_tokens=100,
                messages=[{"role": "user", "content": expansion_prompt}]
            )

            expansions = response.content[0].text.strip().split('\n')
            # Return original + up to 2 expansions
            return [query] + [e.strip() for e in expansions if e.strip()][:2]

        except Exception as e:
            logger.warning(f"Multi-query expansion failed: {e}. Using original query only.")
            return [query]

    def _filter_by_metadata(
        self,
        chunks: list[Chunk],
        metadata_filters: Optional[dict] = None
    ) -> list[Chunk]:
        """
        Filter chunks by metadata criteria.
        
        Args:
            chunks: List of chunks to filter
            metadata_filters: Dict of {key: value} or {key: [values]} to match
            
        Returns:
            Filtered chunks
        """
        if not metadata_filters:
            return chunks

        filtered = []
        for chunk in chunks:
            match = True
            for key, value in metadata_filters.items():
                chunk_val = chunk.metadata.get(key)
                if isinstance(value, list):
                    # Match if chunk's value is in the list
                    if chunk_val not in value:
                        match = False
                        break
                else:
                    # Exact match
                    if chunk_val != value:
                        match = False
                        break
            if match:
                filtered.append(chunk)

        return filtered

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        metadata_filters: Optional[dict] = None,
        use_multi_query: Optional[bool] = None
    ) -> list[tuple[Chunk, float]]:
        """
        Retrieve most relevant chunks using hybrid scoring + optional filtering.
        
        Args:
            query: User search query
            top_k: Number of top chunks to return
            metadata_filters: Optional dict to filter by metadata
                             e.g., {"source": "wikipedia"} or {"category": ["news", "blog"]}
            use_multi_query: Override instance setting for this query
        
        Returns: List of (Chunk, relevance_score) tuples, sorted by score
        """
        if not self.chunks:
            return []

        # Determine which queries to use
        use_expansion = self.enable_multi_query if use_multi_query is None else use_multi_query
        queries = self._expand_query(query) if use_expansion else [query]

        # Accumulate scores across all query formulations
        accumulated_scores = np.zeros(len(self.chunks))

        for query_variant in queries:
            scores = np.zeros(len(self.chunks))

            # BM25 lexical scores
            query_tokens = query_variant.lower().split()
            bm25_scores = self.bm25_index.get_scores(query_tokens)
            bm25_scores = (bm25_scores - bm25_scores.min()) / (bm25_scores.max() - bm25_scores.min() + 1e-10)
            scores += (1 - self.semantic_weight) * bm25_scores

            # Semantic similarity scores
            if self.use_semantic:
                query_embedding = self.embedding_model.encode(query_variant, convert_to_numpy=True)
                semantic_scores = []
                for chunk in self.chunks:
                    if chunk.embedding is None:
                        semantic_scores.append(0.0)
                    else:
                        similarity = np.dot(query_embedding, chunk.embedding)
                        semantic_scores.append(similarity)
                semantic_scores = np.array(semantic_scores)
                semantic_scores = (semantic_scores - semantic_scores.min()) / (semantic_scores.max() - semantic_scores.min() + 1e-10)
                scores += self.semantic_weight * semantic_scores

            # Accumulate
            accumulated_scores += scores

        # Average scores across queries
        accumulated_scores /= len(queries)

        # Apply metadata filtering
        if metadata_filters:
            filtered_chunks = self._filter_by_metadata(self.chunks, metadata_filters)
            filtered_indices = {self.chunks.index(chunk) for chunk in filtered_chunks}
            # Zero out scores for non-matching chunks
            for i in range(len(accumulated_scores)):
                if i not in filtered_indices:
                    accumulated_scores[i] = 0.0

        # Sort and return top-k above threshold
        top_indices = np.argsort(accumulated_scores)[::-1][:top_k]
        results = [
            (self.chunks[i], float(accumulated_scores[i]))
            for i in top_indices
            if accumulated_scores[i] >= self.relevance_threshold
        ]

        return results


class ContextWindowManager:
    """
    Manages token counting and context window constraints for LLM prompts.
    
    Ensures context fits within model's token limit, provides adaptive retrieval,
    and estimates costs before generation.
    """

    # Model token limits (from Claude API docs)
    MODEL_LIMITS = {
        "claude-3-5-sonnet-20241022": 200_000,
        "claude-3-5-haiku-20241022": 200_000,
        "claude-3-opus-20250219": 200_000,
        "claude-3-sonnet-20240229": 200_000,
        "claude-3-haiku-20240307": 200_000,
    }

    # Model pricing (input/output tokens in USD per 1M tokens)
    MODEL_PRICING = {
        "claude-3-5-sonnet-20241022": {"input": 3.00, "output": 15.00},
        "claude-3-5-haiku-20241022": {"input": 0.80, "output": 4.00},
        "claude-3-opus-20250219": {"input": 15.00, "output": 75.00},
        "claude-3-sonnet-20240229": {"input": 3.00, "output": 15.00},
        "claude-3-haiku-20240307": {"input": 0.25, "output": 1.25},
    }

    def __init__(self, model: str = "claude-3-5-sonnet-20241022", max_context_tokens: int = None):
        """
        Args:
            model: Model name (must be in MODEL_LIMITS)
            max_context_tokens: Max tokens for context (default: 80% of model limit)
        """
        self.model = model
        self.model_limit = self.MODEL_LIMITS.get(model, 200_000)
        self.max_context_tokens = max_context_tokens or int(self.model_limit * 0.8)
        self.max_output_tokens = 4096  # Reserve for generation

        # Initialize tokenizer if available
        self.tokenizer = None
        if HAS_TIKTOKEN:
            try:
                self.tokenizer = tiktoken.encoding_for_model("gpt-4")
            except Exception as e:
                logger.warning(f"Failed to initialize tiktoken: {e}. Using character-based estimation.")

    def estimate_tokens(self, text: str) -> int:
        """
        Estimate token count for text.
        Uses tiktoken if available, falls back to character-based heuristic.
        
        Heuristic: ~4 characters per token on average (conservative estimate)
        """
        if self.tokenizer:
            try:
                return len(self.tokenizer.encode(text))
            except Exception as e:
                logger.warning(f"Token counting failed: {e}")

        # Fallback: character-based estimate
        # For English text, ~1 token per 4 characters (conservative)
        return max(1, len(text) // 4)

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> dict:
        """
        Estimate cost for a completion.
        
        Returns:
            {input_cost, output_cost, total_cost} in USD
        """
        pricing = self.MODEL_PRICING.get(self.model, {"input": 1.00, "output": 5.00})

        input_cost = (input_tokens / 1_000_000) * pricing["input"]
        output_cost = (output_tokens / 1_000_000) * pricing["output"]
        total_cost = input_cost + output_cost

        return {
            "input_cost": input_cost,
            "output_cost": output_cost,
            "total_cost": total_cost,
        }

    def can_fit_context(
        self,
        chunks: list[tuple[Chunk, float]],
        system_prompt: str,
        query: str,
        max_output: int = 1024
    ) -> dict:
        """
        Check if retrieved chunks fit in context window.
        
        Args:
            chunks: List of (Chunk, score) tuples
            system_prompt: System message
            query: User query
            max_output: Expected output token count
            
        Returns:
            {
                "fits": bool,
                "total_tokens": int,
                "context_tokens": int,
                "chunks_included": int,
                "chunks_excluded": int,
                "truncation_warning": str or None,
                "cost_estimate": dict
            }
        """
        system_tokens = self.estimate_tokens(system_prompt)
        query_tokens = self.estimate_tokens(query)
        overhead = 50  # Overhead for prompt structure

        used = system_tokens + query_tokens + overhead + max_output

        included_chunks = []
        excluded_chunks = []
        context_tokens = 0

        for chunk, score in chunks:
            chunk_tokens = self.estimate_tokens(chunk.text)
            separator_tokens = self.estimate_tokens("\n\n---\n\n")

            if context_tokens + chunk_tokens + separator_tokens <= self.max_context_tokens:
                included_chunks.append((chunk, score))
                context_tokens += chunk_tokens + separator_tokens
            else:
                excluded_chunks.append((chunk, score))

        total_tokens = used + context_tokens

        fits = total_tokens <= self.model_limit
        warning = None

        if not fits:
            pct = (total_tokens / self.model_limit) * 100
            warning = f"Context exceeds limit by {pct - 100:.1f}%. {len(excluded_chunks)} chunks excluded."
        elif len(excluded_chunks) > 0:
            warning = f"Soft limit applied: {len(excluded_chunks)} chunks excluded to stay below {self.max_context_tokens} context tokens."

        cost = self.estimate_cost(total_tokens, max_output)

        return {
            "fits": fits,
            "total_tokens": total_tokens,
            "context_tokens": context_tokens,
            "chunks_included": len(included_chunks),
            "chunks_excluded": len(excluded_chunks),
            "truncation_warning": warning,
            "cost_estimate": cost,
            "included_chunks": included_chunks,
        }


class RAGPipeline:
    """Complete production RAG system with context window management"""

    def __init__(self, model: str = "claude-3-5-sonnet-20241022", manage_context: bool = True):
        self.model = model
        self.client = Anthropic()
        self.chunker = SemanticChunker(target_chunk_size=512)
        self.retriever = HybridRetriever(use_semantic=HAS_SENTENCE_TRANSFORMERS)
        self.response_cache = {}
        self.context_manager = ContextWindowManager(model) if manage_context else None

    def ingest(self, documents: list[Document]) -> int:
        """
        Ingest documents and build retrieval indices.
        
        Args:
            documents: List of documents with id, content, metadata
            
        Returns:
            Total number of chunks created
        """
        all_chunks = []

        for doc in documents:
            chunks = self.chunker.chunk(doc['content'], doc_id=doc['id'])
            for chunk in chunks:
                chunk.metadata = doc.get('metadata', {})
            all_chunks.extend(chunks)

        self.retriever.index(all_chunks)
        logger.info(f"Ingested {len(documents)} documents → {len(all_chunks)} chunks")

        return len(all_chunks)

    def query(
        self,
        query: str,
        top_k: int = 5,
        stream: bool = True,
        metadata_filters: Optional[dict] = None,
        include_retrieval_info: bool = False,
        check_context: bool = True,
        return_context_info: bool = False
    ) -> Iterator[str]:
        """
        Query the RAG system with streaming generation and context window management.
        
        Args:
            query: User question
            top_k: Initial number of chunks to retrieve
            stream: Whether to stream tokens as they arrive
            metadata_filters: Optional dict to filter retrieved chunks by metadata
                             e.g., {"source": "wikipedia"}
            include_retrieval_info: If True, include retrieval scores in response
            check_context: If True, validate context fits in token window
            return_context_info: If True, yield context metadata before response
            
        Yields:
            Token strings (if stream=True) or full response (if stream=False)
            If return_context_info=True, first yields a JSON context info object
        """
        # Retrieve relevant chunks
        retrieved = self.retriever.retrieve(
            query,
            top_k=top_k,
            metadata_filters=metadata_filters
        )

        if not retrieved:
            yield "No relevant documents found."
            return

        # Check context window fit
        system_prompt = """You are a helpful assistant. Answer the user's question based on the provided context.
If the context doesn't contain relevant information, say so clearly.
Be concise and factual."""

        context_info = None
        chunks_to_use = retrieved

        if check_context and self.context_manager:
            context_info = self.context_manager.can_fit_context(
                retrieved,
                system_prompt,
                query,
                max_output=1024
            )

            if context_info["truncation_warning"]:
                logger.warning(context_info["truncation_warning"])

            # Use only the chunks that fit
            chunks_to_use = context_info["included_chunks"]

            # Optionally return context info to caller
            if return_context_info:
                yield json.dumps({
                    "type": "context_info",
                    "chunks_used": context_info["chunks_included"],
                    "chunks_excluded": context_info["chunks_excluded"],
                    "total_tokens": context_info["total_tokens"],
                    "context_tokens": context_info["context_tokens"],
                    "warning": context_info["truncation_warning"],
                    "estimated_cost": context_info["cost_estimate"],
                }) + "\n"

        if not chunks_to_use:
            yield "Context exceeded token limit. No chunks could fit. Please refine your query."
            return

        # Build context
        context_parts = []
        for chunk, score in chunks_to_use:
            relevance_marker = f"[Doc: {chunk.doc_id}, Relevance: {score:.2f}]" if include_retrieval_info else f"[Relevance: {score:.2f}]"
            context_parts.append(f"{relevance_marker}\n{chunk.text}")

        context = "\n\n---\n\n".join(context_parts)

        # Build prompt
        user_message = f"""Context:
{context}

Question: {query}"""

        # Check response cache
        cache_key = hashlib.sha256(query.encode()).hexdigest()
        if cache_key in self.response_cache:
            cached = self.response_cache[cache_key]
            if isinstance(cached, str):
                yield cached
            return

        # Stream generation
        if stream:
            full_response = ""
            with self.client.messages.stream(
                model=self.model,
                max_tokens=1024,
                system=system_prompt,
                messages=[{"role": "user", "content": user_message}],
            ) as stream:
                for text in stream.text_stream:
                    full_response += text
                    yield text

            # Cache response
            self.response_cache[cache_key] = full_response

        else:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                system=system_prompt,
                messages=[{"role": "user", "content": user_message}],
            )
            result = response.content[0].text
            self.response_cache[cache_key] = result
            yield result

    def export_config(self, filepath: str = "rag_config.json") -> None:
        """Export pipeline config for reproducibility"""
        config = {
            "model": self.model,
            "chunker": {
                "target_chunk_size": self.chunker.target_chunk_size,
                "overlap": self.chunker.overlap,
            },
            "retriever": {
                "use_semantic": self.retriever.use_semantic,
                "semantic_weight": self.retriever.semantic_weight,
            },
        }
        with open(filepath, 'w') as f:
            json.dump(config, f, indent=2)
        logger.info(f"Config exported to {filepath}")
