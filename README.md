# RAG Pipeline v0.1.0

Production-ready Retrieval-Augmented Generation system with **semantic chunking**, **hybrid retrieval**, and **streaming generation**.

## Features

✅ **Semantic Chunking** – Splits documents by sentences rather than fixed sizes, preserving semantic units  
✅ **Hybrid Retrieval** – Combines BM25 lexical search + dense semantic similarity for better recall  
✅ **Response Caching** – Caches embeddings and responses to reduce API calls  
✅ **Streaming Generation** – Real-time token streaming using Claude API  
✅ **Production-Ready** – Comprehensive error handling, logging, and configuration export  

## Architecture

```
Documents
    ↓
[Semantic Chunker] → Chunks
    ↓
[Hybrid Retriever]
    ├─ BM25 Index (lexical)
    ├─ Embeddings (semantic)
    └─ Merged scoring
    ↓
[Context Assembly]
    ↓
[Claude] → Streaming Response
    ↓
[Cache]
```

## Installation

```bash
pip install -r requirements.txt
```

**Dependencies:**
- `anthropic>=0.28.0` – Claude API
- `sentence-transformers>=2.2.0` – Semantic embeddings
- `rank-bm25>=0.2.1` – Lexical search
- `numpy>=1.24.0` – Numerical operations

## Quick Start

```python
from rag_pipeline import RAGPipeline, Document

# Initialize
rag = RAGPipeline(model="claude-3-5-sonnet-20241022")

# Ingest documents
documents = [
    {
        "id": "doc1",
        "content": "Your document text here...",
        "metadata": {"source": "example"}
    }
]
rag.ingest(documents)

# Query with streaming
query = "Your question?"
for token in rag.query(query, top_k=5, stream=True):
    print(token, end="", flush=True)
```

## API Reference

### RAGPipeline

#### `__init__(model: str)`
Initialize the pipeline with a Claude model.

#### `ingest(documents: list[Document]) -> int`
Load and index documents. Returns total number of chunks created.

**Document format:**
```python
{
    "id": "unique_doc_id",
    "content": "Full document text",
    "metadata": {"key": "value"}  # Optional
}
```

#### `query(query: str, top_k: int = 5, stream: bool = True) -> Iterator[str]`
Query the knowledge base.

- `query`: User question
- `top_k`: Number of retrieved chunks to use as context
- `stream`: If True, yields tokens; if False, yields full response

### SemanticChunker

Splits documents into semantic units (sentences) rather than fixed-size chunks.

**Configuration:**
- `target_chunk_size` (default: 512) – Target characters per chunk (soft limit)
- `overlap` (default: 128) – Character overlap between chunks

### HybridRetriever

Combines lexical (BM25) and semantic (embedding) search.

**Configuration:**
- `use_semantic` – Enable semantic similarity (requires embeddings)
- `semantic_weight` – Balance between semantic (0-1) and lexical (1-semantic_weight)

## Why Semantic Chunking?

❌ **Naive chunking (fixed-size):**
```
| 512 chars | 512 chars | ... |
```
Problem: Splits mid-sentence, breaks semantic units

✅ **Semantic chunking:**
```
| Sentence 1. Sentence 2. Sentence 3. |
| Sentence 3. Sentence 4. Sentence 5. |
```
Benefit: Preserves meaning, better retrieval quality

## Why Hybrid Retrieval?

- **BM25 alone:** Good for exact term matching but misses synonyms
- **Semantic alone:** Good for meaning but sensitive to irrelevant similar docs
- **Hybrid:** Best of both – catches keywords AND meaning

Scores are merged:
```
final_score = (1 - semantic_weight) × bm25_score + semantic_weight × semantic_score
```

Default: `semantic_weight=0.6` (semantic slightly dominant)

## Performance Considerations

### Embedding Cache
Embeddings are cached in `.embedding_cache/` to avoid re-computing. Large document sets benefit significantly from this.

### Response Cache
Recent query responses are cached in memory. Set `stream=True` for fastest first responses.

### Model Selection
- **Fast:** claude-3-5-haiku-20241022
- **Balanced:** claude-3-5-sonnet-20241022 (default)
- **Quality:** claude-3-opus-20250219

## Testing

```bash
python -m pytest test_rag.py -v
```

Or run directly:
```bash
python test_rag.py
```

**Test coverage:**
- Semantic chunking logic
- Retrieval scoring
- Caching mechanisms
- End-to-end pipeline
- Edge cases

## Configuration Export

Export pipeline settings for reproducibility:

```python
rag.export_config("rag_config.json")
```

Sample output:
```json
{
  "model": "claude-3-5-sonnet-20241022",
  "chunker": {
    "target_chunk_size": 512,
    "overlap": 128
  },
  "retriever": {
    "use_semantic": true,
    "semantic_weight": 0.6
  }
}
```

## Example Usage

See `example_usage.py` for a complete working example:

```bash
python example_usage.py
```

This example:
1. Loads 3 sample documents
2. Chunks them semantically
3. Builds retrieval indices
4. Runs 4 example queries with streaming
5. Exports configuration

## Common Issues & Solutions

### Issue: Slow first query
**Solution:** Embeddings are computed on first query. Use `index()` to pre-compute.

### Issue: Low retrieval quality
**Solution:** Tune `semantic_weight` (higher = more semantic, lower = more keyword-based) or increase `top_k`.

### Issue: Out of memory with large documents
**Solution:** Process documents in batches or split into smaller chunks.

## Future Enhancements

- [ ] Multi-modal embedding (images + text)
- [ ] Retrieval evaluation metrics (NDCG, MRR)
- [ ] Async processing for large collections
- [ ] Database backends (PostgreSQL, Chroma)
- [ ] Fine-tuned chunking via active learning
- [ ] Document versioning and updates

## License

MIT

## Version History

### v0.1.0 (2026-03-15)
- Initial release
- Semantic chunking with overlap
- Hybrid BM25 + semantic retrieval
- Embedding and response caching
- Streaming generation
- Configuration export
