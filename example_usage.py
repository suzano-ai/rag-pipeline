"""
Example usage of the RAG pipeline with a realistic document set.
"""

from rag_pipeline import RAGPipeline, Document


def main():
    # Initialize pipeline
    rag = RAGPipeline(model="claude-3-5-sonnet-20241022")

    # Sample documents (could be from files, APIs, databases in production)
    documents: list[Document] = [
        {
            "id": "doc_anthropic",
            "content": """
Anthropic is an AI safety company that develops large language models.
Founded in 2021, Anthropic focuses on creating safe, beneficial AI systems.
The company is known for developing Claude, a large language model trained using
Constitutional AI and RLHF (Reinforcement Learning from Human Feedback).

Anthropic's research focuses on interpretability, alignment, and robustness.
The team includes researchers from leading AI labs and universities.
Key publications include work on scaling laws, chain-of-thought prompting, and
AI safety evaluations.

Claude is available through an API and through Anthropic's web interface.
The model supports long context windows and can process documents, code, and images.
Anthropic emphasizes responsible AI deployment and safety testing.
            """,
            "metadata": {"source": "company_info", "category": "AI"}
        },
        {
            "id": "doc_rag",
            "content": """
Retrieval-Augmented Generation (RAG) is a technique that combines a retrieval system
with a language model to answer questions based on specific documents or knowledge bases.

The RAG pipeline typically consists of several stages:
1. Document ingestion: Loading and preprocessing documents
2. Chunking: Breaking documents into manageable pieces
3. Embedding: Converting chunks to numerical representations
4. Retrieval: Finding relevant chunks for a query
5. Generation: Using a language model to answer based on retrieved chunks

Common challenges in RAG systems include:
- Naive chunking that breaks up related content
- Poor retrieval quality leading to irrelevant contexts
- Hallucination when the model invents information not in the documents
- Computational cost of embedding large document collections
- Context window limitations in language models

Best practices for RAG include:
- Semantic chunking to preserve document structure
- Hybrid retrieval combining lexical and semantic search
- Response caching to improve performance
- Regular evaluation of retrieval quality
- Using metadata to filter and rank results
            """,
            "metadata": {"source": "technical_guide", "category": "ML"}
        },
        {
            "id": "doc_embeddings",
            "content": """
Embeddings are numerical representations of text that capture semantic meaning.
An embedding is typically a vector of 100-3000 dimensions where similar texts
produce similar vectors.

Different embedding models have different strengths:
- Small models (50MB) are fast and cheap but less accurate
- Large models (several GB) are more accurate but slower and more expensive
- Multilingual models support many languages
- Domain-specific models are optimized for technical or specialized text

Popular embedding models include:
- OpenAI's text-embedding-3-small (compact, efficient)
- Google's text-embedding-004 (general purpose, high quality)
- Sentence-transformers all-MiniLM-L6-v2 (open source, lightweight)
- Cohere's embed-v3 (multilingual, high performance)

When choosing an embedding model, consider:
- Dimensionality (impacts storage and computation)
- Inference speed (important for real-time systems)
- Cost (API-based models charge per token)
- Quality on your specific domain
- Licensing and data privacy requirements

Embeddings form the basis of semantic search and similarity-based retrieval.
            """,
            "metadata": {"source": "embeddings_guide", "category": "ML"}
        }
    ]

    # Ingest documents
    print("📚 Ingesting documents...")
    chunk_count = rag.ingest(documents)
    print(f"✓ Created {chunk_count} chunks from {len(documents)} documents\n")

    # Example queries
    queries = [
        "What is Anthropic known for?",
        "Explain RAG and its challenges",
        "How do embeddings work in retrieval systems?",
        "What embedding models are recommended?"
    ]

    print("🔍 Running queries with streaming response:\n")

    for i, query in enumerate(queries, 1):
        print(f"Q{i}: {query}")
        print("A: ", end="", flush=True)

        response_tokens = []
        for token in rag.query(query, top_k=3, stream=True):
            print(token, end="", flush=True)
            response_tokens.append(token)

        print("\n")

    # Export configuration
    print("\n⚙️  Exporting pipeline configuration...")
    rag.export_config()
    print("✓ Config saved to rag_config.json")


if __name__ == "__main__":
    main()
