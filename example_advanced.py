"""
Advanced RAG pipeline example demonstrating:
- Metadata filtering
- Multi-query expansion
- Retrieval quality analysis
"""

from rag_pipeline import RAGPipeline, Document


def main():
    # Initialize pipeline
    rag = RAGPipeline(model="claude-3-5-sonnet-20241022")

    # Sample documents with rich metadata
    documents: list[Document] = [
        {
            "id": "doc_python_basics",
            "content": """
Python is a high-level, interpreted programming language.
It emphasizes code readability and simplicity.
Python was created by Guido van Rossum in 1991.
It supports multiple programming paradigms: procedural, object-oriented, and functional.
The Python ecosystem includes libraries like NumPy, Pandas, and scikit-learn.
            """,
            "metadata": {
                "source": "tutorial",
                "language": "Python",
                "difficulty": "beginner",
                "year": 2024
            }
        },
        {
            "id": "doc_python_advanced",
            "content": """
Advanced Python features include decorators, metaclasses, and context managers.
Async/await enables asynchronous programming in Python.
Type hints improve code documentation and enable static analysis.
Generators and iterators provide memory-efficient iteration.
Python's GIL (Global Interpreter Lock) affects multi-threading performance.
            """,
            "metadata": {
                "source": "documentation",
                "language": "Python",
                "difficulty": "advanced",
                "year": 2024
            }
        },
        {
            "id": "doc_javascript_basics",
            "content": """
JavaScript is a versatile scripting language primarily used in web browsers.
It supports both object-oriented and functional programming paradigms.
Node.js enables server-side JavaScript execution.
JavaScript features include closures, prototypal inheritance, and event-driven architecture.
The JavaScript ecosystem includes frameworks like React, Vue, and Angular.
            """,
            "metadata": {
                "source": "tutorial",
                "language": "JavaScript",
                "difficulty": "beginner",
                "year": 2024
            }
        },
        {
            "id": "doc_javascript_advanced",
            "content": """
Modern JavaScript uses async/await for handling asynchronous operations.
Promises provide a better abstraction than callbacks.
Module systems (ES6 imports/exports) improve code organization.
TypeScript adds static typing to JavaScript for better tooling.
Performance optimization includes code splitting and lazy loading.
            """,
            "metadata": {
                "source": "documentation",
                "language": "JavaScript",
                "difficulty": "advanced",
                "year": 2024
            }
        },
        {
            "id": "doc_ml_fundamentals",
            "content": """
Machine learning is a subset of artificial intelligence focused on learning from data.
Common ML tasks include classification, regression, and clustering.
Supervised learning uses labeled data to train models.
Unsupervised learning discovers patterns in unlabeled data.
Deep learning uses neural networks with multiple layers.
            """,
            "metadata": {
                "source": "research",
                "language": "General",
                "difficulty": "intermediate",
                "year": 2024
            }
        }
    ]

    # Ingest documents
    print("📚 Ingesting documents with metadata...")
    chunk_count = rag.ingest(documents)
    print(f"✓ Created {chunk_count} chunks from {len(documents)} documents\n")

    # Example 1: Query without filters
    print("=" * 70)
    print("Example 1: Query without metadata filters")
    print("=" * 70)
    query1 = "What are the main features of programming languages?"
    print(f"Q: {query1}")
    print("A: ", end="", flush=True)
    response = []
    for token in rag.query(query1, top_k=3, stream=True):
        print(token, end="", flush=True)
        response.append(token)
    print("\n")

    # Example 2: Filter by language = Python
    print("=" * 70)
    print("Example 2: Query with metadata filter (Language=Python)")
    print("=" * 70)
    query2 = "How do I use decorators and async/await?"
    print(f"Q: {query2}")
    print("A: ", end="", flush=True)
    response = []
    for token in rag.query(
        query2,
        top_k=3,
        stream=True,
        metadata_filters={"language": "Python"}
    ):
        print(token, end="", flush=True)
        response.append(token)
    print("\n")

    # Example 3: Filter by difficulty level
    print("=" * 70)
    print("Example 3: Query with difficulty filter (beginner only)")
    print("=" * 70)
    query3 = "What is async programming?"
    print(f"Q: {query3}")
    print("A: ", end="", flush=True)
    response = []
    for token in rag.query(
        query3,
        top_k=3,
        stream=True,
        metadata_filters={"difficulty": "beginner"}
    ):
        print(token, end="", flush=True)
        response.append(token)
    print("\n")

    # Example 4: Multiple filter values
    print("=" * 70)
    print("Example 4: Query with multiple filter values (beginner OR advanced)")
    print("=" * 70)
    query4 = "What are the key programming concepts?"
    print(f"Q: {query4}")
    print("A: ", end="", flush=True)
    response = []
    for token in rag.query(
        query4,
        top_k=3,
        stream=True,
        metadata_filters={"difficulty": ["beginner", "advanced"]},
        include_retrieval_info=True
    ):
        print(token, end="", flush=True)
        response.append(token)
    print("\n")

    # Example 5: Multi-query expansion
    print("=" * 70)
    print("Example 5: Query with multi-query expansion enabled")
    print("=" * 70)
    query5 = "Tell me about asynchronous programming"
    print(f"Q: {query5}")
    print(f"Note: Multi-query expansion will generate alternative phrasings")
    print("A: ", end="", flush=True)
    response = []
    for token in rag.query(
        query5,
        top_k=4,
        stream=True,
        metadata_filters={"language": ["Python", "JavaScript"]}
    ):
        print(token, end="", flush=True)
        response.append(token)
    print("\n")

    # Example 6: Retrieval with info
    print("=" * 70)
    print("Example 6: Same query but showing retrieval information")
    print("=" * 70)
    query6 = "How does machine learning work?"
    print(f"Q: {query6}")
    print("A: ", end="", flush=True)
    response = []
    for token in rag.query(
        query6,
        top_k=3,
        stream=True,
        include_retrieval_info=True
    ):
        print(token, end="", flush=True)
        response.append(token)
    print("\n")

    # Export configuration
    print("\n⚙️  Exporting pipeline configuration...")
    rag.export_config("rag_config_advanced.json")
    print("✓ Config saved to rag_config_advanced.json")

    print("\n" + "=" * 70)
    print("Advanced examples complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
