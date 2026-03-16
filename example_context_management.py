"""
Example: Context Window Management in RAG Pipeline

Demonstrates:
1. Token counting and cost estimation
2. Adaptive context fitting (auto-excluding chunks that exceed limits)
3. Real-time context info reporting
4. Cost tracking across multiple queries
"""

import json
from rag_pipeline import RAGPipeline, Document, ContextWindowManager


def example_context_aware_rag():
    """Example: Build RAG system with context management"""
    
    print("=" * 70)
    print("RAG Pipeline v0.3.0: Context Window Management")
    print("=" * 70)
    print()

    # Initialize pipeline with context management enabled
    rag = RAGPipeline(model="claude-3-5-haiku-20241022", manage_context=True)
    context_mgr = rag.context_manager

    print(f"Model: {rag.model}")
    print(f"Context Limit: {context_mgr.max_context_tokens} tokens")
    print(f"Model Token Limit: {context_mgr.model_limit} tokens")
    print()

    # Sample documents (simulating a knowledge base)
    documents = [
        {
            "id": "python_basics",
            "content": """Python is a high-level, interpreted programming language.
Created by Guido van Rossum and released in 1991.
Python emphasizes code readability and simplicity.
It supports multiple programming paradigms including object-oriented, functional, and procedural styles.
Python has a comprehensive standard library often described as batteries included.
The language syntax allows programmers to express concepts in fewer lines of code than would be possible in other languages.
Python is widely used in data science, machine learning, web development, and automation.
Popular frameworks include Django, Flask, NumPy, Pandas, and TensorFlow.
The Python Package Index (PyPI) hosts over 400,000 packages.
Python 3 is the current version, with Python 2 reaching end-of-life in 2020.""",
            "metadata": {"category": "programming", "language": "Python"}
        },
        {
            "id": "ml_basics",
            "content": """Machine Learning is a subset of artificial intelligence.
It enables systems to learn and improve from experience without being explicitly programmed.
Common ML algorithms include linear regression, decision trees, neural networks, and clustering.
Supervised learning uses labeled training data to make predictions.
Unsupervised learning finds patterns in unlabeled data.
Reinforcement learning trains agents through reward and penalty signals.
Key concepts include overfitting, underfitting, cross-validation, and regularization.
Popular ML libraries: scikit-learn, TensorFlow, PyTorch, and XGBoost.
Deep learning uses neural networks with multiple hidden layers.
Transfer learning leverages pre-trained models for new tasks.""",
            "metadata": {"category": "AI", "language": "ML"}
        },
        {
            "id": "web_dev",
            "content": """Web development involves creating websites and web applications.
Front-end development deals with user interfaces and user experience (HTML, CSS, JavaScript).
Back-end development handles server logic, databases, and APIs (Python, Node.js, Java, etc.).
Full-stack developers work on both front-end and back-end.
REST APIs use HTTP methods (GET, POST, PUT, DELETE) for client-server communication.
Databases store and retrieve application data (SQL: PostgreSQL, MySQL; NoSQL: MongoDB, Redis).
Web frameworks: Django, Flask (Python), Express (Node.js), Spring (Java), Laravel (PHP).
Security is critical: HTTPS, authentication, authorization, input validation, SQL injection prevention.
Performance optimization: caching, CDN, database indexing, code minification.
Deployment platforms: AWS, Google Cloud, Heroku, DigitalOcean, Vercel.""",
            "metadata": {"category": "web", "language": "full-stack"}
        },
    ]

    print("📚 Ingesting documents...")
    total_chunks = rag.ingest(documents)
    print(f"✓ Ingested {len(documents)} documents → {total_chunks} chunks")
    print()

    # Example queries with context tracking
    queries = [
        "What is Python used for?",
        "Explain machine learning paradigms",
        "How do web APIs work?",
    ]

    print("=" * 70)
    print("📊 RUNNING QUERIES WITH CONTEXT MANAGEMENT")
    print("=" * 70)
    print()

    total_cost = 0.0

    for i, query in enumerate(queries, 1):
        print(f"\n[Query {i}] {query}")
        print("-" * 70)

        # Generate response with context tracking
        print("Response: ", end="", flush=True)
        
        context_info_received = False
        full_response = ""

        for chunk in rag.query(
            query,
            top_k=5,
            stream=True,
            include_retrieval_info=False,
            check_context=True,
            return_context_info=True  # Get context metadata
        ):
            # First chunk might be JSON context info
            if not context_info_received and chunk.strip().startswith('{'):
                try:
                    context_info = json.loads(chunk.rstrip('\n'))
                    if context_info.get("type") == "context_info":
                        print(f"\n[Context Info] {context_info['chunks_used']} chunks, "
                              f"{context_info['total_tokens']} total tokens")
                        if context_info['warning']:
                            print(f"⚠️  {context_info['warning']}")
                        
                        cost = context_info['estimated_cost']['total_cost']
                        total_cost += cost
                        print(f"💰 Est. cost: ${cost:.6f}")
                        
                        context_info_received = True
                        print("Response: ", end="", flush=True)
                        continue
                except (json.JSONDecodeError, ValueError):
                    pass

            # Regular response text
            print(chunk, end="", flush=True)
            full_response += chunk

        print("\n")

    print()
    print("=" * 70)
    print(f"📈 SESSION SUMMARY")
    print("=" * 70)
    print(f"Total Queries: {len(queries)}")
    print(f"Estimated Total Cost: ${total_cost:.6f}")
    print()


def example_cost_estimation():
    """Example: Cost estimation and token counting"""
    
    print("\n" + "=" * 70)
    print("💰 COST ESTIMATION EXAMPLE")
    print("=" * 70)
    print()

    # Different models for cost comparison
    models = [
        "claude-3-5-haiku-20241022",
        "claude-3-5-sonnet-20241022",
    ]

    sample_context = """
    Machine learning is revolutionizing how we approach data analysis.
    Deep learning networks can learn hierarchical representations of data.
    Transformers have become the dominant architecture for NLP tasks.
    """ * 50  # Simulate larger context

    for model in models:
        mgr = ContextWindowManager(model=model)
        input_tokens = mgr.estimate_tokens(sample_context)
        output_tokens = 500  # Expected output
        cost = mgr.estimate_cost(input_tokens, output_tokens)

        print(f"Model: {model}")
        print(f"  Input tokens: {input_tokens}")
        print(f"  Output tokens: {output_tokens}")
        print(f"  Input cost: ${cost['input_cost']:.6f}")
        print(f"  Output cost: ${cost['output_cost']:.6f}")
        print(f"  Total cost: ${cost['total_cost']:.6f}")
        print()


if __name__ == "__main__":
    # Run RAG example
    example_context_aware_rag()

    # Show cost estimation comparison
    example_cost_estimation()
