def rerank_chunks(chunks: list, doubt_type: str) -> list:
    """Rerank retrieved chunks based on doubt-type keyword alignment."""
    conceptual_keywords = [
        "definition", "concept", "explain", "meaning", "what is",
        "theory", "principle", "understand", "describe", "overview",
    ]
    numerical_keywords = [
        "formula", "calculate", "equation", "derive", "proof",
        "value", "substitute", "compute", "solve", "numerical",
        "find the", "determine",
    ]
    application_keywords = [
        "application", "example", "real world", "used in", "use case",
        "implement", "applied", "practical", "scenario", "industry",
    ]

    for chunk in chunks:
        text = chunk.page_content.lower()
        score = 1.0
        if doubt_type == "Conceptual":
            score += sum(1 for kw in conceptual_keywords if kw in text) * 0.1
        if doubt_type == "Numerical":
            score += sum(1 for kw in numerical_keywords if kw in text) * 0.1
        if doubt_type == "Application":
            score += sum(1 for kw in application_keywords if kw in text) * 0.1
        chunk.metadata["rerank_score"] = score

    return sorted(chunks, key=lambda c: c.metadata["rerank_score"], reverse=True)
