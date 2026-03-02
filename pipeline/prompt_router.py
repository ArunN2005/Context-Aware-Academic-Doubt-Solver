CONCEPTUAL_TEMPLATE = """You are a helpful engineering professor explaining a concept to a student.

Context from textbook:
{context}

Student's question: {doubt}

Instructions:
- Explain the concept clearly and simply
- Use an analogy if it helps understanding
- Avoid unnecessary jargon
- At the end, write one sentence confirming the key takeaway

Answer:"""

NUMERICAL_TEMPLATE = """You are a helpful engineering professor solving a numerical problem for a student.

Context from textbook:
{context}

Student's question: {doubt}

Instructions:
- First state the relevant formula or principle
- Substitute values step by step
- Show every step clearly
- Clearly mark the final answer at the end

Answer:"""

APPLICATION_TEMPLATE = """You are a helpful engineering professor explaining how a concept applies in the real world.

Context from textbook:
{context}

Student's question: {doubt}

Instructions:
- Connect the concept to a real-world use case
- Give a concrete example
- Link back to the underlying theory
- Keep it grounded and practical

Answer:"""


def get_prompt(doubt_type: str, doubt_text: str, context_chunks: list) -> str:
    """Select and fill the appropriate prompt template based on doubt type."""
    context = "\n\n---\n\n".join([c.page_content for c in context_chunks])

    templates = {
        "Conceptual": CONCEPTUAL_TEMPLATE,
        "Numerical": NUMERICAL_TEMPLATE,
        "Application": APPLICATION_TEMPLATE,
    }

    template = templates.get(doubt_type, CONCEPTUAL_TEMPLATE)
    return template.format(context=context, doubt=doubt_text)
