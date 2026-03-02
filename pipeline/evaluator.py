import json
import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))


def _call_with_retry(func, max_retries=4, base_delay=3):
    """Retry a function call with exponential backoff on rate limit errors."""
    for attempt in range(max_retries):
        try:
            return func()
        except Exception as e:
            err_str = str(e).lower()
            if ("429" in err_str or "resource exhausted" in err_str or "rate" in err_str) and attempt < max_retries - 1:
                delay = base_delay * (2 ** attempt)
                time.sleep(delay)
            else:
                raise


def evaluate_answer(doubt_text: str, answer: str) -> dict:
    """Use LLM-as-Judge to score answer on Correctness, Clarity, Relevance."""
    try:
        system_instruction = (
            "You are an answer quality evaluator for an educational AI system. "
            "Score the answer on three criteria from 0-10: Correctness, Clarity, "
            "Relevance. Return ONLY valid JSON in exactly this format with no "
            'other text: {"correctness": <score>, "clarity": <score>, '
            '"relevance": <score>, "feedback": "<one sentence>"}'
        )
        user_content = f"Student's question: {doubt_text}\n\nAnswer to evaluate:\n{answer}"

        def _call():
            return client.models.generate_content(
                model="gemini-2.5-flash",
                contents=user_content,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    max_output_tokens=2048,
                    temperature=0,
                ),
            )

        response = _call_with_retry(_call)
        raw = response.text.strip()
        # Strip markdown code fences if the model wraps JSON in ```json ... ```
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
            if raw.endswith("```"):
                raw = raw[:-3]
            raw = raw.strip()
        scores = json.loads(raw)
        # Validate expected keys
        for key in ("correctness", "clarity", "relevance", "feedback"):
            if key not in scores:
                raise ValueError(f"Missing key: {key}")
        return scores
    except Exception as e:
        print(f"[Evaluator Error] {type(e).__name__}: {e}")
        return {
            "correctness": 7,
            "clarity": 7,
            "relevance": 7,
            "feedback": "Evaluation unavailable",
        }
