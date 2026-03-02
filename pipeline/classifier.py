import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))


def _call_with_retry(func, max_retries=3, base_delay=2):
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


def classify_doubt(doubt_text: str) -> str:
    """Classify a student doubt into Conceptual, Numerical, or Application."""
    try:
        def _call():
            return client.models.generate_content(
                model="gemini-2.0-flash-lite",
                contents=doubt_text,
                config=types.GenerateContentConfig(
                    system_instruction=(
                        "You are a classifier. Given a student's engineering doubt, "
                        "classify it into exactly one of these three categories: "
                        "Conceptual, Numerical, Application. Return only the single "
                        "word label, nothing else."
                    ),
                    max_output_tokens=10,
                    temperature=0,
                ),
            )

        response = _call_with_retry(_call)
        label = response.text.strip()
        if label in ("Conceptual", "Numerical", "Application"):
            return label
        return "Conceptual"
    except Exception:
        return "Conceptual"
