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


def generate_answer(prompt: str) -> str:
    """Two-stage chain-of-thought generation: reasoning then final answer."""
    try:
        # Stage 1 - Reasoning
        def _call_reasoning():
            return client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=(
                        "You are an expert engineering educator. Reason through what "
                        "information in the context is most relevant to the student's "
                        "question. Think step by step. Do not write the final answer yet."
                    ),
                    max_output_tokens=4096,
                    temperature=0.3,
                ),
            )

        reasoning_response = _call_with_retry(_call_reasoning)
        reasoning = reasoning_response.text.strip()

        # Stage 2 - Final Answer
        def _call_answer():
            return client.models.generate_content(
                model="gemini-2.5-flash",
                contents=f"Reasoning:\n{reasoning}\n\nNow write the final answer for the student:",
                config=types.GenerateContentConfig(
                    system_instruction=(
                        "You are an expert engineering educator. Based on the reasoning "
                        "provided, write a clear well-structured final answer for the student."
                    ),
                    max_output_tokens=4096,
                    temperature=0.3,
                ),
            )

        answer_response = _call_with_retry(_call_answer)
        final_answer = answer_response.text.strip()

        return final_answer
    except Exception as e:
        return f"Error generating answer: {str(e)}"
