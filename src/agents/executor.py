"""
Execution Agent
Calls Groq LLM with primary model (llama-3.1-8b-instant),
falls back to llama-3.3-70b-versatile on errors, handles deprecation gracefully.
"""
import time
from typing import Dict, Any, Tuple
import os
from langchain_groq import ChatGroq
from src.config import GROQ_API_KEY, PRIMARY_MODEL, FALLBACK_MODEL

# Models offered in the UI
AVAILABLE_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "llama3-70b-8192",
    "llama3-8b-8192",
    "mixtral-8x7b-32768",
    "gemma2-9b-it",
]


class ExecutorAgent:
    """Executes prompts against Groq LLM models with automatic fallback."""

    def __init__(self):
        pass

    def _get_llm(self, model_name: str, temperature: float = 0.2) -> ChatGroq:
        key = os.getenv("GROQ_API_KEY")
        return ChatGroq(
            model_name=model_name,
            groq_api_key=key,
            temperature=temperature,
        )

    def execute_prompt(
        self,
        prompt: str,
        input_data: str = "",
        model_name: str = None,
    ) -> Tuple[str, float, Dict[str, Any]]:
        """
        Execute a prompt and return (response, execution_time, token_usage).
        Falls back to FALLBACK_MODEL if primary fails.
        """
        if not os.getenv("GROQ_API_KEY"):
            return "(Execution skipped — GROQ_API_KEY not set)", 0.0, {}

        model = model_name or PRIMARY_MODEL
        full_prompt = self._build_full_prompt(prompt, input_data)

        # Try primary model, fall back if needed
        for attempt_model in [model, PRIMARY_MODEL, FALLBACK_MODEL]:
            start = time.time()
            try:
                llm = self._get_llm(attempt_model)
                result = llm.invoke(full_prompt)
                elapsed = time.time() - start
                token_usage = self._extract_token_usage(result)
                return result.content, elapsed, token_usage
            except Exception as e:
                err_str = str(e)
                elapsed = time.time() - start
                # If it's the last attempt, return error
                if attempt_model == FALLBACK_MODEL:
                    return f"(Execution Error [{attempt_model}]: {err_str})", elapsed, {}
                # Log and try next model
                print(f"[ExecutorAgent] Model {attempt_model} failed: {err_str}. Trying fallback…")

        return "(All model attempts failed)", 0.0, {}

    def _build_full_prompt(self, prompt: str, input_data: str) -> str:
        """Combine prompt with input data if the template lacks a placeholder."""
        if input_data and "{input_data}" not in prompt and "{retrieved_reviews}" not in prompt:
            return f"{prompt}\n\nAdditional Context:\n{input_data}"
        return prompt

    @staticmethod
    def _extract_token_usage(result) -> Dict[str, Any]:
        """Safely extract token usage from LLM response metadata."""
        try:
            usage = result.response_metadata.get("token_usage", {})
            return {
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
                "total_cost": 0.0,   # Groq is currently free
            }
        except Exception:
            return {}
