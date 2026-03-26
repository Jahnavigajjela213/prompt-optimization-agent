"""
Evaluation Agent
Scores outputs using: Relevance (40%), Completeness (30%), Clarity (20%), Structure (10%)
Also computes a confidence score.
"""
import json
import re
import os
from langchain_groq import ChatGroq
from src.config import GROQ_API_KEY, PRIMARY_MODEL, FALLBACK_MODEL
from src.graph.state import EvaluationResult

EVAL_SYSTEM_PROMPT = """You are an expert AI output evaluator specializing in product review analysis.
You MUST respond with a valid JSON object only — no markdown, no explanation, just JSON.

Score the following LLM response on these criteria (scale 1.0 to 10.0):
- relevance: Does the response address the product query? (Weight: 40%)
- completeness: Does it cover Summary, Pros, Cons, and Final Verdict? (Weight: 30%)
- clarity: Is the output clear, concise, and readable? (Weight: 20%)
- structure: Does it use bullet points and follow the required format? (Weight: 10%)

Compute:
  score = (relevance*0.4) + (completeness*0.3) + (clarity*0.2) + (structure*0.1)
  confidence = a float between 0.0 and 1.0 — how confident you are in your evaluation

Respond ONLY with this JSON:
{
  "relevance": <float>,
  "completeness": <float>,
  "clarity": <float>,
  "structure": <float>,
  "score": <float>,
  "confidence": <float>,
  "reasoning": "<string — brief explanation of scores>"
}"""

EVAL_USER_TEMPLATE = """Product Query: {task}

Prompt Used:
{prompt}

Retrieved Reviews:
{input_data}

LLM Response:
{response}"""


class EvaluatorAgent:
    """Evaluates LLM responses with structured scoring and confidence."""

    def __init__(self):
        self.llm = self._init_llm()

    def _init_llm(self):
        # We'll initialize LLM on-demand to ensure we use the latest environment variables
        return None

    def evaluate(
        self, task: str, prompt: str, response: str, input_data: str = ""
    ) -> EvaluationResult:
        key = os.getenv("GROQ_API_KEY")
        if not key:
            return self._default_result("No API key configured in environment.")

        # Re-initialize LLM if key is available but self.llm is not
        if not self.llm:
            for model in [PRIMARY_MODEL, FALLBACK_MODEL]:
                try:
                    self.llm = ChatGroq(model_name=model, groq_api_key=key, temperature=0.0)
                    break
                except Exception:
                    continue

        if not self.llm:
            return self._default_result("Failed to initialize LLM with provided API key.")

        user_msg = EVAL_USER_TEMPLATE.format(
            task=task,
            prompt=prompt[:800],          # Truncate long prompts for eval call
            input_data=input_data[:1000],
            response=response[:2000],
        )

        try:
            messages = [
                {"role": "system", "content": EVAL_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ]
            result = self.llm.invoke(messages)
            return self._parse_result(result.content)
        except Exception as e:
            return self._default_result(f"Evaluation failed: {e}")

    def _parse_result(self, content: str) -> EvaluationResult:
        """Parse JSON from LLM response, with fallback to regex extraction."""
        try:
            # Strip markdown code fences if present
            cleaned = re.sub(r"```(?:json)?", "", content).strip().rstrip("`").strip()
            data = json.loads(cleaned)
            # Recalculate weighted score to ensure correctness
            r = float(data.get("relevance", 5.0))
            c = float(data.get("completeness", 5.0))
            cl = float(data.get("clarity", 5.0))
            st = float(data.get("structure", 5.0))
            weighted = round(r * 0.4 + c * 0.3 + cl * 0.2 + st * 0.1, 2)
            return EvaluationResult(
                relevance=r,
                completeness=c,
                clarity=cl,
                structure=st,
                score=weighted,
                confidence=float(data.get("confidence", 0.8)),
                reasoning=data.get("reasoning", ""),
            )
        except Exception:
            return self._default_result(f"Could not parse evaluation JSON: {content[:200]}")

    @staticmethod
    def _default_result(reason: str) -> EvaluationResult:
        return EvaluationResult(
            score=5.0,
            relevance=5.0,
            completeness=5.0,
            clarity=5.0,
            structure=5.0,
            confidence=0.5,
            reasoning=reason,
        )
