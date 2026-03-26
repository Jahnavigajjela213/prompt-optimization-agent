"""
Optimizer Agent
Selects the best prompt based on evaluation scores and iteratively
refines it via prompt feedback — Technique #7: Iterative Prompt Refinement.
"""
from typing import List, Optional
import os
from langchain_groq import ChatGroq
from src.config import GROQ_API_KEY, PRIMARY_MODEL, FALLBACK_MODEL
from src.graph.state import PromptExperiment

OPTIMIZE_SYSTEM = """You are an expert prompt engineer specializing in product review analysis.
Your job is to rewrite a prompt to address weaknesses identified in the evaluation feedback.
Return ONLY the improved prompt text — no explanation, no markdown, just the prompt."""

OPTIMIZE_USER_TEMPLATE = """Task: {task}

PREVIOUS PROMPT (score {score}/10.0):
{prompt}

EVALUATION FEEDBACK:
{reasoning}

SCORE BREAKDOWN:
- Relevance ({relevance}/10): {rel_note}
- Completeness ({completeness}/10): {comp_note}
- Clarity ({clarity}/10): {clarity_note}
- Structure ({structure}/10): {struct_note}

Write ONE improved prompt that:
1. Addresses the specific weaknesses above
2. Maintains all valid prompt engineering techniques (role, few-shot, CoT, constraints)
3. Ensures the output will have clear Summary, Pros, Cons, Final Verdict sections
4. Uses strict bullet-point formatting constraints"""

def _score_note(score: float) -> str:
    if score >= 8: return "Good — maintain this."
    if score >= 6: return "Adequate — can be improved."
    return "Weak — must be significantly improved."


class OptimizerAgent:
    """Iteratively refines prompts based on evaluation feedback (Technique #7)."""

    def __init__(self):
        self.llm = self._init_llm()

    def _init_llm(self):
        # Initialized on-demand
        return None

    def select_best(self, experiments: List[PromptExperiment]) -> Optional[PromptExperiment]:
        """Select the experiment with the highest score."""
        if not experiments:
            return None
        return max(experiments, key=lambda x: x.score)

    def optimize(self, task: str, best_experiment: PromptExperiment) -> str:
        """Generate a refined prompt based on evaluation feedback."""
        key = os.getenv("GROQ_API_KEY")
        if not key:
            return best_experiment.prompt

        # Re-initialize LLM if key is available but self.llm is not
        if not self.llm:
            for model in [PRIMARY_MODEL, FALLBACK_MODEL]:
                try:
                    self.llm = ChatGroq(model_name=model, groq_api_key=key, temperature=0.5)
                    break
                except Exception:
                    continue

        if not self.llm:
            return best_experiment.prompt

        metrics = best_experiment.metrics
        user_msg = OPTIMIZE_USER_TEMPLATE.format(
            task=task,
            score=round(best_experiment.score, 2),
            prompt=best_experiment.prompt,
            reasoning=best_experiment.evaluation_reasoning,
            relevance=round(metrics.get("relevance", 5.0), 1),
            completeness=round(metrics.get("completeness", 5.0), 1),
            clarity_note=_score_note(metrics.get("clarity", 5.0)),
            clarity=round(metrics.get("clarity", 5.0), 1),
            structure=round(metrics.get("structure", 5.0), 1),
            rel_note=_score_note(metrics.get("relevance", 5.0)),
            comp_note=_score_note(metrics.get("completeness", 5.0)),
            struct_note=_score_note(metrics.get("structure", 5.0)),
        )

        try:
            messages = [
                {"role": "system", "content": OPTIMIZE_SYSTEM},
                {"role": "user", "content": user_msg},
            ]
            result = self.llm.invoke(messages)
            return result.content.strip()
        except Exception as e:
            print(f"[OptimizerAgent] Optimization failed: {e}")
            return best_experiment.prompt
