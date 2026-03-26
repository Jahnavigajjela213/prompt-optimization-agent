"""
Prompt Generator Agent
Implements all 7 mandatory prompt engineering techniques:
  1. Role Prompting
  2. Structured Prompting (Summary, Pros, Cons, Verdict)
  3. Constraint-based Prompting
  4. Few-shot Prompting (2-3 examples)
  5. Chain-of-Thought Reasoning
  6. Prompt Comparison (3 variations)
  7. Iterative Prompt Refinement (handled by OptimizerAgent)
"""
import os
from typing import List
from langchain_groq import ChatGroq
from src.config import GROQ_API_KEY, PRIMARY_MODEL, FALLBACK_MODEL
from src.graph.state import AgentState

# ── Advanced Combined Prompt Template (as specified in requirements) ──────────
ADVANCED_COMBINED_TEMPLATE = """You are an expert product analyst.

Think step-by-step and follow this reasoning process:
Step 1: Identify key features mentioned in reviews
Step 2: Extract pros (positive aspects)
Step 3: Extract cons (negative aspects)
Step 4: Analyze overall sentiment
Step 5: Decide if the product is worth buying with justification

Here are examples (Few-shot):

Review: 'Battery life is excellent but price is high'
Pros: Long battery life
Cons: Expensive

Review: 'Very lightweight and comfortable to use'
Pros: Lightweight, comfortable
Cons: None

Review: 'Great camera quality but heating issues after long use'
Pros: Excellent camera
Cons: Overheating during extended use

Now analyze the following reviews:
{retrieved_reviews}

STRICT OUTPUT FORMAT:

Summary:
(Brief overview of product performance)

Pros:
* Point 1
* Point 2

Cons:
* Point 1
* Point 2

Final Verdict:
(Clearly state if the product is worth buying and why, based on reasoning)

Constraints:
* Keep response concise
* Use bullet points
* Do not include irrelevant information"""

# ── Prompt Variation Templates ─────────────────────────────────────────────────
ROLE_PROMPTING_TEMPLATE = """You are a senior product analyst with 15 years of experience reviewing consumer electronics and appliances.
Your expertise is in extracting actionable insights from customer feedback.

Task: {task}

Analyze these product reviews from the perspective of an expert and provide a professional recommendation:
{retrieved_reviews}

Provide:
- A concise product summary
- Top 3 pros (backed by multiple reviewer mentions)
- Top 3 cons (backed by multiple reviewer mentions)
- A clear buying recommendation

Use professional language and be objective."""

CHAIN_OF_THOUGHT_TEMPLATE = """You are a product review analyst. Think step-by-step before giving your final answer.

Task: {task}

Product Reviews:
{retrieved_reviews}

Follow this chain of reasoning:
<reasoning>
Step 1 — Feature Identification: List all key product features mentioned across reviews.
Step 2 — Sentiment Per Feature: For each feature, note if reviewers feel positive, negative, or neutral.
Step 3 — Pros Extraction: Identify advantages that multiple reviewers agree on.
Step 4 — Cons Extraction: Identify drawbacks and complaints that appear repeatedly.
Step 5 — Verdict Formation: Based on steps 1-4, form a balanced buying recommendation.
</reasoning>

STRUCTURED OUTPUT:

Summary:
(One paragraph overview based on your step-by-step reasoning)

Pros:
* (Point 1 — cite reasoning step)
* (Point 2 — cite reasoning step)
* (Point 3 — cite reasoning step)

Cons:
* (Point 1 — cite reasoning step)
* (Point 2 — cite reasoning step)

Final Verdict:
(State clearly: RECOMMENDED / NOT RECOMMENDED / CONDITIONALLY RECOMMENDED with 2-sentence justification)"""

CONSTRAINT_FEWSHOT_TEMPLATE = """You are an expert product analyst. Your output must be strictly formatted.

CONSTRAINTS:
- Maximum 150 words total
- Use bullet points only (no paragraphs except Final Verdict)
- Do not speculate beyond what reviews state
- Final Verdict must be one sentence

FEW-SHOT EXAMPLES:

Example 1:
Reviews: "Battery lasts 2 days. Charges fast. A bit heavy."
Summary: Good battery device, slightly heavy.
Pros: * 2-day battery * Fast charging
Cons: * Heavier than expected
Final Verdict: Recommended for users who prioritize battery life over portability.

Example 2:
Reviews: "Display is stunning. Software buggy at launch. Company fixed it quickly."
Summary: Excellent display with initial software issues now resolved.
Pros: * Stunning display * Responsive support
Cons: * Buggy at launch
Final Verdict: Recommended now that software issues are patched.

Now analyze:
Task: {task}
Reviews:
{retrieved_reviews}

Summary:
Pros:
Cons:
Final Verdict:"""


class PromptGenerator:
    """Generates multiple prompt variations using advanced prompt engineering techniques."""

    TECHNIQUES = [
        "Advanced Combined (Role + Few-shot + CoT + Constraints + Structured)",
        "Role Prompting + Structured Output",
        "Chain-of-Thought Reasoning",
        "Constraint-based + Few-shot Prompting",
    ]

    def __init__(self):
        self.llm = self._init_llm()

    def _init_llm(self):
        key = os.getenv("GROQ_API_KEY")
        if not key:
            return None
        try:
            return ChatGroq(model_name=PRIMARY_MODEL, groq_api_key=key, temperature=0.7)
        except Exception:
            try:
                return ChatGroq(model_name=FALLBACK_MODEL, groq_api_key=key, temperature=0.7)
            except Exception:
                return None

    def _fill_template(self, template: str, task: str, reviews_context: str) -> str:
        return template.replace("{task}", task).replace("{retrieved_reviews}", reviews_context)

    def generate(self, state: AgentState) -> List[str]:
        """Generate 4 prompt variations using different techniques."""
        task = state.get("task", "")
        reviews_context = ""
        if state.get("retrieved_reviews"):
            lines = [f"{i+1}. {r}" for i, r in enumerate(state["retrieved_reviews"])]
            reviews_context = "Relevant Product Reviews:\n" + "\n".join(lines)
        else:
            reviews_context = state.get("input_data", "No reviews available.")

        # Build the 4 prompt variations
        variations = [
            self._fill_template(ADVANCED_COMBINED_TEMPLATE, task, reviews_context),
            self._fill_template(ROLE_PROMPTING_TEMPLATE, task, reviews_context),
            self._fill_template(CHAIN_OF_THOUGHT_TEMPLATE, task, reviews_context),
            self._fill_template(CONSTRAINT_FEWSHOT_TEMPLATE, task, reviews_context),
        ]
        return variations

    def get_technique_labels(self) -> List[str]:
        return self.TECHNIQUES
