from typing import List, Dict, Any, TypedDict, Annotated, Optional
import operator
from pydantic import BaseModel, Field


class EvaluationResult(BaseModel):
    """Evaluation result with Relevance(40%), Completeness(30%), Clarity(20%), Structure(10%) scoring."""
    score: float = Field(description="Weighted total score from 1 to 10.")
    relevance: float = Field(description="Relevance score (40% weight): How well the response addresses the product query (1-10).")
    completeness: float = Field(description="Completeness score (30% weight): How thoroughly it covers Summary, Pros, Cons, Verdict (1-10).")
    clarity: float = Field(description="Clarity score (20% weight): How clear, readable, and concise the output is (1-10).")
    structure: float = Field(description="Structure score (10% weight): How well it follows the required bullet-point structured format (1-10).")
    confidence: float = Field(description="Confidence score of the evaluation from 0.0 to 1.0.", default=0.8)
    reasoning: str = Field(description="Detailed critique rationale explaining scoring breakdown.")


class PromptExperiment(BaseModel):
    prompt: str
    response: str = ""
    score: float = 0.0
    metrics: Dict[str, float] = Field(default_factory=dict)
    evaluation_reasoning: str = ""
    confidence: float = 0.8
    version: int = 1
    technique: str = ""          # e.g. "Role + Few-shot + CoT"
    parent_id: Optional[str] = None
    model_name: str = "llama-3.1-70b-versatile"
    execution_time: float = 0.0
    token_usage: Dict[str, int] = Field(default_factory=dict)
    is_preferred: bool = False


def replace_or_append(a: List, b: List) -> List:
    if b is None:
        return a
    return b


class AgentState(TypedDict):
    task: str
    input_data: str
    model_name: str

    # State tracking
    current_prompts: Annotated[List[str], replace_or_append]
    experiments: Annotated[List[PromptExperiment], replace_or_append]

    # RAG memory context
    historical_prompts: Annotated[List[Dict[str, Any]], replace_or_append]
    retrieved_reviews: Annotated[List[str], replace_or_append]
    retrieved_keywords: Annotated[List[str], replace_or_append]
    detected_product: Optional[str]

    iteration: int
    max_iterations: int

    best_prompt: str
    best_score: float
    best_response: str

    # Telemetry
    start_time: float
    total_tokens: int
    improvement_trend: List[float]
