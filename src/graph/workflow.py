"""
LangGraph Workflow — 5-Agent Pipeline
Retrieval → Prompt Generation → Execution → Evaluation → Optimization
"""
import os
import sys
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from typing import Dict, Any, List
from langgraph.graph import StateGraph, END
from src.graph.state import AgentState, PromptExperiment
from src.agents.generator import PromptGenerator
from src.agents.executor import ExecutorAgent
from src.agents.evaluator import EvaluatorAgent
from src.agents.optimizer import OptimizerAgent
from src.agents.retrieval import RetrievalAgent
from src.db.chroma_client import prompt_memory
from src.config import PRIMARY_MODEL


class WorkflowBuilder:
    def __init__(self):
        self.generator = PromptGenerator()
        self.executor = ExecutorAgent()
        self.evaluator = EvaluatorAgent()
        self.optimizer = OptimizerAgent()
        self.retriever = RetrievalAgent()

    # ── Node: Retrieve ─────────────────────────────────────────────────────────
    def retrieve_node(self, state: AgentState) -> Dict[str, Any]:
        """RAG: Retrieve relevant reviews + extract keywords."""
        if state.get("iteration", 0) == 0:
            prod_id = self.retriever.detect_product(state["task"])
            meta = self.retriever.retrieve_with_meta(state["task"], product_id=prod_id)
            return {
                "retrieved_reviews": meta["reviews"],
                "retrieved_keywords": meta["keywords"],
                "detected_product": prod_id
            }
        return {}

    # ── Node: Generate ─────────────────────────────────────────────────────────
    def generate_node(self, state: AgentState) -> Dict[str, Any]:
        """Generate prompt variations using all 7 techniques."""
        trend = state.get("improvement_trend", [])

        if state["iteration"] == 0:
            history = prompt_memory.get_similar_prompts(state["task"], n_results=3, only_best=True)
            prompts = self.generator.generate(state)
            return {
                "current_prompts": prompts,
                "iteration": 1,
                "historical_prompts": history,
                "start_time": time.time(),
                "improvement_trend": trend,
                "total_tokens": 0,
            }
        return {}

    # ── Node: Execute ──────────────────────────────────────────────────────────
    def execute_node(self, state: AgentState) -> Dict[str, Any]:
        """Run each prompt through the Groq LLM."""
        new_experiments: List[PromptExperiment] = []
        total_tokens = state.get("total_tokens", 0)
        techniques = self.generator.get_technique_labels()

        # Build review context for execution
        context = ""
        if state.get("retrieved_reviews"):
            context = self.retriever.get_review_context(state["retrieved_reviews"])
        if state.get("input_data"):
            context = f"{state['input_data']}\n\n{context}" if context else state["input_data"]

        model = state.get("model_name", PRIMARY_MODEL)

        for i, prompt in enumerate(state.get("current_prompts", [])):
            response, exec_time, tokens = self.executor.execute_prompt(
                prompt, context, model_name=model
            )
            technique = techniques[i] if i < len(techniques) else f"Variation {i+1}"
            new_experiments.append(
                PromptExperiment(
                    prompt=prompt,
                    response=response,
                    execution_time=exec_time,
                    token_usage=tokens,
                    model_name=model,
                    version=state.get("iteration", 1),
                    technique=technique,
                )
            )
            total_tokens += tokens.get("total_tokens", 0)

        existing = state.get("experiments", [])
        return {
            "experiments": existing + new_experiments,
            "total_tokens": total_tokens,
        }

    # ── Node: Evaluate ─────────────────────────────────────────────────────────
    def evaluate_node(self, state: AgentState) -> Dict[str, Any]:
        """Score each experiment using the 4-metric evaluation system."""
        experiments = [e.model_copy() for e in state.get("experiments", [])]
        context = ""
        if state.get("retrieved_reviews"):
            context = self.retriever.get_review_context(state["retrieved_reviews"])

        for exp in experiments:
            if exp.score == 0.0 and exp.response and not exp.response.startswith("(Execution"):
                eval_result = self.evaluator.evaluate(
                    task=state["task"],
                    prompt=exp.prompt,
                    response=exp.response,
                    input_data=context,
                )
                exp.score = eval_result.score
                exp.confidence = eval_result.confidence
                exp.metrics = {
                    "relevance": eval_result.relevance,
                    "completeness": eval_result.completeness,
                    "clarity": eval_result.clarity,
                    "structure": eval_result.structure,
                }
                exp.evaluation_reasoning = eval_result.reasoning

                is_best = exp.score >= state.get("best_score", 0.0)
                prompt_memory.add_experiment(
                    task=state["task"],
                    prompt=exp.prompt,
                    score=exp.score,
                    response=exp.response,
                    metrics=exp.metrics,
                    version=exp.version,
                    model_name=exp.model_name,
                    is_best=is_best,
                )
        return {"experiments": experiments}

    # ── Node: Optimize ─────────────────────────────────────────────────────────
    def optimize_node(self, state: AgentState) -> Dict[str, Any]:
        """Select best, track improvement, generate refined prompt."""
        experiments = state.get("experiments", [])
        if not experiments:
            return {}

        best_exp = self.optimizer.select_best(experiments)
        if not best_exp:
            return {}

        iteration = state.get("iteration", 1)
        trend = list(state.get("improvement_trend", []))
        trend.append(round(best_exp.score, 2))

        # Decide whether to optimize further
        new_prompt = best_exp.prompt
        if best_exp.score < 9.5 and iteration < state.get("max_iterations", 3):
            new_prompt = self.optimizer.optimize(state["task"], best_exp)

        return {
            "best_prompt": best_exp.prompt,
            "best_score": best_exp.score,
            "best_response": best_exp.response,
            "current_prompts": [new_prompt],
            "iteration": iteration + 1,
            "improvement_trend": trend,
        }

    # ── Conditional edge ───────────────────────────────────────────────────────
    def should_continue(self, state: AgentState) -> str:
        iteration = state.get("iteration", 1)
        best_score = state.get("best_score", 0.0)
        if iteration > state.get("max_iterations", 3) or best_score >= 9.5:
            return "end"
        return "continue"

    # ── Build LangGraph ────────────────────────────────────────────────────────
    def build(self):
        workflow = StateGraph(AgentState)

        workflow.add_node("Retrieve", self.retrieve_node)
        workflow.add_node("Generate", self.generate_node)
        workflow.add_node("Execute", self.execute_node)
        workflow.add_node("Evaluate", self.evaluate_node)
        workflow.add_node("Optimize", self.optimize_node)

        workflow.set_entry_point("Retrieve")
        workflow.add_edge("Retrieve", "Generate")
        workflow.add_edge("Generate", "Execute")
        workflow.add_edge("Execute", "Evaluate")
        workflow.add_edge("Evaluate", "Optimize")
        workflow.add_conditional_edges(
            "Optimize",
            self.should_continue,
            {"continue": "Execute", "end": END},
        )

        return workflow.compile()
