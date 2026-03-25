import sys
import os
import json
import time

# Add the project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.graph.workflow import WorkflowBuilder
from src.graph.state import EvaluationResult
from unittest.mock import MagicMock, patch

def test_workflow_mocked():
    print("🚀 Starting Mocked Workflow Verification...")
    
    # Mocking the agents to avoid API calls
    with patch("src.agents.generator.PromptGenerator.generate") as mock_gen, \
         patch("src.agents.executor.ExecutorAgent.execute_prompt") as mock_exec, \
         patch("src.agents.evaluator.EvaluatorAgent.evaluate") as mock_eval, \
         patch("src.agents.optimizer.OptimizerAgent.optimize") as mock_opt:
        
        # Setup mocks
        mock_gen.return_value = ["Variation 1", "Variation 2"]
        mock_exec.return_value = ("Sample Response", 0.5, {"total_tokens": 100})
        mock_eval.return_value = EvaluationResult(
            score=9.6, # Threshold is 9.5
            relevance=9.5, accuracy=9.7, completeness=9.4,
            clarity=9.8, creativity=9.2, conciseness=9.9,
            reasoning="Excellent performance simulated."
        )
        mock_opt.return_value = "Optimized Prompt"

        builder = WorkflowBuilder()
        workflow = builder.build()

        initial_state = {
            "task": "Summarize legal text",
            "input_data": "Legal jargon here...",
            "current_prompts": [],
            "experiments": [],
            "historical_prompts": [],
            "iteration": 0,
            "max_iterations": 3,
            "best_prompt": "",
            "best_score": 0.0,
            "best_response": "",
            "start_time": time.time(),
            "total_tokens": 0,
            "improvement_trend": []
        }

        print("🏃 Running Graph...")
        final_state = workflow.invoke(initial_state)

        print("\n✅ Execution Summary:")
        print(f"- Final Score: {final_state['best_score']}")
        print(f"- Total Iterations: {final_state['iteration']}")
        print(f"- Tokens Used: {final_state['total_tokens']}")
        print(f"- Improvement Trend: {final_state['improvement_trend']}")
        
        assert final_state['best_score'] >= 9.5
        assert len(final_state['experiments']) >= 2
        print("\n🎉 Verification Successful!")

if __name__ == "__main__":
    try:
        test_workflow_mocked()
    except Exception as e:
        print(f"❌ Verification Failed: {e}")
        sys.exit(1)
