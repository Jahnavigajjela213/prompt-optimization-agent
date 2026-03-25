import os
import sys

# Add the project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.graph.workflow import WorkflowBuilder

def test_workflow():
    builder = WorkflowBuilder()
    workflow = builder.build()
    
    initial_state = {
        "task": "Test Task",
        "input_data": "Test Data",
        "current_prompts": [],
        "experiments": [],
        "historical_prompts": [],
        "iteration": 0,
        "max_iterations": 2,
        "best_prompt": "",
        "best_score": 0.0,
        "best_response": ""
    }
    
    config = {"recursion_limit": 10}
    try:
        final_state = workflow.invoke(initial_state, config=config)
        print("Success! Final State Iteration:", final_state.get("iteration"))
        print("Best Prompt:", final_state.get("best_prompt"))
    except Exception as e:
        print("Error during test:", str(e))

if __name__ == "__main__":
    test_workflow()
