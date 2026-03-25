"""
FastAPI Backend — Agentic AI Product Recommendation & Review Analysis System
Endpoints: /health, /upload-reviews, /get-reviews, /optimize-prompt, /chat, /export
"""
import sys
import os
import json
import time
import tempfile
from typing import List, Optional, Dict, Any

import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.graph.workflow import WorkflowBuilder
from src.db.review_store import review_store
from src.db.chroma_client import prompt_memory
from src.agents.retrieval import RetrievalAgent
from src.agents.executor import ExecutorAgent, AVAILABLE_MODELS
from src.config import PRIMARY_MODEL

app = FastAPI(
    title="Agentic AI Product Recommendation API",
    description="Multi-agent RAG pipeline with prompt optimization using Groq LLM",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Pydantic Models ─────────────────────────────────────────────────────────────

class OptimizeRequest(BaseModel):
    task: str
    input_data: Optional[str] = ""
    max_iterations: Optional[int] = 3
    model_name: Optional[str] = PRIMARY_MODEL
    product_id: Optional[str] = None


class ReviewUploadRequest(BaseModel):
    product_id: str
    reviews: List[str]


class ChatRequest(BaseModel):
    query: str
    history: Optional[List[Dict[str, str]]] = []
    model_name: Optional[str] = PRIMARY_MODEL
    product_id: Optional[str] = None


# ── Endpoints ───────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "models": AVAILABLE_MODELS, "primary_model": PRIMARY_MODEL}


@app.get("/models")
async def list_models():
    return {"models": AVAILABLE_MODELS, "primary": PRIMARY_MODEL}


@app.get("/get-reviews")
async def get_reviews():
    """Return current count of stored reviews."""
    try:
        count = review_store.collection.count()
        return {"total_reviews": count}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload-reviews")
async def upload_reviews(request: ReviewUploadRequest):
    """Upload reviews as a list of strings."""
    try:
        review_store.add_reviews(request.product_id, request.reviews)
        return {
            "status": "success",
            "message": f"Added {len(request.reviews)} reviews for '{request.product_id}'",
            "total_reviews": review_store.collection.count(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload-file")
async def upload_file(
    product_id: str = Form(...),
    file: UploadFile = File(...),
):
    """Upload a TXT or JSON file of reviews."""
    try:
        content = (await file.read()).decode("utf-8")
        reviews: List[str] = []

        if file.filename.endswith(".json"):
            data = json.loads(content)
            if isinstance(data, list):
                reviews = [str(r) for r in data]
            elif isinstance(data, dict) and "reviews" in data:
                reviews = [str(r) for r in data["reviews"]]
            else:
                reviews = [str(v) for v in data.values()]
        else:
            reviews = [line.strip() for line in content.splitlines() if line.strip()]

        review_store.add_reviews(product_id, reviews)
        return {
            "status": "success",
            "message": f"Uploaded {len(reviews)} reviews for '{product_id}'",
            "total_reviews": review_store.collection.count(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/clear-reviews")
async def clear_reviews():
    try:
        review_store.clear_reviews()
        return {"status": "success", "message": "All reviews cleared."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat")
async def chat_with_agent(request: ChatRequest):
    """RAG-powered chat with the product assistant."""
    try:
        retriever = RetrievalAgent()
        
        # Detect product or use provided
        prod_id = request.product_id or retriever.detect_product(request.query)
        meta = retriever.retrieve_with_meta(request.query, n_results=5, product_id=prod_id)
        reviews = meta["reviews"]
        context = retriever.get_review_context(reviews)

        # Build conversation history context
        history_text = ""
        if request.history:
            for turn in request.history[-6:]:   # last 3 exchanges
                role = turn.get("role", "user")
                history_text += f"{role.capitalize()}: {turn.get('content', '')}\n"

        system_prompt = (
            "You are a knowledgeable product assistant. "
            "Use ONLY the provided product reviews to answer questions. "
            "Be concise, factual, and helpful. If reviews don't cover the question, say so."
        )
        full_prompt = (
            f"{system_prompt}\n\n"
            f"Product Reviews:\n{context}\n\n"
            f"{history_text}"
            f"User: {request.query}\nAssistant:"
        )

        executor = ExecutorAgent()
        response, exec_time, tokens = executor.execute_prompt(
            full_prompt, "", model_name=request.model_name
        )

        return {
            "response": response,
            "reviews_used": meta["count"],
            "keywords": meta["keywords"],
            "detected_product": prod_id,
            "execution_time": round(exec_time, 2),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/optimize-prompt")
async def optimize_prompt(request: OptimizeRequest):
    """Run the full 5-agent optimization pipeline."""
    try:
        builder = WorkflowBuilder()
        workflow = builder.build()

        initial_state = {
            "task": request.task,
            "input_data": request.input_data or "",
            "model_name": request.model_name or PRIMARY_MODEL,
            "current_prompts": [],
            "experiments": [],
            "historical_prompts": [],
            "retrieved_reviews": [],
            "retrieved_keywords": [],
            "iteration": 0,
            "max_iterations": request.max_iterations or 3,
            "best_prompt": "",
            "best_score": 0.0,
            "best_response": "",
            "start_time": time.time(),
            "total_tokens": 0,
            "improvement_trend": [],
        }

        config = {"recursion_limit": 100}
        final_state = workflow.invoke(initial_state, config=config)

        experiments_out = []
        for exp in final_state.get("experiments", []):
            experiments_out.append({
                "prompt": exp.prompt,
                "response": exp.response,
                "score": round(exp.score, 2),
                "confidence": round(exp.confidence, 2),
                "metrics": {k: round(v, 2) for k, v in exp.metrics.items()},
                "reasoning": exp.evaluation_reasoning,
                "iteration": exp.version,
                "technique": exp.technique,
                "execution_time": round(exp.execution_time, 2),
                "model_name": exp.model_name,
            })

        return {
            "best_prompt": final_state.get("best_prompt", ""),
            "response": final_state.get("best_response", ""),
            "score": round(final_state.get("best_score", 0.0), 2),
            "improvements": final_state.get("improvement_trend", []),
            "experiments": experiments_out,
            "iterations": final_state.get("iteration", 0),
            "retrieved_reviews": final_state.get("retrieved_reviews", []),
            "retrieved_keywords": final_state.get("retrieved_keywords", []),
            "detected_product": final_state.get("detected_product"),
            "total_tokens": final_state.get("total_tokens", 0),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/export")
async def export_report(data: Dict[str, Any]):
    """Export optimization results as a JSON file."""
    try:
        tmp = tempfile.NamedTemporaryFile(
            delete=False, suffix=".json", prefix="product_analysis_"
        )
        with open(tmp.name, "w") as f:
            json.dump(data, f, indent=4)
        return FileResponse(tmp.name, filename="product_analysis_report.json")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8085, reload=True)
