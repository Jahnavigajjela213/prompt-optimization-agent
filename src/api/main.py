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
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.graph.workflow import WorkflowBuilder
from src.db.review_store import review_store
from src.db.chroma_client import prompt_memory
from src.agents.retrieval import RetrievalAgent
from src.agents.executor import ExecutorAgent, AVAILABLE_MODELS
from src.config import PRIMARY_MODEL, GROQ_API_KEY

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

@app.get("/", response_class=HTMLResponse)
async def root():
    """Beautiful API Landing Page / Dashboard."""
    # For cloud deployment, use the Render frontend; for local development, use localhost.
    default_frontend = "https://prompt-recommendation-ui.onrender.com" if os.getenv("RENDER") else "http://localhost:8501"
    frontend_url = os.getenv("FRONTEND_URL", default_frontend)
    return f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>Agentic AI | Service Center</title>
        <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;500;700&display=swap" rel="stylesheet">
        <style>
            body {{ font-family: 'Outfit', sans-serif; background: #0f172a; color: #f8fafc; display: flex; justify-content: center; align-items: center; min-height: 100vh; margin: 0; }}
            .card {{ background: #1e293b; border: 1px solid rgba(255,255,255,0.1); border-radius: 20px; padding: 2.5rem; max-width: 500px; width: 90%; text-align: center; box-shadow: 0 20px 40px rgba(0,0,0,0.4); }}
            h1 {{ background: linear-gradient(90deg, #38bdf8, #818cf8); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0.5rem; }}
            .status {{ display: inline-block; padding: 0.4rem 1rem; background: rgba(74,222,128,0.1); color: #4ade80; border: 1px solid #4ade8044; border-radius: 20px; font-size: 0.9rem; margin: 1rem 0; }}
            .btn {{ display: block; background: #38bdf8; color: #0f172a; padding: 1rem; border-radius: 12px; text-decoration: none; font-weight: 700; margin-top: 1.5rem; transition: 0.2s; }}
            .btn:hover {{ background: #7dd3fc; transform: translateY(-2px); }}
        </style>
    </head>
    <body>
        <div class="card">
            <h1>Agentic AI Service</h1>
            <p>Product Recommendation & Review Analysis Backend</p>
            <div class="status">● System Online & Healthy</div>
            <a href="{frontend_url}" class="btn">🚀 Open Analysis Dashboard</a>
            <p style="font-size: 0.8rem; color: #64748b; margin-top: 1.5rem;">API Endpoints: /chat, /optimize-prompt, /health</p>
        </div>
    </body>
    </html>
    """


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
    import uvicorn
    # Use PORT env var if available (assigned by Render or other platforms)
    port = int(os.getenv("PORT", 8085))
    uvicorn.run(app, host="0.0.0.0", port=port)