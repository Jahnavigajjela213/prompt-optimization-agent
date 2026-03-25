# 🚀 Agentic AI Product Recommendation & Review Analysis System

An industry-level multi-agent prompt optimization system built with **FastAPI**, **Streamlit**, **LangGraph**, and **Groq API**.

## 🏗️ Architecture
The system uses 5 specialized agents:
1. **Retrieval**: RAG-based context extraction from product reviews.
2. **Prompt Generator**: Implements 7 advanced techniques (Few-shot, CoT, etc.).
3. **Execution**: Dynamic Groq LLM inference with fallback.
4. **Evaluation**: Weighted scoring (Relevance, Clarity, etc.).
5. **Optimization**: Feedback-driven prompt refinement.

---

## 💻 Local Quick Start

1. **Setup Environment**:
   Create a `.env` file and add your `GROQ_API_KEY`.

2. **Run Everything (Bat Script)**:
   Double-click `run_project.bat` to launch both backend (Port 8085) and frontend (Port 8501) simultaneously in separate terminal windows.

---

## 🐳 Docker Deployment (Production)

To run the production-ready containerized stack locally:
```bash
docker-compose up --build -d
```

---

## 🌐 Live Cloud Deployment (Render.com)

This project is already pre-configured for **Render Blueprints**.

1. **Create a GitHub Repo**: Push this entire folder to your GitHub account.
2. **Deploy to Render**:
   - Go to [Dashboard.render.com](https://dashboard.render.com).
   - Click **Blueprints** → **New Blueprint**.
   - Select your GitHub repository.
   - Click **Approve**.
3. **Configure API Keys**:
   - Once the services are created, go to **Environment** in the Render UI.
   - Add your `GROQ_API_KEY`.
4. **Done!** Render will automatically build the Docker containers and host your Frontend and Backend live.

---

## 🛡️ Security
- API keys are managed via environment variables.
- CORS is restricted to allow cross-service communication during live deployment.
