# Deployment Guide — Prompt Optimization Agent

This project is configured for easy deployment to **Render** using Docker.

## Prerequisites
- A [Render](https://render.com) account.
- A [Groq API Key](https://console.groq.com/).

## Deployment Steps

### 1. Push to GitHub
Ensure your code (including `render.yaml`, `Dockerfile.backend`, and `Dockerfile.frontend`) is pushed to a GitHub repository.

### 2. Connect to Render
1. Log in to Render.
2. Click **New** > **Blueprint**.
3. Connect your GitHub repository.
4. Render will automatically detect the `render.yaml` file.

### 3. Configure Environment Variables
During the blueprint setup (or after in the dashboard for each service), you MUST manually add the following environment variable:
- `GROQ_API_KEY`: Your Groq API key (starts with `gsk_`).

### 4. Wait for Deployment
Render will build both the backend and frontend Docker containers:
- **Backend Service:** `prompt-optimization-backend` (Port 8085)
- **Frontend Service:** `prompt-recommendation-ui` (Port 8501)

The frontend is automatically configured to point to the backend using Render's internal networking.

> [!NOTE]
> **Data Persistence:** On the Render Free Plan, the filesystem is ephemeral. This means your `chroma_db` (stored reviews and optimized prompts) will be reset whenever the service restarts or redeploys. For permanent storage, you would need to attach a [Render Disk](https://render.com/docs/disks) (requires a paid plan).

## Local Docker Testing (Optional)
If you want to test the Docker build locally:
```bash
docker-compose up --build
```
This will start both services using the same logic as the live deployment.
