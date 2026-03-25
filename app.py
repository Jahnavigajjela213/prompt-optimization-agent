# Root entry point for Render/Cloud Deployments
import sys
import os

# Add src to the path so modules can find each other
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from src.api.main import app

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8085))
    uvicorn.run(app, host="0.0.0.0", port=port)
