
"""Backend application entry point."""

from fastapi import FastAPI

app = FastAPI(
    title="BioDiagramAI",
    description="Neuro-Symbolic Biology Diagram Evaluation System",
    version="0.1.0",
)


@app.get("/")
def home():
    return {
        "message": "BioDiagramAI Backend is running!",
        "status": "success",
        "version": "0.1.0",
    }
