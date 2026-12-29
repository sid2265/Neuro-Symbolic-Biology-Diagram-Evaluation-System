"""Backend application entry point."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from biodiagram.backend.database import Base, engine
from biodiagram.backend import models
from biodiagram.backend.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database tables when the application starts."""
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(
    title="BioDiagramAI",
    description="Neuro-Symbolic Biology Diagram Evaluation System",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(router)


@app.get("/")
def home():
    return {
        "message": "BioDiagramAI Backend is running!",
        "status": "success",
        "version": "0.1.0",
    }
