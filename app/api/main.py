from fastapi import FastAPI

from app.config import settings

app = FastAPI(
    title="Edureka AI",
    description="Enterprise document knowledge and decision support API",
    version="0.1.0",
)


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "Edureka AI API", "status": "running"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "llm_model": settings.llm_model}

