"""FastAPI application factory for the Confluence RAG API."""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes.query import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm up the RAGChain singleton at startup so the first request isn't slow.
    from src.api.routes.query import get_rag_chain
    get_rag_chain()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="Confluence RAG API",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", tags=["health"])
    def health():
        return {"status": "ok"}

    app.include_router(router, prefix="/api")
    return app


app = create_app()
