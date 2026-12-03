from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    base_dir: Path = BASE_DIR
    regulations_dir: Path = BASE_DIR / "data" / "regulations"
    vector_store_dir: Path = BASE_DIR / "data" / "vector_store"
    manifest_path: Path = BASE_DIR / "data" / "source_manifest.json"
    collection_name: str = "ifab_laws"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_api_key: str = os.getenv("OPENROUTER_API_KEY", "")
    openrouter_model: str = os.getenv(
        "OPENROUTER_MODEL", "google/gemma-4-26b-a4b-it:free"
    )
    langsmith_tracing: bool = os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
    langsmith_api_key: str = os.getenv("LANGSMITH_API_KEY", "")
    langsmith_project: str = os.getenv("LANGSMITH_PROJECT", "football-referee-rag")
    retrieval_k: int = 7
    max_retrieval_distance: float = 0.80
    request_timeout_seconds: float = 60.0

    @property
    def knowledge_base_ready(self) -> bool:
        return self.vector_store_dir.exists() and self.manifest_path.exists()

    @property
    def langsmith_enabled(self) -> bool:
        return self.langsmith_tracing and bool(self.langsmith_api_key)


def get_settings() -> Settings:
    return Settings()
