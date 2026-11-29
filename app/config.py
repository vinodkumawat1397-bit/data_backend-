"""Application configuration — works locally (.env) and on Render (env vars)."""

import os
from functools import lru_cache
from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent

# On Render use the persistent disk mount; locally use the storage/ folder beside app/
_IS_RENDER = bool(os.getenv("RENDER"))
STORAGE_DIR = (
    Path("/opt/render/project/src/storage")
    if _IS_RENDER
    else Path(__file__).resolve().parent / "storage"
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "SciPulse AI — Intelligent EDA Platform"
    APP_VERSION: str = "1.0.0"

    # Gemini
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-2.5-flash"

    # Database (SQLite default; swap to Postgres URL on Render)
    DATABASE_URL: str = f"sqlite:///{(BASE_DIR / 'scipulse.db').as_posix()}"

    # Upload
    MAX_UPLOAD_SIZE_MB: int = 50

    # App
    DEBUG: bool = False
    SECRET_KEY: str = "change_this_in_production"

    # CORS — comma-separated list; include your Netlify URL
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"

    # Render injects PORT; keep 8000 as local default
    PORT: int = 8000

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @property
    def max_upload_size_bytes(self) -> int:
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    @property
    def gemini_configured(self) -> bool:
        key = (self.GEMINI_API_KEY or "").strip()
        return bool(key and key != "your_gemini_api_key_here" and not key.startswith("your_"))

    def ensure_storage_dirs(self) -> None:
        for sub in ("uploads", "versions", "models", "reports", "samples"):
            (STORAGE_DIR / sub).mkdir(parents=True, exist_ok=True)


@lru_cache()
def get_settings() -> Settings:
    s = Settings()
    s.ensure_storage_dirs()
    return s
