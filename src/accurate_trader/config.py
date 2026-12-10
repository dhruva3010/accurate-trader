"""Settings read from the environment and an optional local .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    upstox_access_token: str | None
    data_dir: Path
    capital: float
    news_model: str = "claude-opus-5-5"

    @classmethod
    def load(cls, env_file: str | os.PathLike[str] | None = ".env") -> "Settings":
        if env_file is not None:
            load_dotenv(env_file, override=False)
        token = os.environ.get("UPSTOX_ACCESS_TOKEN", "").strip() or None
        return cls(
            upstox_access_token=token,
            data_dir=Path(os.environ.get("AT_DATA_DIR", "./data")),
            capital=float(os.environ.get("AT_CAPITAL", "500000")),
            news_model=os.environ.get("AT_NEWS_MODEL", "").strip() or "claude-opus-5-5",
        )
