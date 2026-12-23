from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv(dotenv_path: Path) -> None:
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


BASE_DIR = Path(__file__).resolve().parent.parent
_load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    uploads_dir: Path
    db_path: Path
    static_dir: Path
    eval_dir: Path
    max_upload_mb: int
    openai_api_key: str
    openai_base_url: str
    openai_model: str
    price_input_per_m: float
    price_output_per_m: float


def get_settings() -> Settings:
    data_dir = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data")))
    if not data_dir.is_absolute():
        data_dir = BASE_DIR / data_dir
    uploads_dir = data_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        data_dir=data_dir,
        uploads_dir=uploads_dir,
        db_path=data_dir / "paperpilot.db",
        static_dir=BASE_DIR / "static",
        eval_dir=BASE_DIR / "eval",
        max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "20")),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
        price_input_per_m=float(os.getenv("PRICE_INPUT_PER_M", "0.15")),
        price_output_per_m=float(os.getenv("PRICE_OUTPUT_PER_M", "0.60")),
    )
