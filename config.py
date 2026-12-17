"""Project-root-relative paths and optional .env settings; no API key is needed."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping



@dataclass(frozen=True)
class Settings:
    root: Path
    data_path: Path
    models_dir: Path
    output_dir: Path
    seed: int = 42
    holdout_days: int = 60
    host: str = "127.0.0.1"
    port: int = 8501


def get_settings(root=None, environ: Mapping[str, str] | None = None):
    """Process environment overrides .env; relative paths use the project root."""
    base = Path(root or Path(__file__).resolve().parent).resolve()
    defaults = {}
    if (base / ".env").is_file():
        from dotenv import dotenv_values
        defaults = dotenv_values(base / ".env")
    values = {**defaults, **(os.environ if environ is None else environ)}

    def path(name, default):
        value = Path(values.get(name) or default).expanduser()
        return (value if value.is_absolute() else base / value).resolve()

    def integer(name, default, low, high):
        try:
            value = int(values.get(name) or default)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{name} must be a whole number.") from exc
        if not low <= value <= high:
            raise ValueError(f"{name} must be between {low} and {high}.")
        return value

    return Settings(
        root=base,
        data_path=path("SHOPPER_DATA_PATH", "data/online_retail.csv"),
        models_dir=path("SHOPPER_MODELS_DIR", "models"),
        output_dir=path("SHOPPER_OUTPUT_DIR", "outputs"),
        seed=integer("SHOPPER_SEED", 42, 0, 2**32 - 1),
        holdout_days=integer("SHOPPER_HOLDOUT_DAYS", 60, 1, 36500),
        host=values.get("SHOPPER_HOST") or "127.0.0.1",
        port=integer("SHOPPER_PORT", 8501, 1, 65535),
    )
