"""Read configs/llm.yaml: the server settings plus the chosen model's name and GGUF path."""

from pathlib import Path

import yaml


def llm_cfg(model: str | None = None) -> dict:
    c = yaml.safe_load(Path("configs/llm.yaml").read_text())
    key = model or c["default_model"]
    return {**{k: v for k, v in c.items() if k != "models"}, "model": key, **c["models"][key]}
