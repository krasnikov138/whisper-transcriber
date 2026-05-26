import json
import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger("config")


def _get_default_temperature() -> list:
    return [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]


@dataclass
class Config:
    model_name: str = "large-v3"
    device: str = "cpu"
    compute_type: str = "int8"
    model_path: Optional[str] = None
    language: str = "ru"
    beam_size: int = 5
    temperature: list[float] = field(default_factory=_get_default_temperature)
    condition_on_previous_text: bool = True
    prompt_file: Optional[str] = None
    additional_inference_params: dict = field(default_factory=dict)


def load_from_json(config_path: Optional[str]) -> Config:
    if config_path is None:
        logger.warning("config is not provided, the default is used")
        return Config()

    logger.info("Load settings from config file %s", config_path)

    with open(config_path) as f:
        return Config(**json.load(f))


def load_prompt(prompt_path: str) -> str:
    logger.info("Load initial prompt file %s", prompt_path)
    with open(prompt_path) as f:
        return f.read()
