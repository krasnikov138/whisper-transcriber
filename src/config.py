import json
import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger("config")


@dataclass
class Config:
    model_name: str = "large-v3"
    device: str = "cpu"
    compute_type: str = "int8"
    model_path: Optional[str] = None
    language: str = "ru"
    beam_size: int = 5


def load_from_json(config_path: Optional[str]) -> Config:
    if config_path is None:
        logger.warning("config is not provided, the default is used")
        return Config()

    logger.info("Load settings from config file %s", config_path)

    with open(config_path) as f:
        return Config(**json.load(f))
