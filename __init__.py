"""AuraLLM core package."""

from .config import AuraLLMConfig, CONFIGS
from .model import AuraLLMModel

__version__ = "0.2.0"
__all__ = ["AuraLLMConfig", "AuraLLMModel", "CONFIGS"]
