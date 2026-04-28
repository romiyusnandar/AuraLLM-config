"""AuraLLM core package."""

from .config import AuraLLMConfig
from .model import AuraLLMModel
from .data import (
    PretrainTokenDataset,
    SFTDataset,
    collate_pretrain_batch,
    collate_sft_batch,
    format_instruction_prompt,
)

__version__ = "0.3.0"

__all__ = [
    "AuraLLMConfig",
    "AuraLLMModel",
    "PretrainTokenDataset",
    "SFTDataset",
    "collate_pretrain_batch",
    "collate_sft_batch",
    "format_instruction_prompt",
]