from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


def format_instruction_prompt(instruction: str, input_text: str = "") -> str:
    """
    Standard instruction prompt format used for SFT and inference.
    """
    instruction = (instruction or "").strip()
    input_text = (input_text or "").strip()

    if input_text:
        return (
            "Di bawah ini adalah instruksi.\n\n"
            f"### Instruksi:\n{instruction}\n\n"
            f"### Input:\n{input_text}\n\n"
            "### Respons:\n"
        )

    return (
        "Di bawah ini adalah instruksi.\n\n"
        f"### Instruksi:\n{instruction}\n\n"
        "### Respons:\n"
    )


class PretrainTokenDataset(Dataset):
    """
    Dataset for pretraining from tokenized .npy file.

    Expected file shape:
        (N, seq_len)

    Example:
        aura_tokens_256.npy -> shape (num_sequences, 256)
    """

    def __init__(self, npy_path: str | Path):
        self.npy_path = str(npy_path)
        self.data = np.load(self.npy_path, mmap_mode="r")

        if len(self.data.shape) != 2:
            raise ValueError(
                f"Expected 2D array (N, seq_len), got shape={self.data.shape}"
            )

    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.tensor(self.data[idx], dtype=torch.long)


def collate_pretrain_batch(batch: List[torch.Tensor]) -> torch.Tensor:
    """
    Stack fixed-length token rows into shape (B, T).
    """
    return torch.stack(batch, dim=0)


class SFTDataset(Dataset):
    """
    Generic SFT dataset with response-only labels.

    Supported formats:
    - instruction / input / output
    - instruction / output
    - prompt / response
    - prompt / answer
    - prompt / completion

    Labels are masked (-1) over the prompt region,
    so loss is only computed on the response part.
    """

    def __init__(
        self,
        hf_data,
        tokenizer,
        max_len: int = 256,
        extra_examples: Optional[List[Dict[str, str]]] = None,
    ):
        self.samples: List[Dict[str, torch.Tensor]] = []
        self.tokenizer = tokenizer
        self.max_len = max_len
        skipped = 0

        combined = list(hf_data)
        if extra_examples:
            combined.extend(extra_examples)

        for ex in combined:
            prompt, answer = self._build_prompt_and_answer(ex)
            if not prompt or not answer:
                skipped += 1
                continue

            eos_text = tokenizer.eos_token if tokenizer.eos_token is not None else ""
            full_text = prompt + answer + eos_text

            prompt_ids = tokenizer.encode(
                prompt,
                add_special_tokens=False,
                truncation=True,
                max_length=max_len,
            )

            full_ids = tokenizer.encode(
                full_text,
                add_special_tokens=True,
                truncation=True,
                max_length=max_len,
            )

            if len(full_ids) <= 10:
                skipped += 1
                continue

            labels = full_ids.copy()

            # Mask prompt tokens so loss only applies to the answer.
            prompt_len = min(len(prompt_ids), len(labels) - 1)
            for i in range(prompt_len):
                labels[i] = -1

            self.samples.append(
                {
                    "input_ids": torch.tensor(full_ids, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }
            )

        print(f"SFT samples: {len(self.samples):,}")
        print(f"Skipped: {skipped:,}")

    def _build_prompt_and_answer(
        self,
        ex: Dict[str, Any],
    ) -> Tuple[Optional[str], Optional[str]]:
        # Format 1: instruction / input / output
        instruction = str(ex.get("instruction", "")).strip()
        input_text = str(ex.get("input", "")).strip()
        output_text = str(ex.get("output", "")).strip()

        if instruction and output_text:
            return format_instruction_prompt(instruction, input_text), output_text

        # Format 2: prompt / response
        prompt_text = str(ex.get("prompt", "")).strip()
        response_text = (
            ex.get("response")
            or ex.get("answer")
            or ex.get("completion")
            or ""
        )
        response_text = str(response_text).strip()

        if prompt_text and response_text:
            return format_instruction_prompt(prompt_text, ""), response_text

        return None, None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.samples[idx]


def collate_sft_batch(
    batch: List[Dict[str, torch.Tensor]],
    pad_id: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pad variable-length SFT samples.

    Returns:
        input_ids: (B, T)
        labels:    (B, T)
    """
    max_len = max(x["input_ids"].size(0) for x in batch)

    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -1, dtype=torch.long)

    for i, x in enumerate(batch):
        n = x["input_ids"].size(0)
        input_ids[i, :n] = x["input_ids"]
        labels[i, :n] = x["labels"]

    return input_ids, labels