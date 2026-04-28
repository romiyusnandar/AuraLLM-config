import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import AuraLLMConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


def precompute_freqs_cis(dim: int, max_seq_len: int, theta: float = 10000.0) -> torch.Tensor:
    """Precompute RoPE frequencies."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(max_seq_len).float()
    freqs = torch.outer(t, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply rotary embeddings.

    Inputs:
        xq, xk: (B, T, H, D)
        freqs_cis: (T, D/2) complex tensor
    """
    xq_complex = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_complex = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))

    freqs_cis = freqs_cis[: xq.shape[1]]
    freqs_cis = freqs_cis[None, :, None, :]  # (1, T, 1, D/2)

    xq_out = torch.view_as_real(xq_complex * freqs_cis).flatten(-2)
    xk_out = torch.view_as_real(xk_complex * freqs_cis).flatten(-2)

    return xq_out.type_as(xq), xk_out.type_as(xk)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    Repeat KV heads for GQA.

    Input shape:
        x: (B, n_kv_heads, T, head_dim)
    Output shape:
        (B, n_kv_heads * n_rep, T, head_dim)
    """
    if n_rep == 1:
        return x

    B, n_kv_heads, T, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(B, n_kv_heads, n_rep, T, head_dim)
        .reshape(B, n_kv_heads * n_rep, T, head_dim)
    )


class SelfAttention(nn.Module):
    """Multi-head self-attention with RoPE and optional GQA."""

    def __init__(self, config: AuraLLMConfig):
        super().__init__()
        assert config.n_embd % config.n_heads == 0

        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = config.n_embd // config.n_heads

        self.q_proj = nn.Linear(config.n_embd, self.n_heads * self.head_dim, bias=config.bias)
        self.k_proj = nn.Linear(config.n_embd, self.n_kv_heads * self.head_dim, bias=config.bias)
        self.v_proj = nn.Linear(config.n_embd, self.n_kv_heads * self.head_dim, bias=config.bias)
        self.out_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q_for_rope = q.transpose(1, 2)  # (B, T, H, D)
        k_for_rope = k.transpose(1, 2)  # (B, T, H_kv, D)

        q_for_rope, k_for_rope = apply_rotary_emb(q_for_rope, k_for_rope, freqs_cis)

        q = q_for_rope.transpose(1, 2)
        k = k_for_rope.transpose(1, 2)

        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.attn_dropout.p if self.training else 0.0,
            is_causal=True,
        )

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_dropout(self.out_proj(out))
        return out


class SwiGLU(nn.Module):
    """SwiGLU MLP block."""

    def __init__(self, config: AuraLLMConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.n_embd, config.n_inner, bias=config.bias)
        self.up_proj = nn.Linear(config.n_embd, config.n_inner, bias=config.bias)
        self.down_proj = nn.Linear(config.n_inner, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        out = self.down_proj(gate * up)
        return self.dropout(out)


class TransformerBlock(nn.Module):
    """Single transformer block (pre-norm)."""

    def __init__(self, config: AuraLLMConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.n_embd)
        self.attn = SelfAttention(config)
        self.mlp_norm = RMSNorm(config.n_embd)
        self.mlp = SwiGLU(config)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), freqs_cis)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class AuraLLMModel(nn.Module):
    """
    AuraLLM v2
    Decoder-only transformer language model.
    """

    def __init__(self, config: AuraLLMConfig):
        super().__init__()
        self.config = config
        self._gradient_checkpointing = False

        self.token_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)

        self.layers = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )

        self.norm = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # weight tying
        self.lm_head.weight = self.token_emb.weight

        head_dim = config.n_embd // config.n_heads
        freqs_cis = precompute_freqs_cis(head_dim, config.max_seq_len * 2)
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)

        self.apply(self._init_weights)

        for name, p in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("down_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layers))

        n_params = sum(p.numel() for p in self.parameters())
        gqa_info = (
            f", GQA {config.n_kv_heads}kv/{config.n_heads}q"
            if config.n_kv_heads != config.n_heads
            else ""
        )
        print(
            f"AuraLLM initialized: {n_params / 1e6:.2f}M params "
            f"(L={config.n_layers}, H={config.n_heads}, D={config.n_embd}{gqa_info})"
        )

    def gradient_checkpointing_enable(self):
        self._gradient_checkpointing = True
        print("Gradient checkpointing enabled")

    def gradient_checkpointing_disable(self):
        self._gradient_checkpointing = False

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            input_ids: (B, T)
            targets: (B, T) or None

        Returns:
            logits: (B, T, vocab_size)
            loss: scalar or None
        """
        B, T = input_ids.shape

        assert T <= self.config.max_seq_len, (
            f"Sequence length {T} exceeds max_seq_len={self.config.max_seq_len}"
        )

        if torch.numel(input_ids) > 0:
            assert int(input_ids.min()) >= 0, f"input_ids.min()={int(input_ids.min())} < 0"
            assert int(input_ids.max()) < self.config.vocab_size, (
                f"input_ids.max()={int(input_ids.max())} >= vocab_size={self.config.vocab_size}"
            )

        x = self.drop(self.token_emb(input_ids))
        freqs_cis = self.freqs_cis[:T]

        for layer in self.layers:
            if self._gradient_checkpointing and self.training:
                x = checkpoint(layer, x, freqs_cis, use_reentrant=False)
            else:
                x = layer(x, freqs_cis)

        x = self.norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-1,
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.9,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Autoregressive generation.
        """
        self.eval()

        for _ in range(max_new_tokens):
            idx_cond = input_ids[:, -self.config.max_seq_len:]
            logits, _ = self(idx_cond)
            next_token_logits = logits[:, -1, :]

            if temperature <= 0:
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            else:
                logits = next_token_logits / temperature

                if top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")

                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    sorted_probs = F.softmax(sorted_logits, dim=-1)
                    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                    sorted_indices_to_remove[:, 0] = False

                    sorted_probs[sorted_indices_to_remove] = 0
                    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)

                    sampled = torch.multinomial(sorted_probs, num_samples=1)
                    next_token = sorted_indices.gather(1, sampled)
                else:
                    probs = F.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

            input_ids = torch.cat([input_ids, next_token], dim=1)

            if eos_token_id is not None and (next_token == eos_token_id).all():
                break

        return input_ids