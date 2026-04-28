from dataclasses import dataclass


@dataclass
class AuraLLMConfig:
    """Configuration for AuraLLM 26M-class model."""

    # =========================================================
    # MODEL ARCHITECTURE
    # =========================================================
    vocab_size: int = 32783
    max_seq_len: int = 256

    n_layers: int = 6
    n_heads: int = 6
    n_kv_heads: int = 0          # 0 -> default to n_heads
    n_embd: int = 384
    n_inner: int = 1536
    dropout: float = 0.05
    bias: bool = False

    # =========================================================
    # TRAINING DEFAULTS
    # =========================================================
    batch_size: int = 8
    learning_rate: float = 4e-4
    weight_decay: float = 0.1
    max_steps: int = 10000
    warmup_steps: int = 500
    gradient_accumulation_steps: int = 4
    grad_clip: float = 1.0

    # =========================================================
    # LOGGING / CHECKPOINT
    # =========================================================
    eval_interval: int = 250
    eval_steps: int = 20
    log_interval: int = 50
    save_interval: int = 500

    # =========================================================
    # PATHS
    # =========================================================
    output_dir: str = "checkpoints"

    def __post_init__(self):
        if self.n_kv_heads <= 0:
            self.n_kv_heads = self.n_heads

        assert self.n_heads % self.n_kv_heads == 0, (
            f"n_heads ({self.n_heads}) must be divisible by "
            f"n_kv_heads ({self.n_kv_heads})"
        )

        assert self.n_embd % self.n_heads == 0, (
            f"n_embd ({self.n_embd}) must be divisible by "
            f"n_heads ({self.n_heads})"
        )

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_heads

    @property
    def n_params(self) -> int:
        """Estimated total parameters for this architecture."""
        head_dim = self.head_dim

        # tied embedding counted once
        emb = self.vocab_size * self.n_embd

        # attention
        attn_q = self.n_embd * (self.n_heads * head_dim)
        attn_k = self.n_embd * (self.n_kv_heads * head_dim)
        attn_v = self.n_embd * (self.n_kv_heads * head_dim)
        attn_o = self.n_embd * self.n_embd
        attn = self.n_layers * (attn_q + attn_k + attn_v + attn_o)

        # SwiGLU MLP
        mlp = self.n_layers * (3 * self.n_embd * self.n_inner)

        # RMSNorms: 2 per layer + 1 final
        norm = (2 * self.n_layers + 1) * self.n_embd

        return emb + attn + mlp + norm