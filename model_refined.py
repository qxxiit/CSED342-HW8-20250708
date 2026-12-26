# Problem 3: Refined model
"""Small GPT-style decoder-only Transformer used in the assignment."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from model_refined_config import GPTConfig


def get_batch(data, batch_size, block_size, device="cpu", generator=None):
    """Prepare input token IDs and their correct next-token IDs.
    Example: input = [12, 300, 87], target = [300, 87, 42].
    The targets are prepared here; students do not need to move them.
    """
    if data.numel() <= block_size:
        raise ValueError("A split needs at least block_size + 1 tokens.")
    starts = torch.randint(0, data.numel() - block_size, (batch_size,), generator=generator)
    offsets = torch.arange(block_size).unsqueeze(0)
    positions = starts[:, None] + offsets
    x = data[positions].to(device)
    y = data[positions + 1].to(device)
    return x, y


def position_angles(length, width):
    """Angle at position t for adjacent channel pair i: t / 10000**(2i/width)."""
    if width % 2:
        raise ValueError("Positional encoding requires an even width")
    inv_freq = 10000.0 ** (-torch.arange(0, width, 2, dtype=torch.float32) / width)
    return torch.outer(torch.arange(length, dtype=torch.float32), inv_freq)


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.block_size = config.block_size
        self.use_rope = config.position == "rope"
        if self.use_rope:
            angles = position_angles(config.block_size, self.head_dim)
            self.register_buffer("rope_cos", angles.cos(), persistent=False)
            self.register_buffer("rope_sin", angles.sin(), persistent=False)
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
            .view(1, 1, config.block_size, config.block_size),
            persistent=False,
        )

    def rotate(self, x):
        # (B, H, T, D/2) pairs broadcast against (T, D/2).
        t = x.size(-2)
        c, s = self.rope_cos[:t], self.rope_sin[:t]
        a, b = x[..., ::2], x[..., 1::2]
        return torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(-2)

    def forward(self, x):
        """2a: Masked multi-head attention.
        Compute scaled dot-product attention for each head. Future tokens
        must have zero attention weight. The code prepares Q, K, V and joins the heads.
        """
        batch_size, length, embedding_size = x.shape
        q, k, v = self.c_attn(x).chunk(3, dim=-1)
        # Each of q, k, v has shape (B, number of heads, T, head size).
        q, k, v = [a.reshape(batch_size, length, self.n_head, self.head_dim)
                   .transpose(1, 2) for a in (q, k, v)]
        if self.use_rope:
            q, k = self.rotate(q), self.rotate(k)
        # True means the query may attend to the key position.
        mask = self.causal_mask[:, :, :length, :length]
        # BEGIN_YOUR_CODE: 2a
        # Inputs: q, k, v, mask, self.head_dim, self.attn_dropout.
        # Compute scaled dot-product scores, mask future positions before
        # softmax, apply attention dropout, and aggregate the Value vectors.
        # Output: out (same shape as v). Do not use prebuilt attention.
        score = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        score = score.masked_fill(~mask, float("-inf"))
        attention = F.softmax(score, dim=-1)
        attention = self.attn_dropout(attention)
        out = attention @ v
        # END_YOUR_CODE: 2a
        out = out.transpose(1, 2).reshape(batch_size, length, embedding_size)
        return self.resid_dropout(self.c_proj(out))


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=1e-5)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=1e-5)
        self.mlp = MLP(config)

    def forward(self, x):
        """2b: Transformer block with Add & Norm (lecture slides 18-19)."""
        # BEGIN_YOUR_CODE: 2b
        # Inputs: x, self.attn, self.mlp, self.ln_1, self.ln_2.
        # Perform Add & Norm after attention, then after FeedForward.
        # Output: return updated embeddings (same shape as x).
        x1 = self.ln_1(x + self.attn(x))
        out = self.ln_2(x1 + self.mlp(x1))
        return out
        # END_YOUR_CODE: 2b


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        # Unembedding: map each embedding to scores for the vocabulary.
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        self.lm_head.weight = self.wte.weight
        for name, parameter in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(parameter, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

        # Initialize in baseline order so shared weights match at the same seed.
        if config.position == "sinusoidal":
            del self.wpe
            angles = position_angles(config.block_size, config.n_embd)
            pe = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2)
            # Match the initial RMS of the learned positions (std 0.02).
            self.register_buffer("fixed_pe", pe * (0.02 * math.sqrt(2)), persistent=False)
        elif config.position == "rope":
            del self.wpe  # Positions enter only through Q and K.
        elif config.position != "learned":
            raise ValueError(f"Unknown position mode: {config.position}")

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, idx):
        """2c: Predict next-token logits of shape (B, T, V), where V=512."""
        x = self.wte(idx)
        if self.config.position == "learned":
            x = x + self.wpe(torch.arange(idx.size(1), device=idx.device))
        elif self.config.position == "sinusoidal":
            x = x + self.fixed_pe[:idx.size(1)]
        x = self.drop(x)
        for f in self.blocks:
            x = f(x)
        return self.lm_head(x)
        # END_YOUR_CODE: 2c

    def num_parameters(self):
        return sum(parameter.numel() for parameter in self.parameters())

    def generate(self, idx, max_new_tokens, temperature=0.0, top_k=None, generator=None):
        return generate(self, idx, max_new_tokens, temperature, top_k, generator)


def causal_lm_loss(logits, targets):
    """2d: Cross-entropy loss for predicting the next token."""
    scores = logits.reshape(-1, logits.shape[-1])
    correct_tokens = targets.reshape(-1)
    # BEGIN_YOUR_CODE: 2d
    # Inputs: scores, correct_tokens (already aligned).
    # Output: return the mean cross-entropy loss as a scalar tensor.
    # You may use F.cross_entropy.
    loss = F.cross_entropy(scores, correct_tokens)
    return loss
    # END_YOUR_CODE: 2d


def train_step(model, optimizer, x, y, grad_clip=1.0):
    """Perform one optimizer update and return the loss as a float."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss = causal_lm_loss(logits, y)
    loss.backward()
    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return float(loss.detach().item())


def select_next_token(scores, temperature=0.0, top_k=None, generator=None):
    """Provided helper: choose the most likely token, or sample if requested."""
    if temperature == 0:
        return scores.argmax(dim=-1, keepdim=True)
    scores = scores / temperature
    if top_k is not None:
        values, indices = torch.topk(scores, min(top_k, scores.shape[-1]), dim=-1)
        scores = torch.full_like(scores, float("-inf")).scatter(-1, indices, values)
    return torch.multinomial(F.softmax(scores, dim=-1), 1, generator=generator)


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=0.0, top_k=None, generator=None):
    """2e: Generate one token at a time starting from the given prompt."""
    if max_new_tokens < 0 or temperature < 0 or (top_k is not None and top_k < 1):
        raise ValueError("Use nonnegative length/temperature and positive top_k.")
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            context = idx[:, -model.config.block_size:]
            # BEGIN_YOUR_CODE: 2e
            # Inputs: model, idx, context, select_next_token (provided above),
            # temperature, top_k, generator.
            # Predict the next token from the last position of context,
            # choose it with the helper, and append it to the full idx.
            # Output: update idx by adding one token per sequence.
            logits = model(context)
            new = select_next_token(logits[:, -1, :], temperature, top_k, generator)
            idx = torch.cat([idx, new], dim=1)
            # END_YOUR_CODE: 2e
        return idx
    finally:
        model.train(was_training)
