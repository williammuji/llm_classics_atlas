"""Step 02 · 手写 GPT-2。

整体结构(Pre-LN Transformer decoder):

    x = wte[idx] + wpe[pos]
    for each block:
        x = x + Attn(LN(x))        # 先 LayerNorm 再进子层,残差走"高速公路"
        x = x + MLP(LN(x))
    logits = LN_f(x) @ wte.T       # 输出层与输入 embedding 共享权重

命名刻意与 OpenAI 原版 / HF 保持一致(wte, wpe, h.N.attn.c_attn ...),
这样 step-03 加载官方权重时几乎是一一对应。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 50257   # 50000 次 merge + 256 个字节 + 1 个 <|endoftext|>
    n_ctx: int = 1024         # 最大上下文长度(位置 embedding 的行数)
    n_embd: int = 768
    n_head: int = 12
    n_layer: int = 12
    dropout: float = 0.0
    ln_eps: float = 1e-5

    # 四种官方尺寸,结构完全相同
    @classmethod
    def gpt2(cls, name: str = "gpt2") -> "GPTConfig":
        sizes = {
            "gpt2": dict(n_layer=12, n_head=12, n_embd=768),          # 124M
            "gpt2-medium": dict(n_layer=24, n_head=16, n_embd=1024),  # 350M
            "gpt2-large": dict(n_layer=36, n_head=20, n_embd=1280),   # 774M
            "gpt2-xl": dict(n_layer=48, n_head=25, n_embd=1600),      # 1558M
        }
        return cls(**sizes[name])


KVCache = tuple[torch.Tensor, torch.Tensor]  # (k, v),形状都是 (B, n_head, T_past, head_dim)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)  # 一次矩阵乘同时算出 Q、K、V
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd)      # 多头拼回去后的输出投影
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, past: KVCache | None = None) -> tuple[torch.Tensor, KVCache]:
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        # (B, T, C) → (B, n_head, T, head_dim):每个头独立做注意力
        q, k, v = (t.view(B, T, self.n_head, self.head_dim).transpose(1, 2) for t in (q, k, v))

        if past is not None:  # KV cache:把历史的 K、V 接在前面,新 token 只算自己的 Q
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        T_past = k.size(2) - T

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)          # (B, h, T, T_past+T)
        # 因果 mask:第 i 个新 token(绝对位置 T_past+i)只能看见位置 ≤ T_past+i 的 key
        mask = torch.ones(T, T_past + T, dtype=torch.bool, device=x.device).tril(diagonal=T_past)
        att = att.masked_fill(~mask, float("-inf"))
        att = self.attn_drop(F.softmax(att, dim=-1))
        y = att @ v                                                          # (B, h, T, head_dim)
        y = y.transpose(1, 2).contiguous().view(B, T, C)                     # 多头拼接
        return self.resid_drop(self.c_proj(y)), (k, v)


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # GPT-2 用的是 GELU 的 tanh 近似(HF 里叫 gelu_new),用精确版 logits 会差 ~1e-3
        return self.drop(self.c_proj(F.gelu(self.c_fc(x), approximate="tanh")))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd, eps=cfg.ln_eps)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd, eps=cfg.ln_eps)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, past: KVCache | None = None) -> tuple[torch.Tensor, KVCache]:
        a, present = self.attn(self.ln_1(x), past)
        x = x + a
        x = x + self.mlp(self.ln_2(x))
        return x, present


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)  # token embedding
        self.wpe = nn.Embedding(cfg.n_ctx, cfg.n_embd)       # 可学习的绝对位置 embedding
        self.drop = nn.Dropout(cfg.dropout)
        self.h = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd, eps=cfg.ln_eps)  # GPT-2 相比 GPT-1 新增的最后一层 LN
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight                 # 权重共享:省 38M 参数(124M 配置)
        self.apply(self._init_weights)
        # GPT-2 论文:残差路径上的输出投影按 1/sqrt(N) 缩放,N = 残差相加次数 = 2 * n_layer
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())  # parameters() 对共享权重只算一次

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        past: list[KVCache] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[KVCache]]:
        B, T = idx.shape
        T_past = past[0][0].size(2) if past else 0
        assert T_past + T <= self.cfg.n_ctx, f"序列长度 {T_past + T} 超过 n_ctx={self.cfg.n_ctx}"
        pos = torch.arange(T_past, T_past + T, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos))
        presents = []
        for i, block in enumerate(self.h):
            x, present = block(x, past[i] if past else None)
            presents.append(present)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            # 语言模型的目标:每个位置预测下一个 token,用交叉熵
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1)
        return logits, loss, presents
