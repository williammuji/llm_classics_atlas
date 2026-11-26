"""Step 04 · 采样与 KV cache。

自回归生成就是一个循环:喂进序列 → 取最后一个位置的 logits → 选一个 token → 拼回去。

  * 选 token 的策略:greedy(temperature=0)、temperature、top-k、top-p。
  * KV cache:每层的 K、V 只和"之前的 token"有关,算过一次就存起来。
    之后每步只需把 1 个新 token 送进模型,而不是整段重算。
"""
from __future__ import annotations

import argparse
import time

import torch

from model import GPT, GPTConfig


def sample_next(logits: torch.Tensor, temperature: float = 1.0, top_k: int | None = None,
                top_p: float | None = None, generator: torch.Generator | None = None) -> torch.Tensor:
    """logits: (B, V) → 下一个 token (B, 1)。"""
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature                       # T<1 更尖锐、更保守;T>1 更平、更发散
    if top_k is not None:
        kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None:                               # nucleus:保留累计概率刚超过 p 的最小集合
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        cum = sorted_logits.softmax(-1).cumsum(-1)
        drop = cum - sorted_logits.softmax(-1) > top_p  # 去掉"前面已经够 p 了"的尾巴,至少保留 1 个
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
    probs = logits.softmax(dim=-1)
    return torch.multinomial(probs, 1, generator=generator)


@torch.no_grad()
def generate(model: GPT, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
             top_k: int | None = None, top_p: float | None = None, use_cache: bool = True,
             eos_id: int | None = None, generator: torch.Generator | None = None) -> torch.Tensor:
    model.eval()
    past = None
    for _ in range(max_new_tokens):
        if use_cache and past is not None:
            inp = idx[:, -1:]                                   # 只喂最新的 1 个 token
        else:
            inp = idx[:, -model.cfg.n_ctx:]                     # 无 cache:每步整段重算
        if use_cache and past is not None and past[0][0].size(2) >= model.cfg.n_ctx:
            past, inp = None, idx[:, -model.cfg.n_ctx:]         # 超出上下文窗口:丢掉 cache 重算
        logits, _, presents = model(inp, past=past)
        past = presents if use_cache else None
        nxt = sample_next(logits[:, -1, :], temperature, top_k, top_p, generator)
        idx = torch.cat([idx, nxt], dim=1)
        if eos_id is not None and (nxt == eos_id).all():
            break
    return idx


def load_checkpoint(path: str, device: str = "cpu") -> GPT:
    ckpt = torch.load(path, map_location=device)
    model = GPT(GPTConfig(**ckpt["cfg"]))
    model.load_state_dict(ckpt["model"])
    return model.eval()


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2", help="HF 缓存里的官方尺寸:gpt2 / gpt2-medium / gpt2-large / gpt2-xl")
    ap.add_argument("--weights", help="直接指定 model.safetensors 路径")
    ap.add_argument("--ckpt", help="train.py 产出的 checkpoint;给了就不加载官方权重")
    ap.add_argument("--prompt", default="The meaning of life is")
    ap.add_argument("--max-new-tokens", type=int, default=50)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--num-samples", type=int, default=1)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=pick_device())
    args = ap.parse_args()

    from tokenizer import Tokenizer
    tok = Tokenizer.gpt2()
    if args.ckpt:
        model = load_checkpoint(args.ckpt)
    else:
        from load_pretrained import load_gpt2
        model = load_gpt2(args.model, args.weights)
    model.to(args.device)

    g = torch.Generator(device=args.device).manual_seed(args.seed)
    idx = torch.tensor([tok.encode(args.prompt)] * args.num_samples, device=args.device)
    t0 = time.time()
    out = generate(model, idx, args.max_new_tokens, args.temperature, args.top_k, args.top_p,
                   use_cache=not args.no_cache, eos_id=tok.eot_id, generator=g)
    dt = time.time() - t0
    for row in out.tolist():
        print("-" * 60)
        print(tok.decode(row))
    n = (out.size(1) - idx.size(1)) * out.size(0)
    print("-" * 60)
    print(f"{n} tokens in {dt:.2f}s ({n / dt:.1f} tok/s, cache={'off' if args.no_cache else 'on'}, {args.device})")


if __name__ == "__main__":
    main()
