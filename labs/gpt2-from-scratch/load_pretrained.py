"""Step 03 · 把 OpenAI 官方权重装进我们自己的模型。

HF 的 model.safetensors 只是一个 {名字: 张量} 的字典。我们的模型命名与它一致,
所以加载基本是逐个 copy。唯一要处理的两件事:

  1. OpenAI 原版用 TensorFlow 写,线性层叫 Conv1D,权重形状是 (in, out);
     PyTorch 的 nn.Linear 是 (out, in)。所以 c_attn / c_proj / c_fc 要转置。
  2. `h.N.attn.bias` 不是参数,而是存成 buffer 的因果 mask 下三角矩阵,跳过。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file

from model import GPT, GPTConfig

TRANSPOSED = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")


def find_hf_snapshot(name: str) -> Path:
    """在本机 HF 缓存里找 models--{name}/snapshots/*/。"""
    hub = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
    for repo in (f"models--{name}", f"models--openai-community--{name}"):
        snaps = sorted((hub / repo / "snapshots").glob("*/model.safetensors"))
        if snaps:
            return snaps[-1].parent
    raise FileNotFoundError(f"HF 缓存里没有 {name},请用 --weights 指定 model.safetensors")


def load_gpt2(name: str = "gpt2", weights: str | Path | None = None) -> GPT:
    if weights is None:
        snap = find_hf_snapshot(name)
        weights = snap / "model.safetensors"
        hf_cfg = json.loads((snap / "config.json").read_text())
        cfg = GPTConfig(
            vocab_size=hf_cfg["vocab_size"], n_ctx=hf_cfg["n_positions"],
            n_embd=hf_cfg["n_embd"], n_head=hf_cfg["n_head"], n_layer=hf_cfg["n_layer"],
            ln_eps=hf_cfg["layer_norm_epsilon"],
        )
    else:
        cfg = GPTConfig.gpt2(name)

    sd_hf = load_file(str(weights))
    sd_hf = {k.removeprefix("transformer."): v for k, v in sd_hf.items()}

    model = GPT(cfg)
    sd = model.state_dict()
    loaded = set()
    with torch.no_grad():
        for k, v in sd_hf.items():
            if k.endswith(".attn.bias") or k.endswith(".attn.masked_bias"):
                continue  # 因果 mask buffer
            if k not in sd:
                raise KeyError(f"官方权重里有我们模型没有的参数: {k}")
            if k.endswith(TRANSPOSED):
                v = v.t()
            if v.shape != sd[k].shape:
                raise ValueError(f"{k}: 官方 {tuple(v.shape)} vs 我们 {tuple(sd[k].shape)}")
            sd[k].copy_(v)
            loaded.add(k)
    # lm_head 与 wte 共享,state_dict 里两个名字指向同一块内存
    missing = set(sd) - loaded - {"lm_head.weight"}
    if missing:
        raise KeyError(f"这些参数没有被加载: {sorted(missing)}")
    return model.eval()


if __name__ == "__main__":
    import sys

    m = load_gpt2(sys.argv[1] if len(sys.argv) > 1 else "gpt2-large")
    print(f"loaded {m.num_params() / 1e6:.1f}M params")
