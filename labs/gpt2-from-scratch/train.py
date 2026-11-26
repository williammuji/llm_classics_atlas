"""Step 05b · 从零训练一个小 GPT。

训练循环的五个零件:
  1. 取 batch:从 token 流里随机截 ctx+1 长的片段,x = 前 ctx 个,y = 后 ctx 个(错开一位)。
  2. 前向 + 交叉熵 loss。
  3. 反向 + 梯度裁剪(防止偶发的大梯度把参数打飞)。
  4. AdamW:只对矩阵做 weight decay,bias / LayerNorm / 不做。
  5. 学习率:线性 warmup → cosine 衰减到 min_lr。

先跑 --overfit-one-batch:同一个 batch 反复训练,loss 应该迅速接近 0。
降不下去就说明模型或训练循环有 bug,这时不必再跑完整训练。
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from generate import generate, pick_device
from model import GPT, GPTConfig

LAB = Path(__file__).parent


def get_batch(data: np.ndarray, batch: int, ctx: int, device: str, gen: np.random.Generator):
    ix = gen.integers(0, len(data) - ctx - 1, size=batch)
    x = torch.from_numpy(np.stack([data[i:i + ctx] for i in ix]).astype(np.int64))
    y = torch.from_numpy(np.stack([data[i + 1:i + 1 + ctx] for i in ix]).astype(np.int64))
    return x.to(device), y.to(device)


def lr_at(step: int, args) -> float:
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress))


def make_optimizer(model: GPT, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay = [p for p in model.parameters() if p.dim() >= 2]    # Linear / Embedding 的矩阵
    no_decay = [p for p in model.parameters() if p.dim() < 2]  # bias、LayerNorm
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95),
    )


@torch.no_grad()
def estimate_loss(model: GPT, data: np.ndarray, args, gen: np.random.Generator) -> float:
    model.eval()
    losses = [model(*get_batch(data, args.batch, args.ctx, args.device, gen))[1].item() for _ in range(args.eval_iters)]
    model.train()
    return float(np.mean(losses))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--n-embd", type=int, default=256)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-iters", type=int, default=20)
    ap.add_argument("--overfit-one-batch", action="store_true")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default=pick_device())
    ap.add_argument("--out", default=str(LAB / "out"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    gen = np.random.default_rng(args.seed)
    train = np.fromfile(LAB / "data" / "train.bin", dtype=np.uint16)
    val = np.fromfile(LAB / "data" / "val.bin", dtype=np.uint16)

    cfg = GPTConfig(n_ctx=args.ctx, n_embd=args.n_embd, n_head=args.n_head,
                    n_layer=args.n_layer, dropout=0.0 if args.overfit_one_batch else args.dropout)
    model = GPT(cfg).to(args.device)
    opt = make_optimizer(model, args.lr, args.weight_decay)
    print(f"model {model.num_params() / 1e6:.2f}M params | train {len(train):,} tok | val {len(val):,} tok | {args.device}")

    if args.overfit_one_batch:
        # 小 batch(4×64 个 token)才能在 200 步内背下来;太大时 loss 降得慢,容易误判成 bug
        x, y = get_batch(train, 4, min(64, args.ctx), args.device, gen)
        for step in range(200):
            _, loss, _ = model(x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 20 == 0 or step == 199:
                print(f"step {step:3d} | loss {loss.item():.4f}")
        assert loss.item() < 0.5, "单 batch 都学不会,先检查模型和训练循环"
        print("overfit-one-batch 通过 ✓")
        return

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    log = open(out / "log.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["step", "lr", "train_loss", "val_loss"])
    best_val, t0 = float("inf"), time.time()
    model.train()
    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            tr, va = estimate_loss(model, train, args, gen), estimate_loss(model, val, args, gen)
            writer.writerow([step, f"{lr_at(step, args):.6f}", f"{tr:.4f}", f"{va:.4f}"])
            log.flush()
            flag = ""
            if va < best_val:
                best_val, flag = va, " *"
                torch.save({"cfg": asdict(cfg), "model": model.state_dict(), "step": step, "val_loss": va}, out / "ckpt.pt")
            print(f"step {step:5d} | lr {lr_at(step, args):.2e} | train {tr:.3f} | val {va:.3f}{flag} | {time.time() - t0:.0f}s")
        if step == args.steps:
            break

        for g in opt.param_groups:
            g["lr"] = lr_at(step, args)
        x, y = get_batch(train, args.batch, args.ctx, args.device, gen)
        _, loss, _ = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
    log.close()

    # 用最好的 checkpoint 写一段样例
    from tokenizer import Tokenizer
    tok = Tokenizer.gpt2()
    model.load_state_dict(torch.load(out / "ckpt.pt", map_location=args.device)["model"])
    idx = torch.tensor([tok.encode("Transformer 的核心")], device=args.device)
    print("-" * 60)
    print(tok.decode(generate(model, idx, 120, temperature=0.8, top_k=50)[0].tolist()))
    print(f"best val loss {best_val:.3f} → checkpoint {out / 'ckpt.pt'}")


if __name__ == "__main__":
    main()
