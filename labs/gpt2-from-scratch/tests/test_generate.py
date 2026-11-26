"""Step 04 验收:KV cache 只是加速,不能改变结果;采样策略各自满足定义。"""
import torch

from generate import generate, sample_next
from model import GPT, GPTConfig


def tiny():
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=97, n_ctx=64, n_embd=48, n_head=4, n_layer=3)).eval()


def test_kv_cache_logits_equal_full_forward():
    m = tiny()
    idx = torch.randint(0, 97, (2, 20))
    full, _, _ = m(idx)
    # 先喂前 12 个,再一个一个喂剩下的
    logits, _, past = m(idx[:, :12])
    steps = [logits]
    for t in range(12, 20):
        logits, _, past = m(idx[:, t:t + 1], past=past)
        steps.append(logits)
    assert torch.allclose(full, torch.cat(steps, dim=1), atol=1e-5)


def test_greedy_generation_same_with_and_without_cache():
    m = tiny()
    idx = torch.randint(0, 97, (2, 5))
    a = generate(m, idx, 30, temperature=0, use_cache=True)
    b = generate(m, idx, 30, temperature=0, use_cache=False)
    assert torch.equal(a, b)


def test_generation_past_context_window():
    """生成长度超过 n_ctx 时,cache 版要正确地滑动窗口,不能崩。"""
    m = tiny()
    out = generate(m, torch.zeros(1, 1, dtype=torch.long), 80, temperature=0)
    assert out.shape == (1, 81)


def test_top_k_only_samples_from_top_k():
    logits = torch.tensor([[5.0, 4.0, 3.0, -1.0, -2.0]])
    g = torch.Generator().manual_seed(0)
    seen = {sample_next(logits, 1.0, top_k=2, generator=g).item() for _ in range(200)}
    assert seen == {0, 1}


def test_top_p_keeps_smallest_nucleus():
    probs = torch.tensor([[0.5, 0.3, 0.15, 0.05]])
    g = torch.Generator().manual_seed(0)
    seen = {sample_next(probs.log(), 1.0, top_p=0.75, generator=g).item() for _ in range(300)}
    assert seen == {0, 1}  # 0.5 不够 0.75,0.5+0.3 刚超过 → 保留前两个


def test_temperature_zero_is_argmax():
    logits = torch.randn(4, 50)
    assert torch.equal(sample_next(logits, 0.0).squeeze(1), logits.argmax(-1))
