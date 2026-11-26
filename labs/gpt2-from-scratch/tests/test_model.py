"""Step 02 验收:结构正确(参数量)、行为正确(因果性、loss 起点)。"""
import math

import torch

from model import GPT, GPTConfig


def tiny(**kw):
    cfg = dict(vocab_size=97, n_ctx=32, n_embd=48, n_head=4, n_layer=2)
    cfg.update(kw)
    return GPT(GPTConfig(**cfg)).eval()


def test_param_count_matches_official_124m():
    # meta device:只建形状不分配内存,数参数是瞬间的事
    with torch.device("meta"):
        model = GPT(GPTConfig.gpt2("gpt2"))
    assert model.num_params() == 124_439_808


def test_param_count_formula():
    """手推公式:embedding + 每层 12d² + 13d + 最后一层 LN。"""
    V, P, d, L = 50257, 1024, 768, 12
    per_layer = 12 * d * d + 13 * d
    assert V * d + P * d + L * per_layer + 2 * d == 124_439_808


def test_weight_tying():
    m = tiny()
    assert m.lm_head.weight.data_ptr() == m.wte.weight.data_ptr()


def test_output_shapes():
    m = tiny()
    idx = torch.randint(0, 97, (3, 10))
    logits, loss, presents = m(idx, targets=idx)
    assert logits.shape == (3, 10, 97)
    assert loss.ndim == 0
    assert len(presents) == 2 and presents[0][0].shape == (3, 4, 10, 12)


def test_causal_future_tokens_do_not_leak():
    """改动第 t 个 token,不应影响 t 之前任何位置的 logits。"""
    torch.manual_seed(0)
    m = tiny()
    a = torch.randint(0, 97, (1, 16))
    b = a.clone()
    b[0, 10:] = (b[0, 10:] + 1) % 97
    la, _, _ = m(a)
    lb, _, _ = m(b)
    assert torch.allclose(la[0, :10], lb[0, :10], atol=1e-6)
    assert not torch.allclose(la[0, 10:], lb[0, 10:])


def test_initial_loss_is_log_vocab():
    """随机初始化时预测应接近均匀分布,loss ≈ ln(V)。偏离太多说明初始化有问题。"""
    torch.manual_seed(0)
    m = tiny(vocab_size=1000, n_embd=64)
    seq = torch.randint(0, 1000, (4, 33))
    idx, targets = seq[:, :-1], seq[:, 1:]   # 目标是"下一个" token,要错开一位
    _, loss, _ = m(idx, targets=targets)
    assert abs(loss.item() - math.log(1000)) < 0.3


def test_forgetting_to_shift_targets_gives_suspiciously_low_loss():
    """反例:targets 没错位(=idx)时,权重共享让模型"抄输入"就能拿低 loss。

    这是初学者最常见的 bug —— loss 一开始就很低、训练看似很顺,实际在学恒等映射。
    """
    torch.manual_seed(0)
    m = tiny(vocab_size=1000, n_embd=64)
    idx = torch.randint(0, 1000, (4, 32))
    _, loss, _ = m(idx, targets=idx)
    assert loss.item() < math.log(1000) - 0.5
