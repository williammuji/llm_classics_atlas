"""Step 03 验收:装上官方权重后,与 HF GPT2LMHeadModel 逐 logit 对齐。

这是整个 lab 最硬的一条标准:只要 tokenizer、结构、初始化之外的任何一个细节写错
(GELU 版本、LN eps、转置、mask、位置编码……),最大误差都会远超 1e-4。
默认用本机缓存里能找到的第一个尺寸;可用环境变量 GPT2_MODEL 指定。
"""
import os

import pytest
import torch

from conftest import DATA, HAS_VOCAB
from load_pretrained import find_hf_snapshot, load_gpt2


def _pick_model():
    names = [os.environ["GPT2_MODEL"]] if "GPT2_MODEL" in os.environ else ["gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"]
    for n in names:
        try:
            find_hf_snapshot(n)
            return n
        except FileNotFoundError:
            continue
    return None


MODEL = _pick_model()
pytestmark = pytest.mark.skipif(MODEL is None, reason="本机 HF 缓存里没有任何 GPT-2 权重")


@pytest.fixture(scope="module")
def ours():
    return load_gpt2(MODEL)


@pytest.fixture(scope="module")
def theirs():
    transformers = pytest.importorskip("transformers")
    return transformers.GPT2LMHeadModel.from_pretrained(str(find_hf_snapshot(MODEL))).eval()


@pytest.fixture(scope="module")
def prompt_ids():
    if HAS_VOCAB:
        from tokenizer import Tokenizer
        return torch.tensor([Tokenizer.gpt2(DATA).encode("Hello, I'm a language model, and today I will explain how attention works.")])
    return torch.randint(0, 50257, (1, 20), generator=torch.Generator().manual_seed(0))


@torch.no_grad()
def test_logits_match_hf(ours, theirs, prompt_ids):
    a, _, _ = ours(prompt_ids)
    b = theirs(prompt_ids).logits
    diff = (a - b).abs().max().item()
    print(f"\n[{MODEL}] max |Δlogit| = {diff:.2e}")
    assert diff < 1e-3
    assert torch.equal(a.argmax(-1), b.argmax(-1))


@torch.no_grad()
def test_next_token_is_sensible(ours):
    if not HAS_VOCAB:
        pytest.skip("需要词表")
    from tokenizer import Tokenizer
    tok = Tokenizer.gpt2(DATA)
    ids = torch.tensor([tok.encode("The capital of France is the city of")])
    logits, _, _ = ours(ids)
    assert tok.decode([logits[0, -1].argmax().item()]) == " Paris"
