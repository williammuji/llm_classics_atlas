"""Step 01 验收:手写 tokenizer 与 HF 官方实现逐 token 一致。"""
import pytest

from conftest import DATA, needs_vocab
from tokenizer import Tokenizer, bytes_to_unicode, train_bpe

SAMPLES = [
    "Hello world",
    "  leading spaces and trailing   ",
    "I'm sure they'll say it's fine, aren't they?",
    "Numbers: 3.14159, 2024年11月, 1,000,000",
    "你好,世界!大语言模型是怎么一步步来的?",
    "emoji 🤖🚀 and mixed 中English文",
    "tabs\tand\nnewlines\n\n\nend",
    "<|endoftext|>special in the middle<|endoftext|>",
    "def f(x):\n    return x ** 2  # code",
    "",
]


def test_bytes_to_unicode_is_bijection():
    m = bytes_to_unicode()
    assert len(m) == 256 and len(set(m.values())) == 256
    assert m[ord(" ")] == "Ġ" and m[ord("\n")] == "Ċ"


@pytest.fixture(scope="module")
def tok():
    return Tokenizer.gpt2(DATA)


@pytest.fixture(scope="module")
def hf_tok():
    """参考答案:HF 的 Rust tokenizer,按 GPT-2 的方式组装(byte-level 预分词 + BPE)。"""
    tk = pytest.importorskip("tokenizers")
    t = tk.Tokenizer(tk.models.BPE.from_file(str(DATA / "vocab.json"), str(DATA / "merges.txt")))
    t.pre_tokenizer = tk.pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.add_special_tokens(["<|endoftext|>"])
    return t


@needs_vocab
@pytest.mark.parametrize("text", SAMPLES)
def test_matches_hf(tok, hf_tok, text):
    assert tok.encode(text) == hf_tok.encode(text).ids


@needs_vocab
@pytest.mark.parametrize("text", SAMPLES)
def test_roundtrip(tok, text):
    assert tok.decode(tok.encode(text)) == text


@needs_vocab
def test_special_token(tok):
    ids = tok.encode("a<|endoftext|>b")
    assert ids[1] == 50256 and tok.vocab_size == 50257
    assert 50256 not in tok.encode("a<|endoftext|>b", allow_special=False)


def test_train_bpe_learns_frequent_pairs():
    vocab, merges = train_bpe("low lower lowest " * 50 + "newer wider", vocab_size=256 + 10)
    assert len(vocab) == 266
    # 最高频的 pair 一定最先被合并:"lo"/"ow" 或带空格前缀的 "Ġl"
    assert merges[0] in {("l", "o"), ("o", "w"), ("Ġ", "l")}
    # 用学到的 merges 构造 tokenizer,依然可以无损往返
    t = Tokenizer(vocab, merges)
    s = "lowest newer"
    assert t.decode(t.encode(s)) == s
    assert len(t.encode(s)) < len(s.encode())
