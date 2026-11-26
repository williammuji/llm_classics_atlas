"""Step 01 · 手写 GPT-2 的 byte-level BPE tokenizer。

三件事:
  1. 预分词:用正则把文本切成"词"(BPE 不会跨词合并)。
  2. 字节 → 可见字符:把 UTF-8 的 256 个字节映射成 256 个可打印的 unicode 字符,
     这样任何文本(中文、emoji、乱码)都不会出现 <unk>。
  3. BPE 合并:按 merges.txt 的优先级反复合并相邻 pair,直到不能再合并。

另外附一个 train_bpe(),演示 merges.txt 本身是怎么从语料里"数"出来的。
"""
from __future__ import annotations

import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import regex as re

# GPT-2 原版预分词正则:缩写 / 字母串 / 数字串 / 标点串 / 空白
GPT2_SPLIT_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
EOT = "<|endoftext|>"


@lru_cache()
def bytes_to_unicode() -> dict[int, str]:
    """0..255 → 可打印字符。可打印的字节保持原样,其余平移到 256 之后。

    例:空格 0x20 → 'Ġ'(U+0120),换行 0x0A → 'Ċ'。这就是词表里满屏 Ġ 的来历。
    """
    keep = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    mapping, n = {}, 0
    for b in range(256):
        if b in keep:
            mapping[b] = chr(b)
        else:
            mapping[b] = chr(256 + n)
            n += 1
    return mapping


def get_pairs(word: tuple[str, ...]) -> set[tuple[str, str]]:
    return {(word[i], word[i + 1]) for i in range(len(word) - 1)}


class Tokenizer:
    def __init__(self, encoder: dict[str, int], merges: list[tuple[str, str]], special_tokens: dict[str, int] | None = None):
        self.encoder = encoder                       # token 字符串 → id
        self.decoder = {v: k for k, v in encoder.items()}
        self.bpe_ranks = {pair: i for i, pair in enumerate(merges)}  # 越早学到的 merge 优先级越高
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self.pat = re.compile(GPT2_SPLIT_PATTERN)
        self.special_tokens = special_tokens or {}
        for tok, idx in self.special_tokens.items():
            self.decoder[idx] = tok
        self.cache: dict[str, list[str]] = {}

    # ---------- 加载 ----------
    @classmethod
    def from_files(cls, vocab_path: str | Path, merges_path: str | Path) -> "Tokenizer":
        encoder = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
        lines = Path(merges_path).read_text(encoding="utf-8").split("\n")
        merges = [tuple(line.split()) for line in lines[1:] if line.strip()]  # 第一行是 #version
        special = {EOT: encoder[EOT]} if EOT in encoder else {}
        return cls(encoder, merges, special)

    @classmethod
    def gpt2(cls, data_dir: str | Path | None = None) -> "Tokenizer":
        d = Path(data_dir) if data_dir else Path(__file__).parent / "data"
        return cls.from_files(d / "vocab.json", d / "merges.txt")

    @property
    def vocab_size(self) -> int:
        return len(self.decoder)

    @property
    def eot_id(self) -> int | None:
        return self.special_tokens.get(EOT)

    # ---------- 核心:对一个"词"做 BPE ----------
    def bpe(self, token: str) -> list[str]:
        if token in self.cache:
            return self.cache[token]
        word = tuple(token)  # 从单字节字符开始
        while len(word) > 1:
            pairs = get_pairs(word)
            # 找优先级最高(rank 最小)的 pair;都不在表里就结束
            best = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
            if best not in self.bpe_ranks:
                break
            first, second = best
            new_word, i = [], 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
        self.cache[token] = list(word)
        return list(word)

    def _encode_ordinary(self, text: str) -> list[int]:
        ids = []
        for piece in self.pat.findall(text):
            mapped = "".join(self.byte_encoder[b] for b in piece.encode("utf-8"))
            ids.extend(self.encoder[t] for t in self.bpe(mapped))
        return ids

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        """allow_special=True 时,文本里的 <|endoftext|> 会被编码成一个特殊 id。"""
        if not allow_special or not self.special_tokens:
            return self._encode_ordinary(text)
        pattern = "(" + "|".join(re.escape(s) for s in self.special_tokens) + ")"
        ids = []
        for part in re.split(pattern, text):
            if part in self.special_tokens:
                ids.append(self.special_tokens[part])
            elif part:
                ids.extend(self._encode_ordinary(part))
        return ids

    def decode(self, ids: list[int]) -> str:
        text = "".join(self.decoder[i] for i in ids)
        raw = bytearray(self.byte_decoder[c] for c in text if c in self.byte_decoder)
        # 单个 token 可能只是半个汉字,解码时用 replace 而不是报错
        out = raw.decode("utf-8", errors="replace")
        return out


def train_bpe(text: str, vocab_size: int) -> tuple[dict[str, int], list[tuple[str, str]]]:
    """从语料"数"出 merges:每轮把出现次数最多的相邻 pair 合并成新 token。

    这是教学版(每轮全量重数,O(merges × 词数)),足以说明原理;
    工业实现会增量维护 pair 计数。
    """
    assert vocab_size >= 256
    byte_encoder = bytes_to_unicode()
    pat = re.compile(GPT2_SPLIT_PATTERN)
    words = Counter(
        tuple(byte_encoder[b] for b in piece.encode("utf-8")) for piece in pat.findall(text)
    )
    vocab = {byte_encoder[b]: i for i, b in enumerate(range(256))}
    merges: list[tuple[str, str]] = []
    while len(vocab) < vocab_size:
        pair_counts: Counter = Counter()
        for word, freq in words.items():
            for i in range(len(word) - 1):
                pair_counts[word[i], word[i + 1]] += freq
        if not pair_counts:
            break
        best = max(pair_counts, key=pair_counts.get)
        merges.append(best)
        vocab[best[0] + best[1]] = len(vocab)
        new_words: Counter = Counter()
        for word, freq in words.items():
            merged, i = [], 0
            while i < len(word):
                if i < len(word) - 1 and (word[i], word[i + 1]) == best:
                    merged.append(word[i] + word[i + 1])
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            new_words[tuple(merged)] += freq
        words = new_words
    return vocab, merges


if __name__ == "__main__":
    tok = Tokenizer.gpt2()
    s = "Hello world! 你好,世界。GPT-2 doesn't use <unk>.<|endoftext|>"
    ids = tok.encode(s)
    print(ids)
    print([tok.decoder[i] for i in ids])
    assert tok.decode(ids) == s
    print("roundtrip ok")
