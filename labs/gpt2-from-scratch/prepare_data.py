"""Step 05a · 准备训练语料:把本仓库的中文精读笔记切成 token 流。

语料 = notes/*.md + 00-overview/*.md,文档之间插入 <|endoftext|>。
最后 10% 的 token 作为验证集。输出 uint16 的二进制文件(50257 < 65536)。
"""
from pathlib import Path

import numpy as np

from tokenizer import EOT, Tokenizer

LAB = Path(__file__).parent
ROOT = LAB.parents[1]


def main():
    files = sorted((ROOT / "notes").glob("*.md")) + sorted((ROOT / "00-overview").glob("*.md"))
    files = [f for f in files if not f.name.startswith("_")]  # 跳过模板
    text = f"\n{EOT}\n".join(f.read_text(encoding="utf-8") for f in files)
    tok = Tokenizer.gpt2()
    ids = np.array(tok.encode(text), dtype=np.uint16)
    n_val = len(ids) // 10
    ids[:-n_val].tofile(LAB / "data" / "train.bin")
    ids[-n_val:].tofile(LAB / "data" / "val.bin")
    print(f"{len(files)} 篇文档, {len(text):,} 字符 → {len(ids):,} tokens "
          f"(train {len(ids) - n_val:,} / val {n_val:,}), 平均 {len(text) / len(ids):.2f} 字符/token")


if __name__ == "__main__":
    main()
