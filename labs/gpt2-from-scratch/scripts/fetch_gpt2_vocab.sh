#!/usr/bin/env bash
# 下载 OpenAI GPT-2 的 BPE 词表(vocab.json ~1.0MB, merges.txt ~456KB)。
# 只用来验证我们手写的 tokenizer,以及让预训练权重能读写文本。
set -euo pipefail
cd "$(dirname "$0")/../data"
base=https://huggingface.co/openai-community/gpt2/resolve/main
for f in vocab.json merges.txt; do
  [ -s "$f" ] && { echo "已存在 $f"; continue; }
  curl -sSLf -o "$f" "$base/$f"
  echo "下载 $f"
done
