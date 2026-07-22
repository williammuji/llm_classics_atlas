#!/usr/bin/env bash
# 下载全部 19 篇 P0 核心论文 PDF 到 papers/ 目录。
# 已存在的文件会跳过,可安全重复执行。
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/papers"
mkdir -p "$DEST"

# 文件名|URL
PAPERS=(
  "P0-01_2003_nnlm.pdf|https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf"
  "P0-02_2013_word2vec.pdf|https://arxiv.org/pdf/1301.3781"
  "P0-03_2014_seq2seq.pdf|https://arxiv.org/pdf/1409.3215"
  "P0-04_2015_bahdanau-attention.pdf|https://arxiv.org/pdf/1409.0473"
  "P0-05_2017_transformer.pdf|https://arxiv.org/pdf/1706.03762"
  "P0-06_2018_gpt1.pdf|https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf"
  "P0-07_2018_bert.pdf|https://arxiv.org/pdf/1810.04805"
  "P0-08_2019_t5.pdf|https://arxiv.org/pdf/1910.10683"
  "P0-09_2020_scaling-laws.pdf|https://arxiv.org/pdf/2001.08361"
  "P0-10_2020_gpt3.pdf|https://arxiv.org/pdf/2005.14165"
  "P0-11_2022_chinchilla.pdf|https://arxiv.org/pdf/2203.15556"
  "P0-12_2022_instructgpt.pdf|https://arxiv.org/pdf/2203.02155"
  "P0-13_2022_cot.pdf|https://arxiv.org/pdf/2201.11903"
  "P0-14_2023_dpo.pdf|https://arxiv.org/pdf/2305.18290"
  "P0-15_2025_deepseek-r1.pdf|https://arxiv.org/pdf/2501.12948"
  "P0-16_2020_rag.pdf|https://arxiv.org/pdf/2005.11401"
  "P0-17_2022_react.pdf|https://arxiv.org/pdf/2210.03629"
  "P0-18_2023_llama.pdf|https://arxiv.org/pdf/2302.13971"
  "P0-19_2024_deepseek-v3.pdf|https://arxiv.org/pdf/2412.19437"
)

ok=0; skip=0; fail=0
for entry in "${PAPERS[@]}"; do
  name="${entry%%|*}"
  url="${entry#*|}"
  out="$DEST/$name"
  if [[ -s "$out" ]]; then
    echo "skip  $name (已存在)"
    ((skip++))
    continue
  fi
  echo "fetch $name"
  if curl -fSL --retry 3 --connect-timeout 15 -o "$out" "$url"; then
    ((ok++))
    sleep 2   # 对 arXiv 温柔一点
  else
    echo "FAIL  $name  ($url)" >&2
    rm -f "$out"
    ((fail++))
  fi
done

echo
echo "完成: 下载 $ok, 跳过 $skip, 失败 $fail (目录: $DEST)"
[[ $fail -eq 0 ]] || exit 1
