#!/usr/bin/env bash
# 下载 P1 第一批 4 篇扫读论文。已存在的文件会跳过，可安全重复执行。
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/papers"
mkdir -p "$DEST"

PAPERS=(
  "P1-01_2014_glove.pdf|https://nlp.stanford.edu/pubs/glove.pdf"
  "P1-02_2015_luong-attention.pdf|https://arxiv.org/pdf/1508.04025"
  "P1-03_2018_elmo.pdf|https://arxiv.org/pdf/1802.05365"
  "P1-04_2019_gpt2.pdf|https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf"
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
    sleep 2
  else
    echo "FAIL  $name  ($url)" >&2
    rm -f "$out"
    ((fail++))
  fi
done

echo
echo "完成: 下载 $ok, 跳过 $skip, 失败 $fail (目录: $DEST)"
[[ $fail -eq 0 ]] || exit 1
