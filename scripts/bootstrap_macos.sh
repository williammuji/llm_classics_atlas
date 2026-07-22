#!/usr/bin/env bash
# 初始化/修复 LLM Classics Atlas 目录结构(幂等,可重复执行)。
# 用途:在新机器上克隆或复制本项目后,补齐空目录。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

DIRS=(
  00-overview
  01-foundations
  02-seq2seq-attention
  03-transformer-pretraining
  04-scaling
  05-alignment-reasoning
  06-rag-agents
  07-open-models-efficiency
  08-systems
  09-frontier-watch
  notes
  papers
  assets/figures
  assets/diagrams
  slides
  references
  scripts
)

for d in "${DIRS[@]}"; do
  mkdir -p "$d"
done

# 空目录放 .gitkeep,便于纳入 git
for d in 01-foundations 02-seq2seq-attention 03-transformer-pretraining \
         04-scaling 05-alignment-reasoning 06-rag-agents \
         07-open-models-efficiency 08-systems 09-frontier-watch \
         papers slides assets/figures assets/diagrams; do
  [[ -n "$(ls -A "$d" 2>/dev/null)" ]] || touch "$d/.gitkeep"
done

# papers/ 中的 PDF 不入 git
if [[ ! -f .gitignore ]]; then
  cat > .gitignore <<'EOF'
papers/*.pdf
.DS_Store
EOF
fi

echo "目录结构就绪: $ROOT"
