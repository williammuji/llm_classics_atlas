# LLM Classics Atlas

一张能够持续扩展、统一归纳,并最终转成公司培训幻灯片的 **LLM 经典论文地图**。
不是论文收藏夹——**不胜在多,而胜在精**。

## 目标

1. 按演进主线精读 LLM 历史上的经典论文(19 篇 P0 + 选读 P1)。
2. 用统一的九字段结构为每篇论文产出中文精读笔记和一张原创讲解图。
3. 最终压缩为约 30 页 slides,作为公司内面向应届毕业生的 LLM 历史分享。

## 入口

| 文件 | 用途 |
|------|------|
| [00-overview/LLM经典论文演进史.md](00-overview/LLM经典论文演进史.md) | **主文档**:九个阶段 + 全部 P0 论文卡片 |
| [00-overview/12周阅读计划.md](00-overview/12周阅读计划.md) | 逐周精读安排与产出清单 |
| [references/paper_manifest.csv](references/paper_manifest.csv) | 全部论文清单(分级/链接/阅读状态) |
| [notes/_paper-note-template.md](notes/_paper-note-template.md) | 精读笔记统一模板 |

## 当前进度

**19 / 19 篇 P0 已全部精读**。每篇均已完成统一九字段中文笔记;16 张可编辑 SVG 与 1600×900 PNG 原创讲解图覆盖全部 19 篇(3 张一图双用)。最后完成:

- [ReAct](notes/2022-react.md) · [Agent 闭环原创图](assets/figures/2022-react-loop.png)
- [LLaMA](notes/2023-llama.md) · [数据与规模原创图](assets/figures/2023-llama-data-scale.png)
- [DeepSeek-V3](notes/2024-deepseek-v3.md) · [算法系统协同原创图](assets/figures/2024-deepseek-v3-codesign.png)
- [DeepSeek-R1](notes/2025-deepseek-r1.md) · [R1 演化原创图](assets/figures/2025-deepseek-r1-evolution.png)

P0 主线闭环。**约 37 页分享 slides 已交付**:[slides/LLM经典论文分享.md](slides/LLM经典论文分享.md)(Marp 源文件,含演讲者备注,可一键导出 PPTX/PDF,详见 [slides/README.md](slides/README.md))。

**P1 扫读进度:4 / 29**。第一批已完成:[GloVe](notes/2014-glove-p1.md) · [Luong Attention](notes/2015-luong-attention-p1.md) · [ELMo](notes/2018-elmo-p1.md) · [GPT-2](notes/2019-gpt2-p1.md)。状态列使用 `skimmed`,与 P0 的 `read` 区分。

分享稿未精简；Transformer 阶段新增 QKV 手推、Multi-head/Mask/Cross-attention、并行/路径/复杂度三页专题，更新后约 37 页。

## 目录结构

```
llm_classics_atlas/
├── README.md
├── 00-overview/            # 主文档 + 12 周计划
├── 01-foundations/         # 神经语言模型与词向量
├── 02-seq2seq-attention/   # Seq2Seq 与 Attention
├── 03-transformer-pretraining/  # Transformer / GPT-1 / BERT / T5
├── 04-scaling/             # GPT-3 / Scaling Laws / Chinchilla
├── 05-alignment-reasoning/ # InstructGPT / CoT / DPO / DeepSeek-R1
├── 06-rag-agents/          # RAG / ReAct / 工具使用
├── 07-open-models-efficiency/   # LLaMA / DeepSeek-V3 / LoRA / MoE
├── 08-systems/             # Megatron / ZeRO / FlashAttention / vLLM
├── 09-frontier-watch/      # P2:2025–2026 前沿观察(滚动更新)
├── notes/                  # 每篇论文一份精读笔记
├── papers/                 # 论文 PDF(脚本下载,不入 git)
├── assets/figures/         # 原创讲解图(将来直接进 slides)
├── assets/diagrams/        # mermaid / drawio 源文件
├── slides/                 # 可直接放映的分享稿 + PPTX/PDF
├── references/             # paper_manifest.csv 等
└── scripts/                # 下载与初始化脚本
```

## 快速开始

```bash
# 下载 19 篇 P0 论文 PDF 到 papers/
bash scripts/fetch_core_papers.sh

# 下载 P1 第一批 4 篇扫读论文
bash scripts/fetch_p1_batch1.sh

# 开始第一周:精读 NNLM + Word2Vec
cp notes/_paper-note-template.md notes/2003-nnlm.md
```

## 工作流

1. 按 12 周计划精读 → 2. 用模板写笔记(重点:**相对前作新增了什么**)→ 3. 画一张原创图 →
4. 回填主文档卡片链接 → 5. 更新 manifest 状态 → 6. 第 12 周汇总 slides。

## 分级原则

- **P0**:分享必须讲清的历史主线,缺一环故事就断。
- **P1**:架构、训练系统与方法扩展,按兴趣选读。
- **P2**:2025–2026 前沿观察,暂不武断称为经典;每季度回顾升降级。
