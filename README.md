# LLM Classics Atlas

一张可持续扩展、统一归纳,并可直接用于公司培训的 **LLM 经典论文地图**。不是论文收藏夹:不胜在多,而胜在精。

## 目标

1. 按演进主线精读 LLM 历史上的经典论文(19 篇 P0 + 选读 P1)。
2. 用统一的九字段结构产出中文精读笔记和原创讲解图。
3. 将研究成果整理为可放映、可打印的培训材料。

## 主要入口

| 入口 | 用途 |
|------|------|
| [00-overview/LLM经典论文演进史.md](00-overview/LLM经典论文演进史.md) | 九个阶段与全部 P0 论文卡片 |
| [00-overview/12周阅读计划.md](00-overview/12周阅读计划.md) | 逐周精读安排与产出清单 |
| [notes/](notes/) | 19 篇 P0、4 篇 P1 笔记及写作模板 |
| [自己实现 GPT-2](labs/gpt2-from-scratch/README.md) | 从零实现、训练和验证 GPT-2 的实践课题 |
| [references/paper_manifest.csv](references/paper_manifest.csv) | P0/P1/P2 论文清单、阶段、链接与阅读状态 |
| [deck/README.md](deck/README.md) | 两套 HTML 幻灯片(论文演进史 37 页、自己实现 GPT-2 27 页)与配套演讲稿的使用说明 |
| [slides/README.md](slides/README.md) | Marp 版幻灯片的编辑与导出说明 |

## 当前内容

- **P0:19 / 19 已精读。** 每篇均有统一结构的中文笔记。
- **P1:4 / 29 已扫读。** 已完成 GloVe、Luong Attention、ELMo、GPT-2;manifest 中使用 `skimmed` 与 P0 的 `read` 区分。
- **讲解图:16 张 SVG。** 统一存放于 [`deck/assets/diagrams/`](deck/assets/diagrams/),覆盖全部 19 篇 P0(其中 3 张图分别串讲两篇论文)。
- **分享材料:两套。** `deck/` 是 37 页 HTML 放映稿及配套演讲稿;`slides/` 是约 37 页 Marp Markdown 版本。

`01-foundations` 至 `09-frontier-watch` 目前只作为 manifest 和主文档中的**阶段 ID**,不对应独立目录。相关内容已经落在 `notes/`、`00-overview/` 和 `references/paper_manifest.csv` 中,因此无需恢复九个空目录。

## 目录结构

```text
llm_classics_atlas/
├── README.md
├── 00-overview/            # 演进史主文档与 12 周阅读计划
├── notes/                  # 逐篇论文笔记与模板
├── references/             # 论文 manifest
├── labs/
│   └── gpt2-from-scratch/  # 自己实现 GPT-2:代码、测试、实现日志;git tag step-00…05
├── papers/                 # 本地论文 PDF;仅 .gitkeep 入库
├── deck/                   # HTML 幻灯片、演讲稿、运行时与 SVG 图
│   └── assets/diagrams/    # 16 张讲解图的唯一仓库内图源
├── slides/                 # Marp 源稿;PDF/PPTX 为本地导出物
└── scripts/                # 初始化与论文下载脚本
```

以下内容可以存在于本地,但不会进入 Git:

- `papers/*.pdf`:下载的论文原文。
- `slides/*.pdf`、`slides/*.pptx`:Marp 导出物。
- `tmp/`:PDF 页面截图等临时文件。
- `labs/gpt2-from-scratch/data/` 下的官方词表与 token 流、`out/` 下的训练产物。

## 快速开始

```bash
# 下载 19 篇 P0 论文 PDF 到 papers/
bash scripts/fetch_core_papers.sh

# 下载 P1 第一批 4 篇扫读论文
bash scripts/fetch_p1_batch1.sh
```

放映 HTML deck 时,从仓库根目录启动一个静态服务器:

```bash
python3 -m http.server 8000
```

然后访问:

- 幻灯片:`http://localhost:8000/deck/LLM-Evolution-Slides.dc.html`
- 演讲稿:`http://localhost:8000/deck/LLM-Evolution-Speaker-Script.dc.html`

`deck` 运行时会通过 CDN 加载 React,页面字体也来自 Google Fonts,首次打开需要网络。完整操作方式见 [deck/README.md](deck/README.md)。

## 工作流

1. 从 `references/paper_manifest.csv` 选择论文并按阅读计划精读。
2. 使用 `notes/_paper-note-template.md` 写笔记,重点回答“相对前作新增了什么”。
3. 在 `deck/assets/diagrams/` 维护 SVG 讲解图。
4. 回填主文档和笔记中的图链接,更新 manifest 状态。
5. 同步更新 HTML deck 或 Marp 稿并重新导出交付物。

## 分级原则

- **P0**:分享必须讲清的历史主线,缺一环故事就断。
- **P1**:架构、训练系统与方法扩展,按兴趣选读。
- **P2**:前沿观察,暂不武断称为经典;定期回顾升降级。
