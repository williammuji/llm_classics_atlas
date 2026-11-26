# Lab · 自己实现 GPT-2

> 选题灵感来自姚顺宇分享的备考经历。他准备 Anthropic 面试时，参考 Andrej Karpathy 的项目，手写了一个可在 Colab 训练的小型 GPT。[张小珺访谈](https://www.youtube.com/watch?v=Gk_KUg3qED0) · [nanoGPT](https://github.com/karpathy/nanoGPT)
>
> 用 PyTorch 的张量运算把 tokenizer → 模型 → 加载官方权重 → 采样 → 训练全程走一遍。`transformers` 用作测试参考。

这个目录既是实现,也是课程。每完成一步就提交一次并打一个 `step-XX` 标签,
新人可以 `git checkout step-02` 回到任意一步,从那里接着写。

## 为什么选 GPT-2

GPT-2 124M 有公开的词表、代码和权重，能用同一组输入逐位置比较手写实现和参考实现的 logits。训练实验沿用同一套模型代码的缩小配置，从随机初始化跑通。GPT-3 论文也有 125M 的配置，在 GPT-2 的基础上交替使用稠密注意力与局部稀疏注意力，主要研究模型规模与少样本表现的关系。[OpenAI GPT-2 仓库](https://github.com/openai/gpt-2) · [GPT-3 论文](https://arxiv.org/abs/2005.14165)

## 课程地图

| 标签 | 这一步做什么 | 文件 | 怎么证明做对了 |
|------|------------|------|----------------|
| `step-00` | 搭架子:目录、依赖、下载词表 | `scripts/fetch_gpt2_vocab.sh` | 词表文件就位 |
| `step-01` | 手写 byte-level BPE tokenizer(含训练 BPE) | `tokenizer.py` | 与 HF 官方 tokenizer 逐 token 一致 |
| `step-02` | 手写 GPT-2 模型:Attention / MLP / Block / LM | `model.py` | 124M 配置参数量 = 124,439,808;因果性测试 |
| `step-03` | 加载 OpenAI 官方权重 | `load_pretrained.py` | 与 HF `GPT2LMHeadModel` 逐 logit 对齐 |
| `step-04` | 采样与 KV cache | `generate.py` | 有/无 cache 输出完全一致 |
| `step-05` | 从零训练一个小 GPT | `prepare_data.py`, `train.py` | 单 batch 过拟合;验证集 loss 下降 |

实现过程中踩过的坑与实测数字记在 [`docs/journal.md`](docs/journal.md)。

## 实测结果(Apple M1 Max)

| 指标 | 数值 |
|------|------|
| tokenizer 对拍 | 9 类样本与 HF `tokenizers` 逐 token 一致 |
| 124M 配置参数量 | 124,439,808(与官方一致) |
| gpt2-large 对拍 | 最大 \|Δlogit\| = 3.4e-5,argmax 全部一致 |
| KV cache | 3.7 → 15.3 tok/s(gpt2-large,MPS,256 token prompt,约 4.1×) |
| 单 batch 过拟合 | 200 步 10.88 → 0.0007 |
| 从零训练(16.1M 参数,12 万 token 中文笔记) | 最佳 val loss 2.73 @ step 700,之后过拟合 |

配套讲义:[幻灯片](../../deck/GPT2-From-Scratch-Slides.dc.html) · [演讲稿](../../deck/GPT2-From-Scratch-Speaker-Script.dc.html)(放映方式见 [`deck/README.md`](../../deck/README.md))。

## 环境

```bash
cd labs/gpt2-from-scratch
pip install -r requirements.txt
bash scripts/fetch_gpt2_vocab.sh     # 下载 vocab.json + merges.txt
```

预训练权重直接读本机 Hugging Face 缓存里的 `model.safetensors`
(`gpt2` / `gpt2-medium` / `gpt2-large` / `gpt2-xl` 结构相同,只差尺寸)。
没有缓存时,用 `--weights /path/to/model.safetensors` 指定。

## 常用命令

```bash
# 全部测试(没有词表或权重时,相关测试会自动跳过)
python -m pytest -q

# 用官方权重续写
python generate.py --model gpt2-large --prompt "The meaning of life is" --max-new-tokens 40

# 用本仓库 notes/ 当语料,从零训练一个小 GPT
python prepare_data.py
python train.py --overfit-one-batch   # 先做冒烟测试
python train.py                       # 正式训练
python generate.py --ckpt out/ckpt.pt --prompt "Transformer 的核心"
python scripts/plot_loss.py            # 重新生成讲义里的训练曲线
```

## 文件

```text
gpt2-from-scratch/
├── tokenizer.py          # byte-level BPE:编码、解码、训练
├── model.py              # GPT-2 本体,约 150 行
├── load_pretrained.py    # HF safetensors → 我们的模型
├── generate.py           # 采样策略 + KV cache + 命令行
├── prepare_data.py       # 把 notes/ 切成 train/val token 流
├── train.py              # AdamW + warmup/cosine + 梯度裁剪
├── scripts/              # 下载词表;把训练日志画成讲义 SVG
├── tests/                # 每一步的"验收标准"
├── docs/journal.md       # 实现日志
└── data/                 # 词表(下载)与 token 流(生成),均不入库
```
