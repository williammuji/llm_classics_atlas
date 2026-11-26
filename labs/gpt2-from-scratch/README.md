# Lab · 自己实现 GPT-2

> 选题灵感:一道"从零写出 GPT-2"的面试题。不调 `transformers`,不抄 nanoGPT,
> 只用 PyTorch 的张量运算,把 tokenizer → 模型 → 加载官方权重 → 采样 → 训练全程走一遍。

这个目录既是实现,也是课程。每完成一步就提交一次并打一个 `step-XX` 标签,
新人可以 `git checkout step-02` 回到任意一步,从那里接着写。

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
配套讲义:[`../../deck/GPT2-From-Scratch-Slides.dc.html`](../../deck/GPT2-From-Scratch-Slides.dc.html)。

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
python generate.py --ckpt out/ckpt.pt --prompt "Transformer 的核心是"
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
├── tests/                # 每一步的"验收标准"
├── docs/journal.md       # 实现日志
└── data/                 # 词表(下载)与 token 流(生成),均不入库
```
