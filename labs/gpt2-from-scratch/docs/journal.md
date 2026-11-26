# 实现日志

按 `step-XX` 记录每一步做了什么、哪里容易错、实测数字是多少。
环境:Apple M1 Max / 32GB,Python 3.12,PyTorch 2.10。

## step-00 · 搭架子

- 核心实现只依赖 `torch`;`regex` 用于预分词,`safetensors` 读权重。
- `transformers` 只在 `tests/` 里当"标准答案"用,核心代码不 import —— 这是面试题的约束,也是讲课的约束。
- 官方词表(`vocab.json` / `merges.txt`)和本机 HF 缓存里的权重都不入库,用脚本获取。

## step-01 · byte-level BPE tokenizer

- `tokenizer.py` 约 170 行,包括编码、解码、特殊 token 和教学版 `train_bpe()`。
- 验收:9 类样本(英文缩写、首尾空格、数字、中文、emoji、制表/换行、代码、`<|endoftext|>`、空串)与 HF `tokenizers` 逐 token 一致,且往返无损。
- 坑 1:**BPE 不跨"词"合并**。先用正则预分词,再在每个词内部合并;空格归到后一个词的开头(`Ġworld`)。
- 坑 2:**合并顺序看 rank,不看频次**。编码时每轮选 merges.txt 里最靠前的 pair,而不是当前词里最频繁的 pair;训练时才看频次。
- 坑 3:**一个 token 可能只是半个汉字**。"你" 是 3 个 UTF-8 字节,被切成 `ä½` + `ł` 两个 token。逐 token 解码会出现乱码,必须攒够字节再 `decode`。
- 坑 4:`transformers` 5.x 的 `GPT2TokenizerFast(vocab_file=..., merges_file=...)` 返回空结果,测试改用 `tokenizers` 库按 GPT-2 方式组装参考实现。
- 观察:中文在 GPT-2 词表里很"贵"。`你好,世界。` 6 个字符编码成 10 个 token,英文大约 4 个字符 1 个 token。

## step-02 · 模型本体

- `model.py` 约 160 行:`CausalSelfAttention` / `MLP` / `Block` / `GPT`。注意力手写(不用 `F.scaled_dot_product_attention`),方便讲清 mask 和 KV cache。
- 验收:124M 配置参数量 **124,439,808**,与官方一致。用 `torch.device("meta")` 建模型,只算形状不占内存。
- 手推公式:`V·d + P·d + L·(12d² + 13d) + 2d`。每层 12d² = QKV 的 3d² + 输出投影 d² + MLP 的 8d²;13d 是各种 bias 和两个 LN 的参数。
- 坑 1:**忘了把 targets 错开一位**。`targets=idx` 时,权重共享让模型"抄输入"就能把初始 loss 从 ln(1000)=6.91 压到 6.17。训练会显得很顺,其实在学恒等映射。测试里保留了这个反例。
- 坑 2:`targets = seq[:, 1:]` 是非连续张量,`.view(-1)` 会报错,换成 `.reshape(-1)`。
- 坑 3:GELU 要用 tanh 近似(`approximate="tanh"`),LayerNorm 的 eps 是 1e-5。这两处在 step-03 对齐 logits 时才会暴露。
- 初始化:所有权重 N(0, 0.02);残差路径上的 `c_proj` 再乘 1/√(2L)。随机初始化的 loss ≈ ln(V),这是训练前最便宜的体检。

## step-03 · 加载官方权重,逐 logit 对齐

- `load_pretrained.py` 约 80 行。从本机 HF 缓存读 `config.json` 和 `model.safetensors`,逐个张量 copy,并检查没有多余或遗漏的参数。
- 验收:用缓存里的 **gpt2-large(774M)** 跑同一句英文,与 HF `GPT2LMHeadModel` 的 **最大 |Δlogit| = 3.4e-5**(fp32,CPU),每个位置的 argmax 完全一致。四个尺寸结构相同,124M 也走同一条代码路径。
- 坑 1:**Conv1D 转置**。OpenAI 原版的线性层权重是 `(in, out)`,`nn.Linear` 是 `(out, in)`。四类矩阵(`c_attn`、两个 `c_proj`、`c_fc`)要 `.t()`。`c_proj` 在 attention 里是方阵,形状检查发现不了漏转置,只有 logits 对齐能发现。
- 坑 2:`h.N.attn.bias` 名字像参数,实际是 1024×1024 的因果 mask buffer,要跳过。
- 坑 3:`lm_head.weight` 不在官方文件里,因为它和 `wte` 共享;检查遗漏参数时要排除它。
- 冒烟:`"The capital of France is the city of"` → top-1 是 `" Paris"`(其次 Lyon、Strasbourg)。只写 `"...France is"` 时 top-1 是 `" the"`,Paris 排第二,所以测试用了更具体的前缀。
