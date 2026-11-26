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

## step-04 · 采样与 KV cache

- `generate.py`:`sample_next()` 实现 greedy / temperature / top-k / top-p;`generate()` 是自回归循环,可开关 KV cache;命令行可加载官方权重或自己训练的 checkpoint。
- 验收:分段喂入 + cache 的 logits 与整段前向一致(误差 < 1e-5);greedy 生成 30 个 token,有无 cache 结果逐位相同;生成长度超过 `n_ctx` 时窗口能正确滑动。
- 实测(gpt2-large,M1 Max MPS,fp32,256 token prompt,greedy 续写 128 token):**cache 开 15.3 tok/s,关 3.7 tok/s,约 4.1×**。prompt 越长,差距越大:无 cache 每步要重算整段,总计算量 O(T²);有 cache 每步只算 1 个新 token。
- 坑 1:**cache 下的因果 mask 不是方阵**。新 query 有 T 行,key 有 T_past+T 列,要用 `tril(diagonal=T_past)`。如果照搬 T×T 的方阵 mask,单 token 步骤会直接报形状错。
- 坑 2:**位置编码要从 T_past 开始**,否则每个新 token 都被当成位置 0,输出会悄悄变差而不报错。`test_kv_cache_logits_equal_full_forward` 能抓到这个问题。
- 坑 3:top-p 要保留"累计概率刚超过 p"的那个 token。判断条件是"不含自己的累计概率 > p",否则 p 很小时可能一个都不剩。

## step-05 · 从零训练

- `prepare_data.py`:本仓库 `notes/` 和 `00-overview/` 的 25 篇中文笔记(跳过模板),文档之间插 `<|endoftext|>`。122,522 字符 → **133,406 token**(train 120,066 / val 13,340),**0.92 字符/token**。
- `train.py`:AdamW(只对矩阵 decay 0.1,betas 0.9/0.95)、100 步 warmup 到 1e-3 再 cosine 到 1e-4、梯度裁剪 1.0、每 100 步评估,按 val loss 保存最好的 checkpoint,日志写到 `out/log.csv`。
- 模型:4 层 · 256 维 · 4 头 · ctx 256 · dropout 0.1,**16.09M 参数**,其中 12.87M 是 50257×256 的 embedding。
- 冒烟测试 `--overfit-one-batch`:同一个 4×64 batch,200 步 loss **10.88 → 0.0007**。
  - 坑:第一版用 16×256 的 batch,200 步后 loss 还在 2.42,`assert` 失败,差点误判成模型 bug。要背下的 token 多了 16 倍,自然更慢。冒烟测试改用小 batch。
- 正式训练(M1 Max MPS,2000 步,约 6.3 分钟):
  - 起点 train/val = 10.87 / 10.87,≈ ln(50257) = 10.82,初始化正常。
  - **最佳 val loss 2.73 @ step 700**,之后 train 继续降到 0.30,val 回升到 3.18,明显过拟合:12 万 token 对 1600 万参数,数据太少。
  - 注意:per-token loss 依赖 tokenizer。中文在 GPT-2 词表里大量 token 只是半个字,第二、三个字节往往很好猜,所以这个 2.73 不能和英文模型的 loss 直接比。要比较,应换算成每字符(≈ 2.73 / 0.92 ≈ 2.97 nats/字符)。
- 生成样例(`generate.py --ckpt out/ckpt.pt --prompt "Transformer 的核心" --seed 42`):学会了笔记格式(列表、`**加粗**` 字段、小标题),句子还不通顺,并且偶尔出现 `�`:byte-level 模型逐字节生成,拼出非法 UTF-8 时就会这样。
- `scripts/plot_loss.py` 把 `out/log.csv` 画成讲义里的 SVG,不依赖 matplotlib。
