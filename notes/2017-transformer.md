# Attention Is All You Need(Transformer, 2017)

- **作者/机构**:Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin(Google Brain / Google Research; Gomez 列 University of Toronto)
- **链接**:arXiv:1706.03762 · NeurIPS 2017 · `papers/P0-05_2017_transformer.pdf`
- **档位**:P0
- **所属阶段**:03-transformer-pretraining
- **精读日期**:2026-07-18(W3)

> 历史口径:Self-attention 并非本文第一次出现;Bahdanau Attention([[2015-bahdanau-attention]])、memory networks、阅读理解和句子表示工作都已使用注意力。本文的突破是第一次在序列转导主干中**同时去掉循环和卷积**,只靠 attention + position-wise FFN 建立 Encoder-Decoder。

## 1. 历史问题

2017 年的强序列模型有两条路线:

1. **RNN/LSTM/GRU + Attention**:Bahdanau/Luong 注意力缩短了 Decoder 到源端信息的路径,但 Encoder 和 Decoder 内部仍按 token 串行递归。训练一个长度为 `n` 的样本至少要做 `O(n)` 个顺序步骤,单个样本内部无法充分并行;长序列还限制 batch 大小。
2. **CNN 序列模型**:ByteNet、ConvS2S 能并行计算所有位置,但局部卷积要堆叠多层才能让远处 token 交互。任意两位置的路径长度随距离增长,ConvS2S 近似线性、ByteNet 近似对数。

Attention 已能让 Decoder 动态读取 Encoder,却大多只是 RNN 外挂模块。真正的问题是:**能否把注意力从“辅助读写器”升级为全部序列计算本身,既并行训练,又让任意两个位置直接交互?**

## 2. 一句话创新

用多头自注意力在每层一次性连接序列所有位置,再用逐位置前馈网络变换表示,从而在保留 Encoder-Decoder 条件生成范式的同时彻底移除循环和卷积。

## 3. 方法结构

### 3.1 总体架构

原论文是一个 **6 层 Encoder + 6 层 Decoder** 的翻译模型,不是今天常见的 decoder-only LLM。

```text
源 token → embedding + position
        → [Multi-Head Self-Attention → Add & Norm
        →  Position-wise FFN          → Add & Norm] × 6
        → Encoder memory
                         ┐
目标右移 token → embedding + position
        → [Masked Multi-Head Self-Attention → Add & Norm
        →  Cross-Attention(memory)          → Add & Norm
        →  Position-wise FFN                → Add & Norm] × 6
        → Linear → Softmax → 下一个 token
```

- **Encoder self-attention**:`Q/K/V` 都来自 Encoder 上一层,每个源位置可以读取全部源位置。
- **Decoder masked self-attention**:`Q/K/V` 都来自 Decoder 上一层,但未来位置的 logit 被设为 `-∞`,保证第 `i` 个位置只能看到 `≤i` 的目标前缀。
- **Encoder-Decoder attention(cross-attention)**:`Q` 来自 Decoder,`K/V` 来自 Encoder 输出,继承了 Bahdanau 的“目标端查询源端记忆”。
- **FFN**对每个位置独立且共享地应用两层 MLP:`512 → 2048 → 512`,不同 Transformer 层之间参数不共享。
- **残差与归一化**使用 `LayerNorm(x + Sublayer(x))`,即今天所称 **Post-LN**。现代大模型常改成更易深层训练的 Pre-LN / RMSNorm。

Base 模型 `d_model=512`,`d_ff=2048`,8 个头,每头 `d_k=d_v=64`,约 65M 参数;Big 模型 `d_model=1024`,`d_ff=4096`,16 个头,约 213M 参数。

### 3.2 QKV 到底在做什么

把上一层所有 token 表示堆成矩阵 `X∈R^{n×d_model}`。对第 `i` 个头:

```text
Q = X W_i^Q   # “我现在想找什么?”
K = X W_i^K   # “我可以按什么标签被匹配?”
V = X W_i^V   # “如果被选中,我实际贡献什么信息?”

X(n×512)
  ├─ W_i^Q(512×64) → Q(n×64)
  ├─ W_i^K(512×64) → K(n×64)
  └─ W_i^V(512×64) → V(n×64)

QKᵀ → n×n 相关性矩阵 → 每行 softmax → 与 V 相乘 → n×64
8 个头并行 → concat 得 n×512 → W^O → n×512
```

一个极简手算:设 token 为“我 / 爱 / NLP”,针对“爱”的 query 与三个 key 的缩放后分数为 `[1,2,0]`,softmax 得约 `[0.245,0.665,0.090]`;若三个 value 分别是 `[1,0]`,`[0,1]`,`[1,1]`,则“爱”的新表示为:

```text
0.245[1,0] + 0.665[0,1] + 0.090[1,1] = [0.335,0.755]
```

这说明输出不是“选中一个词”,而是按 query-key 匹配权重对 value 做连续加权。不同 head 有各自的投影,可在不同表示子空间学习句法、指代、局部搭配等关系;但 head 的语义不是人工预先指定的。

### 3.3 没有循环后如何保留顺序

Self-attention 本身对 token 排列是置换等变的,所以论文把**位置编码直接加到 embedding**。偶数/奇数维使用不同频率的 sin/cos。作者同时试了 learned positional embedding,开发集 BLEU 25.7 vs sinusoidal 25.8,几乎相同;选正弦版本只是因为作者**推测**它更可能外推到训练时未见过的长度,论文没有系统证明长上下文外推。

## 4. 核心公式

Scaled Dot-Product Attention(论文式 1):

```text
Attention(Q,K,V) = softmax(QKᵀ / √d_k) V
```

- `Q`:queries,每个位置当前要检索的模式。
- `K`:keys,每个候选位置用于匹配的表示。
- `V`:values,匹配后真正被聚合的内容。
- `QKᵀ`:所有 query-key 两两点积,形成 `n_query × n_key` 的相关性矩阵。
- `√d_k`:若 q/k 各维方差约为 1,点积方差随 `d_k` 增长;除以 `√d_k` 将尺度拉回,避免 softmax 饱和到极小梯度区域。

Multi-Head Attention:

```text
head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)
MultiHead(Q,K,V) = Concat(head_1,...,head_h) W^O
```

多头不是把同一注意力重复 `h` 次,而是先用不同可学习矩阵把 Q/K/V 投到不同子空间。由于每头维度从 512 降到 64,8 头的总计算量与一次 512 维单头注意力大致相当。

## 5. 实验证据

- **翻译质量刷新 SOTA**(WMT'14,Table 2):Transformer Big 在英德达到 **28.4 BLEU**,比此前最佳结果(包括 ensemble)高超过 2 BLEU;英法达到 **41.8 BLEU**,刷新单模型纪录。
- **训练效率**:Base 在 8 张 P100 上训练 **12 小时**,训练成本估算 **3.3×10¹⁸ FLOPs**;Big 训练 3.5 天,英德成本 **2.3×10¹⁹ FLOPs**。英法 Big 的训练成本不足此前单模型 SOTA 的 1/4。
- **多头不是装饰**(Table 3A):保持计算量近似不变时,1 头开发集 BLEU **24.9**,Base 的 8 头为 **25.8**;过多到 32 头又降至 25.4。结论是需要多个子空间,但不是越多越好。
- **位置编码消融**(Table 3E):learned position 25.7 vs sinusoidal 25.8,论文结果并不支持“正弦编码显著更准”,选择依据主要是潜在外推性。
- **跨任务泛化**(Table 4):只用约 40K WSJ 句子训练 constituency parser 得 **91.3 F1**,超过 BerkeleyParser 90.4;半监督数据下达 92.7,说明架构不只适用于翻译。

> 版本校对:摘要和 Table 2 都写英法 **41.8**,§6.1 正文却写 41.0,属于论文内部不一致。本项目采用摘要与结果表一致的 41.8,不把 41.0 混入主叙事。

## 6. 相对前作新增内容

| 维度 | RNN + Bahdanau Attention | ConvS2S / ByteNet | Transformer |
|---|---|---|---|
| 主干算子 | 循环状态更新 | 局部/空洞卷积 | 全局 self-attention + FFN |
| 训练时顺序步骤 | `O(n)` | `O(1)` | `O(1)` |
| 任意两位置最大路径 | `O(n)` | `O(log_k n)`或更长 | `O(1)` |
| 每层复杂度 | `O(nd²)` | `O(knd²)` | `O(n²d)` |
| 顺序信息 | 递归天然携带 | 卷积位置结构 | 必须显式加入 position |
| 长序列代价 | 难并行 | 堆层/卷积成本 | 注意力矩阵二次增长 |

相对 **Bahdanau Attention**([[2015-bahdanau-attention]]):继承“query 与 key/value 匹配后加权读取”的基本骨架,把加性小网络打分改为可高效矩阵乘的 scaled dot product;更关键的是,Attention 不再只连接 Decoder 与 Encoder,而是成为 Encoder 和 Decoder 内部的主干计算。

相对 **RNN**:训练时所有 token 表示可在同一层并行计算,任意两个位置在一层 self-attention 内即可直接交互。但“Transformer 完全没有串行”是误讲:**自回归 Decoder 推理仍需逐 token 生成**,论文自己也把“让生成更少串行”列为未来工作。

相对 **CNN 序列模型**:保留并行性,又把远距离路径从多层卷积压到一次全局读取;代价是显式形成 `n×n` 注意力矩阵。

## 7. 后续影响

- **GPT 路线**:保留带 causal mask 的 Decoder,去掉 Encoder/cross-attention,形成 decoder-only 自回归语言模型([[2018-gpt1]])。
- **BERT 路线**:保留双向 Encoder self-attention,用 Masked LM 学上下文表示([[2018-bert]])。
- **T5 路线**:保留完整 Encoder-Decoder,将所有任务统一成 text-to-text([[2019-t5]])。
- **现代 LLM 主干**:LLaMA、DeepSeek 等仍是“Attention + MLP + residual + normalization”的重复堆叠,但常换成 RoPE、RMSNorm、SwiGLU、GQA/MQA、Pre-Norm 和更高效 Attention kernel。
- **跨模态统一**:ViT、语音 Transformer、扩散模型 cross-attention 和多模态模型都沿用 Q/K/V 接口;attention 成为不同模态之间通用的可微路由器。
- **系统研究新中心**:二次注意力催生稀疏/线性 attention、FlashAttention、长上下文位置编码和 KV cache 优化等完整研究方向。

## 8. 局限

- **二次复杂度与显存**:全局 self-attention 每层 `O(n²d)`,注意力矩阵占 `O(n²)`;当 `n≫d` 时,论文所强调的相对 RNN 计算优势会消失。
- **生成仍串行**:训练时目标序列能因 teacher forcing 并行,推理时仍必须逐 token 生成并维护 KV cache。
- **顺序归纳偏置弱**:模型本身不懂先后,必须注入位置;正弦位置编码的长度外推只是作者假设,后来 RoPE/ALiBi 等继续修正。
- **原版 Post-LN 深层训练困难**:6 层没有暴露问题,但扩到几十/上百层时梯度稳定性差,现代 LLM 多用 Pre-LN 或 RMSNorm。
- **注意力权重不等于因果解释**:某些 head 能显示句法/指代模式,但可视化相关性不能自动证明模型决策原因。
- **原始证据集中在翻译**:最大成果来自监督机器翻译,尚未包含无监督预训练、in-context learning 或大规模生成;这些能力来自后续把架构与预训练/Scaling 结合。

## 9. 幻灯片保留的一张图

**原创 QKV 数据流图**:从 token 矩阵 `X` 分出 Q/K/V,明确标出每个矩阵形状;用“爱”这一行展示 `QKᵀ/√d_k → softmax → 加权 V`,再把 8 个 head concat 回 512 维。底部只保留三项架构权衡:`O(1)` 训练顺序步骤、`O(1)` 最大路径、`O(n²d)` 每层成本。

- 原创图:[Transformer 的 QKV 数据流](../deck/assets/diagrams/2017-transformer-qkv.svg)
- 图文件:`deck/assets/diagrams/2017-transformer-qkv.svg`
- 若使用论文原图,架构讲解选 Fig.1,QKV 公式讲解选 Fig.2;必须标注“Vaswani et al., NeurIPS 2017”。

## 附:金句摘录与个人疑问

- §2 最准确的历史定位是“first transduction model relying entirely on self-attention”,不是“第一篇 attention 论文”。
- §4 的关键边界条件:`self-attention` 只在 `n<d` 时比 recurrent layer 的渐近计算更省;论文讨论的翻译句子通常满足,长上下文 LLM 未必满足。
- 分享互动题:为什么要分 K 和 V?因为“用什么地址匹配”与“匹配后取回什么内容”可以是两个不同的学习空间;若强制相同会降低路由自由度。
- 分享纠错题:Transformer 是否让生成完全并行?否。它消除了**层内表征计算的递归**,没有消除自回归解码的时间依赖。
