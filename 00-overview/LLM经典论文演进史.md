# LLM 经典论文演进史

> **定位**:本文是 LLM Classics Atlas 的主线文档,面向公司内应届毕业生分享。
> 原则:**不胜在多,而胜在精**——P0 只保留 19 篇必须讲清的历史主线论文。
> 19 篇 P0 均已完成 `notes/` 精读笔记,并配齐 `assets/` 原创讲解图(16 张,其中 3 张一图双用);下一步压缩为约 30 页 slides。

---

## 0. 全景演进逻辑

```
神经语言模型 (2003)
  → 词向量 (2013)
  → Seq2Seq (2014)
  → Attention (2015)
  → Transformer (2017)
  → 预训练与迁移 (2018–2019: GPT-1 / BERT / T5)
  → Scaling Law 与 In-context Learning (2020–2022: GPT-3 / Kaplan / Chinchilla)
  → Instruction Tuning / RLHF / DPO (2022–2023)
  → Chain-of-Thought 与推理强化学习 (2022–2025: CoT / DeepSeek-R1)
  → RAG / Tool / Agent (2020–2023)
  → 开源模型与效率革命 (2023–2024: LLaMA / DeepSeek-V3)
  → 系统工程 (MoE / FlashAttention / vLLM)
```

三档分级:

| 档位 | 含义 | 数量 |
|------|------|------|
| **P0** | 分享必须讲清的历史主线,每篇精读 | 19 篇 |
| **P1** | 架构、训练系统和方法扩展,选读/扫读 | 29 篇 |
| **P2** | 2025–2026 前沿观察,暂不武断称为经典 | 滚动更新 |

时间线一图流(slides 开场图):

```mermaid
timeline
    title LLM 经典论文时间线 (P0)
    2003 : NNLM
    2013 : Word2Vec
    2014 : Seq2Seq
    2015 : Bahdanau Attention
    2017 : Transformer
    2018 : GPT-1 : BERT
    2019 : T5
    2020 : GPT-3 : Scaling Laws : RAG
    2022 : Chinchilla : InstructGPT : CoT : ReAct
    2023 : LLaMA : DPO
    2024 : DeepSeek-V3
    2025 : DeepSeek-R1
```

---

## 阶段一:神经语言模型与词向量(01-foundations)

**阶段问题**:语言如何被表示成机器可学习的连续向量?统计 n-gram 的稀疏性瓶颈如何突破?

### [P0-01] A Neural Probabilistic Language Model (2003) — Bengio et al.

> 📖 精读笔记:[../notes/2003-nnlm.md](../notes/2003-nnlm.md) ✅


- **历史问题**:n-gram 语言模型受维度灾难困扰,无法泛化到未见过的词组合。
- **一句话创新**:首次用神经网络同时学习**词的分布式表示(embedding)**和基于它的语言模型。
- **方法要点**:词 → 查表得到低维稠密向量 → 拼接上文向量 → 前馈网络 + softmax 预测下一个词。
- **核心公式**:`P(w_t | w_{t-1},...,w_{t-n+1}) = softmax(b + Wx + U·tanh(d + Hx))`,其中 x 是上文词向量的拼接。
- **实验证据**:在 Brown / AP News 语料上困惑度显著低于最好的平滑 n-gram。
- **相对前作**:把"词是离散符号"变成"词是可学习的向量",相似词自动共享统计强度。
- **后续影响**:embedding 概念的源头;今天所有 LLM 的第一层仍然是它。
- **局限**:训练极慢,窗口固定,无法建模长依赖。
- **幻灯片一张图**:[W1 原创架构图](../deck/assets/diagrams/2003-nnlm-architecture.svg):查表 → 拼接 → softmax,标出"embedding 在这里诞生"。

### [P0-02] Efficient Estimation of Word Representations (Word2Vec, 2013) — Mikolov et al.

> 📖 精读笔记:[../notes/2013-word2vec.md](../notes/2013-word2vec.md) ✅


- **历史问题**:NNLM 能学词向量但太慢,无法在大语料上训练。
- **一句话创新**:砍掉隐藏层,用 Skip-gram / CBOW 两个极简目标高效学出高质量词向量。
- **方法要点**:Skip-gram 用中心词预测上下文;负采样/层次 softmax 把复杂度降到可在十亿词级语料训练。
- **核心公式**:Skip-gram 最大化 `Σ log P(w_{t+j} | w_t)`,负采样近似 softmax。
- **实验证据**:词类比任务上 `king - man + woman ≈ queen`,语义/语法类比准确率大幅领先。
- **相对前作**:证明"简单目标 + 海量数据"胜过"复杂模型 + 小数据"——这是 Scaling 思想的第一次预演。
- **后续影响**:词向量成为 NLP 标配;"预训练表示 + 下游任务"的雏形。
- **局限**:一词一向量,无法处理一词多义;表示是静态的、与上下文无关。
- **幻灯片一张图**:[W1 原创类比图](../deck/assets/diagrams/2013-word2vec-analogy.svg):king/queen/man/woman 平行四边形 + CBOW/Skip-gram 结构。

**P1 扩展**:[✅ GloVe 扫读卡](../notes/2014-glove-p1.md)(2014, 全局共现矩阵视角)。

---

## 阶段二:Seq2Seq 与 Attention(02-seq2seq-attention)

**阶段问题**:如何让神经网络处理"输入一个序列、输出另一个序列"的任务(翻译、摘要)?

### [P0-03] Sequence to Sequence Learning with Neural Networks (2014) — Sutskever et al.

> 📖 精读笔记:[../notes/2014-seq2seq.md](../notes/2014-seq2seq.md) ✅

- **历史问题**:神经网络已开始为 SMT 打分,但不定长输入/输出、未知对齐和长时滞让大规模端到端直接翻译仍未被证明。
- **一句话创新**:用一个深层 LSTM 把源句压成固定向量,另一个深层 LSTM 将其作为条件逐词解码,把序列到序列任务统一成端到端条件生成。
- **方法要点**:两个独立的 4 层 LSTM;源句倒序输入缩短部分源-目标路径,测试困惑度 5.8→4.7、单模型 BLEU 25.9→30.6。
- **核心公式**:`P(y_1..y_T | x_1..x_S) = Π P(y_t | v, y_1..y_{t-1})`,v 为编码器末态向量。
- **实验证据**:WMT'14 英法直接翻译 34.81 BLEU,首次让纯神经系统超过强 phrase-based SMT 基线 33.30;重排候选达 36.5。
- **相对前作**:并非最早的 Encoder-Decoder;关键推进是用大规模深层 LSTM、直接解码与倒序 trick 把这条路线做成完整主系统。
- **后续影响**:今天 LLM 的对话生成本质仍是这个公式,只是没有独立 encoder。
- **局限**:整句压进一个固定向量;RNN 严格串行;80k 目标词表外只能输出 `UNK`;主结果依赖 5 模型 ensemble。
- **幻灯片一张图**:[W2 原创对比图](../deck/assets/diagrams/2015-bahdanau-attention-bottleneck.svg):两个 LSTM 首尾相接,中间一个"信息瓶颈"向量被标红。

### [P0-04] Neural Machine Translation by Jointly Learning to Align and Translate (2015) — Bahdanau et al.

> 📖 精读笔记:[../notes/2015-bahdanau-attention.md](../notes/2015-bahdanau-attention.md) ✅

- **历史问题**:固定向量 Encoder-Decoder 要把所有源句细节压入一个表示,翻译质量会随输入长度快速下降。
- **一句话创新**:把源句编码为一串双向表示,让 Decoder 每步通过可学习软对齐动态读取相关位置,以“按需检索”取代“一次压缩”。
- **方法要点**:additive score → softmax 权重 → 源端 annotations 加权求和得到每步不同的上下文向量;对齐与翻译无需额外标注即可联合训练。
- **核心公式**:`α_ij = softmax(score(s_{i-1}, h_j))`,`c_i = Σ_j α_ij h_j`。
- **实验证据**:完整测试集 28.45 vs 固定向量基线 17.82 BLEU;无 `UNK` 子集 36.15,略高于 Moses 35.63;50+ 词长句不再明显衰减。
- **相对前作**:从"压缩后再解码"变为"随取随用",信息瓶颈被拆除。
- **后续影响**:将内容寻址软注意力确立为 NMT 标准模块;Transformer 后来保留“打分→softmax→加权和”,并用 Q/K/V 取代 RNN 查询。
- **局限**:仍依赖 RNN 顺序计算;每个目标词扫描全部源位置,约 `O(T_xT_y)`;30k 词表造成严重 `UNK` 问题。
- **幻灯片一张图**:[W2 原创对比图](../deck/assets/diagrams/2015-bahdanau-attention-bottleneck.svg);如用论文原图则选英法注意力热力图(Fig.3)。

**P1 扩展**:[✅ Luong Attention 扫读卡](../notes/2015-luong-attention-p1.md)(2015, 简化打分函数与 global/local 变体)。

---

## 阶段三:Transformer 与预训练范式(03-transformer-pretraining)

**阶段问题**:能否彻底抛弃 RNN 实现并行训练?预训练能否成为 NLP 的通用底座?

### [P0-05] Attention Is All You Need (2017) — Vaswani et al., Google

> 📖 精读笔记:[../notes/2017-transformer.md](../notes/2017-transformer.md) ✅

- **历史问题**:RNN 主干按 token 串行,卷积主干要堆多层才能连接远处位置;Attention 大多仍只是 RNN 的辅助模块。
- **一句话创新**:用多头自注意力在每层直接连接全部位置,配合逐位置 FFN,首次在序列转导主干中同时去掉循环与卷积。
- **方法要点**:6 层 Encoder + 6 层 Decoder;8 头(base)scaled dot-product attention + 正弦位置编码 + residual/Post-LN + FFN;Decoder 用 causal mask。
- **核心公式**:`Attention(Q,K,V) = softmax(QK^T / √d_k) V`——现代 LLM 最重要的一行公式。
- **实验证据**:WMT'14 英德 **28.4 BLEU**,超过此前最佳(含 ensemble)2+ BLEU;英法 41.8;Base 在 8×P100 上仅训练 12 小时。
- **相对前作**:训练时每层顺序步骤从 `O(n)` 降到 `O(1)`,任意两 token 最大路径从 `O(n)` 降到 `O(1)`;但自回归推理仍逐 token。
- **后续影响**:GPT 取 Decoder、BERT 取 Encoder、T5 保留 Encoder-Decoder;LLaMA/DeepSeek 仍沿用 Attention + MLP 主干。
- **局限**:全局注意力 `O(n²d)` 且显存 `O(n²)`;位置必须显式注入;原版 Post-LN 难扩深;生成仍串行。
- **幻灯片一张图**:[W3 原创 QKV 图](../deck/assets/diagrams/2017-transformer-qkv.svg),从矩阵形状讲清 `QKᵀ→softmax→V`。

### [P0-06] Improving Language Understanding by Generative Pre-Training (GPT-1, 2018) — Radford et al., OpenAI

> 📖 精读笔记:[../notes/2018-gpt1.md](../notes/2018-gpt1.md) ✅

- **历史问题**:ELMo/ULMFiT 已显示预训练有用,但迁移方式和任务架构仍分散;Transformer 尚未成为通用语言底座。
- **一句话创新**:在连续无标注文本上预训练 decoder-only Transformer,再把结构化任务序列化并端到端微调,以极少任务专用参数覆盖多类理解任务。
- **方法要点**:12 层/768/12 heads、约 117M;BooksCorpus 约 800M words;causal LM→复制全部参数→linear head 微调。
- **实验证据**:12 个任务中 9 个 SOTA;Story Cloze 86.5(+8.9),RACE 59.0(+5.7);去掉预训练平均分 74.7→59.9。
- **相对前作**:并非首创 LM 预训练/微调;关键是 Transformer + 统一输入变换 + 广泛任务验证,证明深层整模型参数可迁移。
- **后续影响**:奠定 decoder-only GPT 路线;GPT-2/3 沿生成目标放大,输入序列化也预告 prompt/instruction 接口。
- **局限**:严格单向、512 context、每任务仍需标注与独立微调;辅助 LM loss 并非所有任务都增益。
- **幻灯片一张图**:[W4 GPT-1 vs BERT 对比图](../deck/assets/diagrams/2018-gpt1-vs-bert.svg)。

### [P0-07] BERT: Pre-training of Deep Bidirectional Transformers (2018) — Devlin et al., Google

> 📖 精读笔记:[../notes/2018-bert.md](../notes/2018-bert.md) ✅

- **历史问题**:GPT-1 每层只能看左文;ELMo 虽拼接两个方向,但左右信息不能在深层联合条件化。
- **一句话创新**:随机选择 15% WordPiece 做 MLM,让同一个 Transformer Encoder 的所有层联合利用左右上下文,再端到端微调理解任务。
- **方法要点**:Encoder-only;Base 110M/Large 340M;MLM 的被选 token 按 80% `[MASK]`/10% random/10% unchanged,另加 NSP;`[CLS]/[SEP]` 统一输入。
- **实验证据**:官方 GLUE 80.5 vs GPT-1 72.8;SQuAD 2.0 单模型 83.1(+5.1);同数据消融中 SQuAD MLM 88.5 vs 左到右 LM 77.8。
- **相对前作**:相对 GPT 改为深层双向 Encoder;相对 ELMo 从两个方向顶层拼接变成每层联合双向,并默认整模型微调。
- **后续影响**:成为理解/检索/NER/问答底座,催生 RoBERTa、ALBERT、ELECTRA、DeBERTa;与 GPT 形成 Encoder/Decoder 分叉。
- **局限**:`[MASK]` mismatch、只监督 15% token、不能自然生成、512 context、每任务仍需独立微调;NSP 后来被证明非必需。
- **幻灯片一张图**:[W4 GPT-1 vs BERT 对比图](../deck/assets/diagrams/2018-gpt1-vs-bert.svg),用 attention 可见矩阵解释单向/双向差异。

### [P0-08] Exploring the Limits of Transfer Learning with T5 (2019) — Raffel et al., Google

> 📖 精读笔记:[../notes/2019-t5.md](../notes/2019-t5.md) ✅

- **历史问题**:GPT/BERT 之后架构、目标、数据和下游接口同时变化,缺乏统一实验坐标系判断增益来自哪里。
- **一句话创新**:把分类、问答、翻译、摘要乃至回归全部改写成“文本进、文本出”,共用一个 Encoder-Decoder、最大似然损失与解码流程。
- **方法要点**:15% span corruption(平均 span=3,sentinel 只生成缺失内容);745GB C4;任务短前缀;最终系列 60M→11B、约 1T 预训练 tokens。
- **实验证据**:T5-11B 在 24 个任务中 18 个当时 SOTA,GLUE 90.3、SuperGLUE 88.9;同为 1T tokens,T5-Base 的 GLUE 85.97 仍高于 baseline-1T 的 84.80。
- **相对前作**:保留 BERT 的双向去噪,用 Decoder 生成缺失 span;相对 GPT 的单向源表示,Encoder 可完整读取输入;下游不再替换专用输出头。
- **后续影响**:C4 与 span corruption 成为标准资源/text-to-text 配方;短任务前缀是 FLAN、T0 等 instruction tuning 的直接接口前史。
- **局限**:短固定前缀不等于现代开放式指令遵循,最佳结果仍逐任务微调;11B 成本高;英文 C4 未让三项 WMT 翻译达到 SOTA。
- **幻灯片一张图**:[W5 T5 统一 Text-to-Text 范式](../deck/assets/diagrams/2019-t5-text-to-text.svg),并在底部串起 span corruption 预训练。

**P1 扩展**:[✅ ELMo 扫读卡](../notes/2018-elmo-p1.md)(2018, 上下文相关词向量,承前启后);[✅ GPT-2 扫读卡](../notes/2019-gpt2-p1.md)(2019, 1.5B,零样本多任务,"语言模型是无监督多任务学习器")。

---

## 阶段四:Scaling Law 与 In-context Learning(04-scaling)

**阶段问题**:模型做大到底有没有尽头?参数、数据、算力应当如何分配?

### [P0-09] Scaling Laws for Neural Language Models (2020) — Kaplan et al., OpenAI

> 📖 精读笔记:[../notes/2020-scaling-laws.md](../notes/2020-scaling-laws.md) ✅

- **历史问题**:模型越做越大却没有规律回答参数、数据和训练算力如何分配,昂贵 run 的最终效果只能事后知道。
- **一句话创新**:在其他资源不构成瓶颈时,测试 cross-entropy 随参数 N、数据 D、最优算力 C 分别按平滑幂律下降,可由小实验外推大训练。
- **核心公式**:`L(X)∝X^-α`;`α_N≈0.076, α_D≈0.095, α_C≈0.050`;log-log 坐标变成直线。
- **实验证据**:趋势覆盖约 6 个数量级参数与 8 个数量级计算;固定小数据时的过拟合可由 `N^0.74/D` 对齐;合理范围内 scale 比 depth/width 更主导。
- **相对前作**:从报告单个最大 checkpoint 转为拟合整族模型的连续响应曲线,把 scaling 从经验直觉变成预算工具。
- **后续影响**:直接指导 GPT-3 的“大参数、相对少 token、远未收敛早停”;predictable scaling 成为大模型研发方法。
- **局限**:Kaplan 得出的 `N_opt∝C^0.73,D∝C^0.27` 后被 Chinchilla 修正;WebText2/英语/Decoder-only 指数并非普适常数;更低 loss 不保证对齐与事实性。
- **幻灯片一张图**:[W6 Scaling Laws 到 GPT-3 ICL](../deck/assets/diagrams/2020-scaling-to-icl.svg),左侧三条 log-log 幂律线。

### [P0-10] Language Models are Few-Shot Learners (GPT-3, 2020) — Brown et al., OpenAI

> 📖 精读笔记:[../notes/2020-gpt3.md](../notes/2020-gpt3.md) ✅

- **历史问题**:预训练主干虽通用,每个新任务仍要收集大量标注、更新梯度并维护独立权重;GPT-2 的零样本能力又远弱于专用模型。
- **一句话创新**:把 causal LM 扩到 175B,系统证明模型无需更新权重,只凭 instruction 与 prompt 中少量 demonstrations 就能在推理时识别并执行许多任务。
- **方法要点**:96 层、`d_model=12288`、2,048 context、300B tokens、约 `3.14×10^23` FLOPs;比较 zero/one/few-shot,通常 few-shot 放 10-100 例。
- **实验证据**:LAMBADA few-shot 86.4 vs 旧 SOTA 68.0;TriviaQA closed-book 71.2;SuperGLUE 71.8 略高于 fine-tuned BERT-L 69.0,但低于 SOTA 89.0;2 位加法 175B 达 100%。
- **相对前作**:GPT-2 已有 zero-shot 个案,GPT-3 新增的是跨规模、跨任务的系统 ICL 证据;相对 T5 从统一训练接口进一步转向统一推理交互接口。
- **后续影响**:prompt engineering、通用模型 API 与 request-level task switching 成为默认范式;也暴露 base LM 与“听懂用户意图”之间的缺口,推动 instruction tuning/RLHF。
- **局限**:不是 instruction-tuned chatbot;ICL 不一定真从零学习且 few-shot 不总更好;SuperGLUE/NLI/阅读理解仍弱;存在污染、事实错误、偏见、滥用与高推理成本。
- **幻灯片一张图**:[W6 Scaling Laws 到 GPT-3 ICL](../deck/assets/diagrams/2020-scaling-to-icl.svg),右侧明确 `θ_after=θ_before`。

### [P0-11] Training Compute-Optimal Large Language Models (Chinchilla, 2022) — Hoffmann et al., DeepMind

- **精读笔记**:[✅ W7 完整笔记](../notes/2022-chinchilla.md)
- **历史问题**:按 Kaplan 配方训出的 GPT-3/Gopher 是否参数过大、数据欠喂?固定训练 FLOPs 时怎样分配模型参数 `N` 与训练 tokens `D`?
- **一句话创新**:400 多个训练实验表明计算最优的参数量和数据量都近似按算力平方根增长;本文制度下的工程经验约为 20 tokens/参数。
- **方法要点**:用训练曲线、9 组 IsoFLOP profiles 和联合 loss 拟合三条路线独立估计最优前沿;再按预测训练 70B/1.4T 的 Chinchilla 做大规模验证。
- **核心公式**:`L̂(N,D)=E+A/N^α+B/D^β`,`C≈6ND`;三种方法得到 `N_opt∝C^(0.46~0.50),D_opt∝C^(0.50~0.54)`。
- **实验证据**:同训练算力下,70B Chinchilla 胜 280B Gopher:MMLU 67.6 vs 60.0,BIG-bench 65.1 vs 54.4;闭卷问答与阅读理解也显著提升。
- **相对前作**:保留 Kaplan 的平滑幂律,修正其 `N∝C^0.73,D∝C^0.27` 资源分配;scaling 没被推翻,计算最优前沿被重画。
- **后续影响**:行业进入万亿 token 时代;LLaMA 等进一步超量训练小模型,把推理成本与模型生命周期纳入优化。
- **局限**:20:1 依赖当时的 Dense 架构、数据和训练制度;只优化训练 FLOPs,没有计入推理流量、数据质量、多 epoch、污染与安全成本。
- **幻灯片一张图**:[W7 IsoFLOP 与 Gopher/Chinchilla 对比](../deck/assets/diagrams/2022-chinchilla-isoflop.svg),必须标注“训练算力最优,不是普适部署最优”。

**P1 扩展**:PaLM (2022, 540B 工程报告);Emergent Abilities (2022, 涌现能力及其争议);GPT-4 Technical Report (2023, 多模态+可预测 scaling,细节未公开)。

---

## 阶段五:对齐与推理(05-alignment-reasoning)

**阶段问题**:模型能力强了,如何让它**听懂人话、符合人类偏好**?如何让它**真正会推理**?

### [P0-12] Training Language Models to Follow Instructions (InstructGPT, 2022) — Ouyang et al., OpenAI

- **精读笔记**:[✅ W8 完整笔记](../notes/2022-instructgpt.md)
- **历史问题**:GPT-3 的 next-token 目标擅长续写,却不保证遵循指令、真实或无害;模型能力与用户意图之间存在 objective mismatch。
- **一句话创新**:用 SFT → 奖励模型 → PPO 的 RLHF 管线,把人类对整段回答的相对偏好转成可优化的训练信号。
- **方法要点**:12,725 条示范训练 SFT;人给每题 4–9 个候选排序,用 33,207 条 prompts 训练 6B RM;PPO 追求 reward,同时以 KL 锚定 SFT 并混入预训练梯度(PPO-ptx)缓解能力回退。
- **核心公式**:`L_RM=−E log σ(r_w−r_l)`;`J=E[r_θ−β log(π_RL/π_SFT)]+γE_Dpretrain[log π_RL]`。
- **实验证据**:1.3B aligned model 被偏好于 175B GPT-3;175B InstructGPT 对同尺寸 GPT-3 胜率 `85±3%`;封闭域幻觉率从 41% 降到 21%。
- **相对前作**:从“用标签教唯一答案”扩展为“人比较开放式回答→学习奖励→策略探索”,并把真实 API prompts 上的人类盲评置于任务 accuracy 之前。
- **后续影响**:成为 ChatGPT 的经典技术前身,确立“预训练获得能力、后训练塑造行为”;PPO 复杂性又推动 DPO 等直接偏好优化方法。
- **局限**:偏好来自约 40 名筛选标注员与以英语为主的 API 用户,不等于普世人类价值;模型仍会偏见、幻觉和服从有害请求,RM 可被利用且 PPO 工程复杂。
- **幻灯片一张图**:[W8 RLHF 三阶段与两条护栏](../deck/assets/diagrams/2022-instructgpt-rlhf.svg),除 SFT→RM→PPO 外保留 KL 与预训练混合。

### [P0-13] Chain-of-Thought Prompting Elicits Reasoning (CoT, 2022) — Wei et al., Google

- **精读笔记**:[✅ W9 完整笔记](../notes/2022-cot.md)
- **历史问题**:标准 few-shot 只展示输入→答案,多步语义理解、规划与计算被压进一次预测;带 rationale 的全量微调数据又很昂贵。
- **一句话创新**:把少量示例改为 `<input, chain of thought, output>`,足够大的模型无需更新权重即可先生成自然语言中间步骤、再回答。
- **方法要点**:数学任务通常用 8 个手写 exemplars 与 greedy decoding;覆盖 GPT-3/LaMDA/PaLM 的多种规模以及算术、常识、符号与长度泛化任务。
- **核心机制**:将直接建模 `p(a|x)` 展开为 `p(r,a|x)`,让可变长 rationale `r` 充当外部 scratchpad;这不证明文本链就是内部因果推理。
- **实验证据**:PaLM 540B 在 GSM8K 从 17.9% 升到 56.9%(+39.0);StrategyQA 75.6 vs 旧 SOTA 69.4;收益主要在约 100B 以上模型出现。
- **相对前作**:GPT-3 证明 ICL 可识别任务,CoT 证明 in-context 示例还可规定**解题过程的形状**,把潜伏能力从直接答案中释放出来。
- **后续影响**:Self-Consistency/Zero-shot CoT/STaR/过程监督/test-time scaling;DeepSeek-R1 再把 prompt 唤起升级为 RL 塑造。
- **局限**:小模型常生成流畅但错误的步骤;CoT 可能事后合理化、过程错而答案巧合正确;更多 token 增加延迟、费用与风险暴露。
- **幻灯片一张图**:[W9 标准提示 vs CoT](../deck/assets/diagrams/2022-cot-prompting.svg),保留 `17.9%→56.9%` 与“可读不等于忠实”。

### [P0-14] Direct Preference Optimization (DPO, 2023) — Rafailov et al., Stanford

- **精读笔记**:[✅ W9 完整笔记](../notes/2023-dpo.md)
- **历史问题**:PPO-RLHF 要维护策略、reference、RM 与 value model,并在训练中反复 rollout;复杂、昂贵且对超参数敏感。
- **一句话创新**:把 KL 约束 RLHF 的最优策略解析式代回 Bradley-Terry 偏好模型,用变量替换消去显式 RM、配分函数与在线 RL loop。
- **方法要点**:固定 `π_ref`,在离线 `(x,y_w,y_l)` 上直接训练 `π_θ`;隐式奖励是 `β log(π_θ/π_ref)`,排错越严重的样本权重越高。
- **核心公式**:`L_DPO=−E log σ(β log[π_θ(y_w)/π_ref(y_w)]−β log[π_θ(y_l)/π_ref(y_l)])`。
- **实验证据**:TL;DR 摘要胜率约 61% vs PPO 57%;人类头对头偏好 DPO 58%;reward–KL frontier 甚至优于访问真奖励的 PPO-GT。
- **相对前作**:保留 InstructGPT 的成对偏好与 KL 思想,把“拟合奖励→用 RL 追奖励”改为一个可用普通 LM fine-tuning 栈训练的分类目标。
- **后续影响**:成为开源偏好对齐强基线,衍生 IPO/KTO/ORPO/SimPO 等;也推动对 offline support 与在线探索差异的研究。
- **局限**:依赖偏好模型、reference 和离线数据覆盖;仍可能过优化;论文最大只测到 6B,且大量评测使用受 prompt 影响的 GPT-4 judge。
- **幻灯片一张图**:[W9 PPO-RLHF vs DPO](../deck/assets/diagrams/2023-dpo-vs-ppo.svg),明确“消去 RM/RL loop,没有消去 reference 与偏好假设”。

### [P0-15] DeepSeek-R1: Incentivizing Reasoning Capability via RL (2025) — DeepSeek

- **精读笔记**:[✅ W12 提前完成](../notes/2025-deepseek-r1.md)
- **历史问题**:CoT 能用 prompt 唤起推理,o1 又展示 test-time reasoning 的威力,但长 CoT 如何通过公开、可扩展训练获得仍不清楚。
- **一句话创新**:R1-Zero 在 DeepSeek-V3-Base 上不用 reasoning SFT,只靠 GRPO 与规则可验证奖励,就自发形成延长思考、回溯和自检行为。
- **方法要点**:同题采样 16 个 outputs,以组内标准化 reward 代替 PPO value model;最终 R1 再加冷启动、rejection sampling、两轮 SFT/RL、偏好奖励与小模型蒸馏。
- **核心公式**:`A_i=(r_i−mean(r))/std(r)`;GRPO 用 clipped policy ratio、组内 advantage 与 reference KL 更新策略。
- **实验证据**:当前 PDF 中 R1-Zero AIME pass@1 从 15.6% 升到 77.9%,cons@16 86.7%;最终 R1 为 79.8%,MATH-500 97.3%,Codeforces rating 2029。
- **相对前作**:把 CoT 从提示期 scratchpad 变为训练期在线探索;把宽泛人类偏好奖励换成数学答案/代码测试等可验证 outcome。
- **后续影响**:公开 o1 风格 reasoning RL 路线,GRPO、verifier、synthetic reasoning traces 与 test-time scaling 成为 2025 主线。
- **局限**:纯 RL 结论只适用于 R1-Zero,最终 R1 是多阶段系统;开放任务难造可靠奖励,且存在 overthinking、语言混合、prompt 敏感、工具弱和安全风险。
- **幻灯片一张图**:[R1-Zero 准确率与长度同步增长](../deck/assets/diagrams/2025-deepseek-r1-evolution.svg),标注当前版本 `15.6→77.9`,避免混用旧版 71%。

**P1 扩展**:Deep RL from Human Preferences (2017, RLHF 源头);FLAN (2021, 指令微调解锁零样本);Self-Consistency (2022, 多路径投票);Constitutional AI (2022, AI 反馈替代人类标注);STaR (2022, 自举推理);Let's Verify Step by Step (2023, 过程奖励模型);Tree of Thoughts (2023, 搜索式推理)。

---

## 阶段六:RAG 与 Agent(06-rag-agents)

**阶段问题**:参数里装不下全世界的知识且会过时,模型如何**用外部知识和工具**?

### [P0-16] Retrieval-Augmented Generation for Knowledge-Intensive NLP (RAG, 2020) — Lewis et al., Meta

- **精读笔记**:[✅ W10 提前完成](../notes/2020-rag.md)
- **历史问题**:纯参数化 LM 的知识难更新、难溯源且会编造;传统 retrieve-then-read 又多为单任务抽取系统,不善于综合证据生成。
- **一句话创新**:将 DPR 检索的 Wikipedia passages 视为潜变量,与 BART 参数记忆结合,对 top-k 文档概率边缘化并以最终答案 loss 端到端训练。
- **方法要点**:约 21M 个 100-word passages + DPR/MIPS + BART-large;RAG-Sequence 为整段答案选文档,RAG-Token 允许每个 token 混合不同文档。
- **核心公式**:`p_seq(y|x)≈Σ_z p_η(z|x)∏_i p_θ(y_i|x,z,y_<i)`;Token 版把 `Σ_z` 移进逐 token 的 `∏_i`。
- **实验证据**:RAG-Sequence 在 NQ 达 44.5 EM、TriviaQA 56.8/68.0;Jeopardy 人评中 RAG 更 factual 42.7%,BART 更好仅 7.1%;换索引即可切换年份知识。
- **相对前作**:把 DPR 的非参数检索与通用生成器统一,无 passage 标签也能由答案 loss 学 retriever;不是今天常见的简单 top-k prompt 拼接。
- **后续影响**:奠定企业知识库、私域问答、引用与可更新外部记忆架构,推动 embedding/reranker/vector DB 技术栈。
- **局限**:检索与证据使用都可能失败;grounded 不等于 factual;推理更贵,且增加索引投毒、权限、隐私和 prompt injection 攻击面。
- **幻灯片一张图**:[参数记忆 + 非参数记忆](../deck/assets/diagrams/2020-rag-memory.svg),下半保留 RAG-Sequence/RAG-Token 概率差异。

### [P0-17] ReAct: Synergizing Reasoning and Acting (2022) — Yao et al., Princeton & Google

- **精读笔记**:[✅ W10 完成](../notes/2022-react.md)
- **历史问题**:CoT 能分步推理却可能虚构事实;Act-only 能接触环境却缺显式规划,二者尚未形成可纠错闭环。
- **一句话创新**:用 few-shot 轨迹让同一模型交替生成 Thought → Action → Observation,以语言推理指导工具调用,再用真实反馈更新后续决策。
- **方法要点**:将语言空间 `L` 与环境动作 `A` 合并;QA 调 Wikipedia Search/Lookup/Finish,ALFWorld/WebShop 则进行多步环境操作。
- **实验证据**:ALFWorld best-of-6 成功率 71%(Act 45%),WebShop 40.0%(Act 30.1%);虚构推理/事实从 CoT 的 14% 降至 6%。HotpotQA 上 ReAct 27.4 低于 CoT 29.4,混合策略最高 35.1。
- **相对前作**:CoT 只在参数记忆中推理,RAG 主要一次检索;ReAct 让模型在推理过程中主动、多轮地选择工具并吸收 observation。
- **后续影响**:形成现代 LLM agent 的最小循环;工具调用、浏览器/代码 agent 与工作流框架广泛采用相近 trajectory 结构。
- **局限**:无信息搜索占 23% 错误,还会循环与耗尽 context;工具不可靠、恶意 observation、权限和可见 Thought 忠实性仍是风险。
- **幻灯片一张图**:[Thought/Action/Observation 闭环](../deck/assets/diagrams/2022-react-loop.svg),底部同时保留决策提升和 HotpotQA 反例。

**P1 扩展**:WebGPT (2021, 人类反馈 + 浏览器);Toolformer (2023, 自监督学会调 API)。

---

## 阶段七:开源模型与效率革命(07-open-models-efficiency)

**阶段问题**:前沿能力能否开源复现?训练与推理成本能否降一个数量级?

### [P0-18] LLaMA: Open and Efficient Foundation Language Models (2023) — Touvron et al., Meta

- **精读笔记**:[✅ W11 完成](../notes/2023-llama.md)
- **历史问题**:前沿闭源模型难以研究;Chinchilla 优化固定训练 FLOPs,却未直接优化一个模型被长期反复调用时的总成本。
- **一句话创新**:只用公开可获得数据把 7B–65B 模型训练到 1.0–1.4T tokens,以更多训练换取更小、更便宜的部署模型。
- **方法要点**:decoder-only + RMSNorm + SwiGLU + RoPE + 2K context;数据混合以 CommonCrawl 67%、C4 15% 为主。
- **实验证据**:13B 在多数所测基准超过 GPT-3 175B,65B 与 Chinchilla/PaLM 竞争;但 MMLU 5-shot 平均 63.4,低于 Chinchilla 67.5 和 PaLM 69.3。
- **相对前作**:没有推翻 Chinchilla,而是把目标从一次训练 compute-optimal 扩展为训练 + 大量推理的生命周期成本。
- **后续影响**:开放权重推动 Alpaca/Vicuna、LoRA/QLoRA、量化与本地部署生态;RMSNorm/SwiGLU/RoPE 成为常见配方。
- **局限**:初版为非商业研究许可,并非 OSI 开源;base model 未对齐、英语中心、context 仅 2K,训练数据也非逐条透明。
- **幻灯片一张图**:[更小参数 × 更多数据](../deck/assets/diagrams/2023-llama-data-scale.svg),同时标注 MMLU 反例与开放许可边界。

### [P0-19] DeepSeek-V3 Technical Report (2024) — DeepSeek

- **精读笔记**:[✅ W11 提前完成](../notes/2024-deepseek-v3.md)
- **历史问题**:MoE 虽能稀疏激活,却带来 KV cache、负载不均、跨机 all-to-all 和低精度稳定性难题;前沿训练已是算法与系统的共同瓶颈。
- **一句话创新**:以 MLA、细粒度 MoE、动态 expert bias、MTP、FP8 与 DualPipe 协同设计,让 671B 总参数模型每 token 只激活 37B。
- **方法要点**:1 shared + 256 routed experts、top-8;MLA 低秩压缩 KV;MTP 预测下一 token 外再多一个;2,048 张 H800 上训练 14.8T tokens。
- **实验证据**:Base MMLU 87.1、HumanEval 65.2;Chat AIME 39.2、Arena-Hard 85.5;全程无不可恢复 loss spike。官方运行共 2.788M H800 GPU-hours。
- **相对前作**:MLA 始于 V2,各组件也非都首次提出;V3 的推进是把稀疏架构、FP8 数值稳定性与通信调度共同扩展到旗舰规模。
- **后续影响**:成为 DeepSeek-R1 底座,推动业界以架构—并行—硬件拓扑协同和透明 GPU-hour 账本讨论模型效率。
- **局限**:671B 权重部署仍重,推荐单元可达 40 nodes/320 GPUs;557.6 万美元仅为官方 runs 估算,不含研发、数据、人员、硬件与服务;主方法虽称无辅助损失,仍有极小序列级辅助项。
- **幻灯片一张图**:[671B→37B 的协同设计](../deck/assets/diagrams/2024-deepseek-v3-codesign.svg),底部保留 official-runs-only 成本脚注。

**P1 扩展**:LLaMA-2 (2023, 开源+对齐完整管线);Mistral-7B (2023, GQA+滑窗);Mixtral (2024, 开源 MoE);LoRA (2021, 低秩适配微调);QLoRA (2023, 4bit 微调);DeepSeek-V2 (2024, MLA 首次提出)。

---

## 阶段八:系统工程(08-systems)——全部 P1,slides 一页带过

**阶段问题**:千亿模型如何训得动、跑得起?

| 论文 | 年份 | 一句话 |
|------|------|--------|
| Megatron-LM | 2019 | 张量并行:把单层矩阵乘切到多卡 |
| ZeRO | 2019 | 优化器状态/梯度/参数分片,消灭显存冗余 |
| Switch Transformer | 2021 | MoE 简化到每 token 选 1 个专家,万亿参数可训 |
| FlashAttention | 2022 | IO 感知的精确注意力:不落显存的分块计算,快 2–4 倍 |
| Speculative Decoding | 2022 | 小模型起草、大模型验证,推理加速无损 |
| GQA | 2023 | 分组共享 KV 头,大幅压缩 KV cache |
| vLLM / PagedAttention | 2023 | 用虚拟内存分页思想管理 KV cache,吞吐提升数倍 |

**幻灯片一张图**:一张"训练侧(并行/显存/MoE)+ 推理侧(FlashAttn/KV cache/投机解码)"的全景导图。

---

## 阶段九:前沿观察(09-frontier-watch)——P2,暂不武断称为经典

> 滚动更新区。入选标准:可能在 2–3 年后回看成为经典,但现在下结论为时尚早。

- **推理与 test-time scaling**:OpenAI o 系列(未发论文)、Kimi K1.5、s1(简单蒸馏+预算控制即可复现测试时扩展)。
- **开源旗舰迭代**:Qwen3、Llama 4、Kimi K2(agentic 训练)。
- **非 Transformer 路线**:Mamba/SSM 状态空间模型、混合架构。
- **多模态原生化**:早期融合的 omni 模型。
- **Agent RL**:端到端强化学习训练的搜索/编码 Agent。

维护方式:每季度回顾一次,证明持久影响力的论文升入对应阶段目录并给 P1/P0 定级。

---

## 附:给分享者的三条主线叙事

把 19 篇 P0 串成三句话,便于 30 页 slides 收尾:

1. **表示的演进**:词是向量(NNLM/Word2Vec)→ 句子是向量(Seq2Seq)→ 上下文即表示(Attention/Transformer)。
2. **范式的演进**:每任务一个模型(pre-2018)→ 预训练+微调(GPT-1/BERT/T5)→ 预训练+提示(GPT-3)→ 预训练+对齐(InstructGPT/DPO)→ 预训练+推理 RL(R1)。
3. **杠杆的演进**:更大参数(Scaling Laws)→ 更多数据(Chinchilla)→ 更好对齐(RLHF)→ 更多思考时间(CoT/R1)→ 更省的系统(V3)。

---

*文档版本:v1.2(2026-07-19):19 篇 P0 精读 + 16 张原创图 + 可放映 slides;Transformer 已增加 QKV/Multi-head/复杂度专题;P1 第一批 4/29 已扫读。*
