---
marp: true
theme: default
paginate: true
size: 16:9
header: 'LLM 经典论文演进史 · 公司内部分享'
footer: 'LLM Classics Atlas · 2026'
style: |
  section {
    font-family: "PingFang SC", "Noto Sans CJK SC", sans-serif;
    font-size: 26px;
    background: #f8fafc;
    color: #0f172a;
    padding: 56px 68px;
  }
  section.cover {
    background: linear-gradient(135deg, #1e1b4b 0%, #4338ca 55%, #7c3aed 100%);
    color: #fff;
    justify-content: center;
  }
  section.cover h1 { font-size: 62px; color: #fff; border: 0; margin-bottom: 8px; }
  section.cover h2 { font-size: 30px; color: #c7d2fe; font-weight: 400; border: 0; }
  section.cover strong { color: #fde68a; }
  section.cover .small { color: #c7d2fe; }
  section.divider {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    color: #fff;
    justify-content: center;
  }
  section.divider h1 { color: #fff; font-size: 52px; border: 0; }
  section.divider h2 { color: #93c5fd; font-weight: 500; border: 0; }
  section.divider .q { color: #fbbf24; font-size: 30px; margin-top: 24px; }
  h1 { font-size: 40px; color: #1e293b; border-bottom: 4px solid #6366f1; padding-bottom: 10px; }
  h2 { font-size: 30px; color: #334155; }
  strong { color: #4338ca; }
  em { color: #0891b2; font-style: normal; font-weight: 600; }
  code { background: #eef2ff; color: #3730a3; padding: 2px 8px; border-radius: 6px; }
  table { font-size: 22px; }
  th { background: #4338ca; color: #fff; }
  section.fig { padding: 0; }
  ul { line-height: 1.6; }
  .small { font-size: 20px; color: #64748b; }
  .formula { font-size: 30px; text-align: center; background: #eef2ff; color: #312e81; padding: 18px 22px; border-radius: 14px; margin: 14px 0; }
  .takeaway { background: #ecfdf5; color: #065f46; border-left: 8px solid #10b981; padding: 14px 20px; margin-top: 18px; }
  .warning { background: #fff7ed; color: #9a3412; border-left: 8px solid #f97316; padding: 14px 20px; margin-top: 18px; }
---

<!-- _class: cover -->
<!-- _paginate: false -->
<!-- _header: '' -->
<!-- _footer: '' -->

# LLM 经典论文演进史

## 从词向量到推理强化学习 · 一张持续扩展的经典地图

<br>

面向应届毕业生的内部分享 · LLM Classics Atlas
**19 篇 P0 主线论文 · 不胜在多,而胜在精**

<!--
开场:这不是论文清单,而是一条主线故事。我们只挑 19 篇"缺了它历史就断"的论文,把 20 年 LLM 演进串成一条可讲的线。今天讲完,你会有一张能自己往下扩展的地图,而不是一堆孤立的名词。
-->

---

# 怎么读这份地图

**一条主线,九个阶段,三档优先级**

- **P0(19 篇)**:分享必须讲清的历史主线 —— 今天的主角
- **P1(29 篇)**:架构、训练系统、方法扩展 —— 按兴趣扫读
- **P2**:2025–2026 前沿观察 —— 暂不武断称为经典,每季度回顾

每篇论文用同一套九字段拆解:
`历史问题 → 一句话创新 → 方法 → 核心公式 → 实验证据 → 相对前作 → 后续影响 → 局限 → 一张图`

<span class="small">配套仓库:19 篇中文精读笔记 + 16 张原创讲解图 + 论文 PDF + 12 周阅读计划</span>

<!--
强调方法论:每篇都问同样九个问题,尤其是"相对前作新增了什么"——这是把论文串成线的关键。读论文不是记结论,是理解每一步为什么必须发生。
-->

---

# 全景:20 年演进逻辑

```
神经语言模型 (2003)  →  词向量 (2013)  →  Seq2Seq (2014)  →  Attention (2015)
   →  Transformer (2017)
   →  预训练与迁移 (2018–19: GPT-1 / BERT / T5)
   →  Scaling Law 与 In-context Learning (2020–22: GPT-3 / Kaplan / Chinchilla)
   →  Instruction Tuning / RLHF / DPO (2022–23)
   →  Chain-of-Thought 与推理强化学习 (2022–25: CoT / DeepSeek-R1)
   →  RAG / Tool / Agent (2020–23)
   →  开源模型与效率革命 (2023–24: LLaMA / DeepSeek-V3)
   →  系统工程 (MoE / FlashAttention / vLLM)
```

<!--
先给全景,让听众心里有地图。注意这条链不是线性时间,而是"能力叠加":每个阶段解决上一阶段暴露出的瓶颈。表示→架构→规模→对齐→推理→工具→效率。
-->

---

# 时间线:19 篇 P0

| 年份 | 论文 |
|------|------|
| 2003 · 2013 | NNLM · Word2Vec |
| 2014 · 2015 | Seq2Seq · Bahdanau Attention |
| 2017 | **Transformer** |
| 2018 · 2019 | GPT-1 · BERT · T5 |
| 2020 | GPT-3 · Scaling Laws · RAG |
| 2022 | Chinchilla · InstructGPT · CoT · ReAct |
| 2023 | LLaMA · DPO |
| 2024 · 2025 | DeepSeek-V3 · DeepSeek-R1 |

<!--
Transformer(2017)是全场枢纽:它之前是"如何表示与对齐",它之后所有主角都是它的变体。可以让听众记住三个时间锚点:2017 Transformer、2020 GPT-3、2022 ChatGPT 背后的 InstructGPT。
-->

---

# 三条主线叙事(全片收束)

**① 表示的演进**
词是向量(NNLM/Word2Vec)→ 句子是向量(Seq2Seq)→ 上下文即表示(Attention/Transformer)

**② 范式的演进**
每任务一个模型 → 预训练+微调(GPT-1/BERT/T5)→ 预训练+提示(GPT-3)
→ 预训练+对齐(InstructGPT/DPO)→ 预训练+推理 RL(R1)

**③ 杠杆的演进**
更大参数(Scaling Laws)→ 更多数据(Chinchilla)→ 更好对齐(RLHF)
→ 更多思考时间(CoT/R1)→ 更省的系统(V3)

<!--
这三句话是整场的"记忆锚点"。建议开场先埋一句、结尾再回收。如果听众只记住三句话,就是这三条。
-->

---

<!-- _class: divider -->

# 阶段一 · 基础
## 神经语言模型与词向量

<div class="q">阶段问题:语言如何变成机器可学习的连续向量?<br>n-gram 的稀疏性瓶颈如何突破?</div>

<!--
过渡:在深度学习之前,词是离散符号,彼此毫无关系。这一阶段的突破是"把词变成向量",让相似的词共享统计强度。
-->

---

<!-- _class: fig -->
<!-- _header: '' -->
<!-- _footer: '' -->
<!-- _paginate: false -->
![bg fit](../deck/assets/diagrams/2003-nnlm-architecture.svg)

<!--
NNLM(Bengio 2003):第一次用神经网络同时学"词向量"和"语言模型"。查表矩阵 C 就是今天所有 LLM 第一层的祖先。关键数字:Brown 语料困惑度比最好 n-gram 低 24%。局限:softmax 输出层是计算瓶颈,慢——这直接催生了下一篇。
-->

---

<!-- _class: fig -->
<!-- _header: '' -->
<!-- _footer: '' -->
<!-- _paginate: false -->
![bg fit](../deck/assets/diagrams/2013-word2vec-analogy.svg)

<!--
Word2Vec(Mikolov 2013):砍掉隐藏层,十亿词一天训完。king−man+woman≈queen 说明向量空间里有语义代数。核心信念:"简单目标+海量数据 > 复杂模型+小数据"——这是 scaling 思想的第一次预演。注意:负采样其实来自同年 NIPS 姊妹篇,本文用的是层次 softmax。
-->

---

<!-- _class: divider -->

# 阶段二 · 序列建模
## Seq2Seq 与 Attention

<div class="q">阶段问题:如何让网络处理"一个序列进、另一个序列出"?<br>固定向量的信息瓶颈如何拆除?</div>

<!--
翻译任务逼出了 Encoder-Decoder。但把整句压进一个向量会丢信息,长句尤其糟——Attention 就是为解决这个瓶颈而生。
-->

---

<!-- _class: fig -->
<!-- _header: '' -->
<!-- _footer: '' -->
<!-- _paginate: false -->
![bg fit](../deck/assets/diagrams/2015-bahdanau-attention-bottleneck.svg)

<!--
一张图讲两篇:Seq2Seq(Sutskever 2014)用两个 LSTM 首尾相接,中间一个固定向量是信息瓶颈(倒序输入的 trick 让 BLEU 从 25.9 升到 30.6)。Bahdanau(2015)让解码每步动态"注意"源句不同位置,瓶颈被拆除,长句 BLEU 不再衰减(全测试集 28.45 vs 固定向量 17.82)。Attention 从这里诞生,三年后成为 Transformer 的唯一机制。
-->

---

<!-- _class: divider -->

# 阶段三 · 架构与预训练
## Transformer / GPT-1 / BERT / T5

<div class="q">阶段问题:能否彻底抛弃 RNN 实现并行训练?<br>预训练能否成为 NLP 的通用底座?</div>

<!--
本阶段是全片的核心。Transformer 解决"并行+长程",然后 GPT-1/BERT/T5 三条路线分别探索"怎么用预训练"。
-->

---

<!-- _class: fig -->
<!-- _header: '' -->
<!-- _footer: '' -->
<!-- _paginate: false -->
![bg fit](../deck/assets/diagrams/2017-transformer-qkv.svg)

<!--
Transformer(Vaswani 2017):全片枢纽。一行公式 Attention(Q,K,V)=softmax(QKᵀ/√d)V 是现代 LLM 最重要的公式。任意两 token 距离恒为 1、训练完全并行。WMT'14 英德 28.4 BLEU,base 版 8 卡 12 小时训完。之后 GPT 取 Decoder、BERT 取 Encoder、T5 保留两者。这一页可以多花时间,手推一遍 QKV。
-->

---

# Q、K、V：一次检索式的信息聚合

| 投影 | 直觉 | 在“猫趴在垫子上,它睡着了”中的角色 |
|---|---|---|
| **Query** | 当前 token 想找什么 | “它”在寻找自己的指代对象 |
| **Key** | 每个 token 可以被怎样匹配 | “猫”“垫子”“睡着”分别提供匹配线索 |
| **Value** | 匹配后真正传递什么信息 | 把高权重 token 的内容汇入“它”的新表示 |

<div class="formula">Q = XW<sub>Q</sub>　K = XW<sub>K</sub>　V = XW<sub>V</sub><br>Attention(Q,K,V) = softmax(QK<sup>T</sup>/√d<sub>k</sub>)V</div>

**四步手推**：投影 Q/K/V → 计算相似度 → softmax 归一化 → 对 V 加权求和

<div class="takeaway">Attention 不只是“看哪里”，而是为每个 token 动态重写一份上下文化表示。</div>

<!--
这一页真正手推 QKV。拿“它”举例：先把每个 token 通过三组可学习矩阵投影。Q 表达当前位置的检索需求，K 是可匹配的索引，V 是被取回的内容。QK 转置得到所有两两分数，除以根号 dk 防止维度大时点积方差过大、softmax 过饱和；归一化后对 V 加权。强调这些分数是示意性的学习结果，不是人为写入“指代”规则。
-->

---

# Multi-head、Mask、Cross-attention 各司其职

<div class="formula">head<sub>i</sub> = Attention(QW<sub>i</sub><sup>Q</sup>, KW<sub>i</sub><sup>K</sup>, VW<sub>i</sub><sup>V</sup>)　·　MultiHead = Concat(head<sub>1</sub>…head<sub>h</sub>)W<sup>O</sup></div>

| 模块 | Q 来自 | K / V 来自 | 可见范围 |
|---|---|---|---|
| Encoder self-attention | Encoder 当前层 | 同一序列 | 全部位置 |
| Decoder masked self-attention | Decoder 当前层 | 已生成序列 | 只看当前及之前 |
| Encoder-decoder attention | Decoder | Encoder 输出 | 完整源序列 |

- **Multi-head**：在不同投影子空间并行聚合，不必把所有关系挤进一张注意力图
- **Causal mask**：把未来位置分数设为 `-∞`，softmax 后权重为 0

<div class="warning">注意力头可以呈现位置、指代或句法模式，但“某个头固定负责某种语义”不是机制保证。</div>

<!--
上一页解释单头，这一页解释为什么还要多头和 mask。每个 head 有独立投影，最后拼接再映射；这增加的是表示子空间，不应过度拟人化成固定“语法头”。再区分三种 attention：Encoder 全看，Decoder 因自回归必须遮未来，Cross-attention 用 Decoder 的 query 去读 Encoder 的 key/value。GPT 类模型只保留 masked decoder self-attention；BERT 只保留 encoder self-attention；原始翻译 Transformer 三种都有。
-->

---

# Transformer 赢在并行与短路径，代价是二次复杂度

| 层类型 | 单层复杂度 | 顺序操作数 | 最长依赖路径 |
|---|---:|---:|---:|
| Self-attention | `O(n²d)` | `O(1)` | `O(1)` |
| Recurrent | `O(nd²)` | `O(n)` | `O(n)` |
| Convolutional | `O(knd²)` | `O(1)` | `O(logₖ n)` |

- **训练杠杆**：序列内 token 可并行，GPU 能一次做大矩阵乘
- **建模杠杆**：任意两 token 一层直接交互，长程信号无需走过 n 个 RNN step
- **完整 block**：Attention 之外还有 residual、LayerNorm、position-wise FFN 与位置编码

<div class="warning">Self-attention 的 `O(n²)` 时间/显存随上下文增长迅速；FlashAttention、稀疏注意力、线性注意力与 KV-cache 优化都从这里长出来。</div>

<!--
这是 Transformer 为什么能 scale 的答案。原论文 Table 1 对比了复杂度、顺序操作和最大路径。RNN 单步不一定更贵,但必须按 n 步串行；self-attention 的路径长度恒为 1,并且整句能并行。代价是 n 平方注意力矩阵。提醒：Transformer 绝不等于只有 Attention，FFN 往往占更多参数和 FLOPs；原论文使用 post-norm，现代大模型常改成 pre-norm 改善深层训练稳定性。这一页自然接到后面的系统工程。
-->

---

<!-- _class: fig -->
<!-- _header: '' -->
<!-- _footer: '' -->
<!-- _paginate: false -->
![bg fit](../deck/assets/diagrams/2018-gpt1-vs-bert.svg)

<!--
一张图讲两篇路线分叉:GPT-1(2018)用 Decoder 单向、生成式预训练+微调,9/12 任务 SOTA。BERT(2018)用 Encoder 双向、Masked LM 完形填空,GLUE 80.5 碾压。当时 BERT 风头更盛(理解任务强),但后来规模化竞赛是 Decoder-only 路线胜出——这个"历史反转"值得讲。
-->

---

<!-- _class: fig -->
<!-- _header: '' -->
<!-- _footer: '' -->
<!-- _paginate: false -->
![bg fit](../deck/assets/diagrams/2019-t5-text-to-text.svg)

<!--
T5(Raffel 2019):把翻译/分类/摘要/回归全部统一成"文本进、文本出",再做地毯式消融。它的意义不只是模型,而是"用自然语言描述任务"这个思想——直接预告了后来的 instruction tuning。C4 数据集也从这里来。
-->

---

<!-- _class: divider -->

# 阶段四 · 规模
## Scaling Laws / GPT-3 / Chinchilla

<div class="q">阶段问题:模型做大有没有尽头?<br>参数、数据、算力应该如何分配?</div>

<!--
这一阶段把"要不要做大"从信仰问题变成算术问题,再由 GPT-3 验证收益、Chinchilla 修正配比。
-->

---

<!-- _class: fig -->
<!-- _header: '' -->
<!-- _footer: '' -->
<!-- _paginate: false -->
![bg fit](../deck/assets/diagrams/2020-scaling-to-icl.svg)

<!--
一张图讲两篇:Scaling Laws(Kaplan 2020)发现损失随参数/数据/算力呈幂律平滑下降,横跨 7 个数量级——直接促成 GPT-3 立项。GPT-3(2020)175B 参数验证了预言,并带来 In-context Learning:不更新权重、prompt 里给几个例子就能做新任务。范式从"预训练+微调"变成"预训练+提示"。但 GPT-3 会幻觉、不听指令——这催生了下一阶段的对齐。
-->

---

<!-- _class: fig -->
<!-- _header: '' -->
<!-- _footer: '' -->
<!-- _paginate: false -->
![bg fit](../deck/assets/diagrams/2022-chinchilla-isoflop.svg)

<!--
Chinchilla(Hoffmann 2022):修正 Kaplan。同样算力下,参数和数据应当等比例增长(约 20 tokens/参数)。70B 的 Chinchilla 全面击败 4 倍大的 280B Gopher。结论:此前的大模型普遍"参数过大、数据欠喂"。全行业从此转向"小模型、多数据"。
-->

---

<!-- _class: divider -->

# 阶段五 · 对齐与推理
## InstructGPT / CoT / DPO / DeepSeek-R1

<div class="q">阶段问题:模型能力强了,如何让它听懂人话、符合偏好?<br>又如何让它真正会推理?</div>

<!--
本阶段回答"能力≠有用"。对齐把已有能力释放出来,推理让模型学会多想一会儿。这是 ChatGPT 之后最热的战场。
-->

---

<!-- _class: fig -->
<!-- _header: '' -->
<!-- _footer: '' -->
<!-- _paginate: false -->
![bg fit](../deck/assets/diagrams/2022-instructgpt-rlhf.svg)

<!--
InstructGPT(Ouyang 2022):ChatGPT 的直接技术基础,必讲图。SFT→奖励模型→PPO 三步 RLHF 管线,把"人类偏好"变成优化目标。震撼结论:1.3B 的 InstructGPT 输出被人类偏好超过 175B 的 GPT-3——对齐比单纯变大更重要。
-->

---

<!-- _class: fig -->
<!-- _header: '' -->
<!-- _footer: '' -->
<!-- _paginate: false -->
![bg fit](../deck/assets/diagrams/2022-cot-prompting.svg)

<!--
Chain-of-Thought(Wei 2022):在示例里展示中间推理步骤,模型就会一步步想。PaLM 540B 在 GSM8K 从 18% 跳到 57%。关键:CoT 的收益只在大模型上"涌现",小模型无效。它发现推理是大模型的潜伏能力,只需正确唤起——这是 o1/R1 长思维链的思想源头。
-->

---

<!-- _class: fig -->
<!-- _header: '' -->
<!-- _footer: '' -->
<!-- _paginate: false -->
![bg fit](../deck/assets/diagrams/2023-dpo-vs-ppo.svg)

<!--
DPO(Rafailov 2023):把 RLHF 的复杂 PPO 循环用数学变换消掉,"你的语言模型偷偷就是个奖励模型"。一个简单的分类损失就能做偏好优化。意义:把对齐从大厂专属工程变成一张 GPU 卡也能做,开源社区对齐由此爆发。
-->

---

<!-- _class: fig -->
<!-- _header: '' -->
<!-- _footer: '' -->
<!-- _paginate: false -->
![bg fit](../deck/assets/diagrams/2025-deepseek-r1-evolution.svg)

<!--
DeepSeek-R1(2025):把 CoT 从"prompt 唤起"升级为"RL 训得的内生能力"。纯强化学习(GRPO+可验证奖励)让 R1-Zero 无需任何 SFT 就自发涌现反思、自我纠错("aha moment"),回答长度自动增长。AIME 2024 从 15.6% 升到 77.9%,达到 o1 同级,且完全开源。把 RLHF 的"人类偏好奖励"换成"可验证正确性奖励"。
-->

---

<!-- _class: divider -->

# 阶段六 · 知识与工具
## RAG 与 Agent

<div class="q">阶段问题:参数里装不下全世界的知识且会过时,<br>模型如何用外部知识和工具?</div>

<!--
参数化记忆有三个硬伤:无法更新、无法溯源、容易幻觉。RAG 用检索补知识,ReAct 让模型用工具。
-->

---

<!-- _class: fig -->
<!-- _header: '' -->
<!-- _footer: '' -->
<!-- _paginate: false -->
![bg fit](../deck/assets/diagrams/2020-rag-memory.svg)

<!--
RAG(Lewis 2020):生成前先检索,把"参数化记忆"和"非参数化记忆(向量库)"结合。知识更新只需换索引、不用重训。它是 2023 年后几乎所有企业级 LLM 应用的默认架构,也催生了整个向量数据库行业。
-->

---

<!-- _class: fig -->
<!-- _header: '' -->
<!-- _footer: '' -->
<!-- _paginate: false -->
![bg fit](../deck/assets/diagrams/2022-react-loop.svg)

<!--
ReAct(Yao 2022):Thought→Action→Observation 交替循环,推理指导行动、行动结果反哺推理。现代 LLM Agent 的最小闭环。防误读:ReAct 单独并非处处胜过 CoT——HotpotQA 上 27.4 反而低于 CoT 29.4,最强是二者组合(35.1)。它的价值是可交互、可纠错的轨迹结构。
-->

---

<!-- _class: divider -->

# 阶段七 · 开源与效率
## LLaMA / DeepSeek-V3

<div class="q">阶段问题:前沿能力能否开源复现?<br>训练与推理成本能否降一个数量级?</div>

<!--
GPT-3 之后最强模型全部闭源。这一阶段是开源社区的反击,以及"系统工程即竞争力"的集中展示。
-->

---

<!-- _class: fig -->
<!-- _header: '' -->
<!-- _footer: '' -->
<!-- _paginate: false -->
![bg fit](../deck/assets/diagrams/2023-llama-data-scale.svg)

<!--
LLaMA(Touvron 2023):只用公开数据,把 Chinchilla 思路推向极致——为了推理便宜,故意"过训练"小模型(13B 喂 1T tokens)。RMSNorm+SwiGLU+RoPE+Decoder-only 成为此后开源模型的标准配方。防误读:初版是"开放权重研究发布",不是 OSI 开源;"13B 超 GPT-3"只对多数所测基准,MMLU 平均 63.4 仍低于 Chinchilla 67.5。
-->

---

<!-- _class: fig -->
<!-- _header: '' -->
<!-- _footer: '' -->
<!-- _paginate: false -->
![bg fit](../deck/assets/diagrams/2024-deepseek-v3-codesign.svg)

<!--
DeepSeek-V3(2024):671B 总参/37B 激活的 MoE,算法×系统协同设计的教科书。MLA 压缩 KV cache + 细粒度 MoE + FP8 训练 + DualPipe + MTP。14.8T tokens 全程无不可恢复的 loss spike。防误读:557.6 万美元只是官方训练运行账本,不含研发/消融/数据/人力。它是 R1 的基座。
-->

---

<!-- _class: divider -->

# 阶段八 · 系统工程
## 训得动、跑得起

<div class="q">阶段问题:千亿模型如何训得动、跑得起?<br>(本阶段全部 P1,一页带过)</div>

<!--
这些是把前面所有模型"变成现实"的底层工程。面试和实战常问,但历史主线上一页足够。
-->

---

# 系统工程全景(P1)

| 论文 | 年 | 一句话 |
|------|----|--------|
| Megatron-LM | 2019 | 张量并行:把单层矩阵乘切到多卡 |
| ZeRO | 2019 | 优化器/梯度/参数分片,消灭显存冗余 |
| Switch Transformer | 2021 | MoE 每 token 选 1 专家,万亿参数可训 |
| FlashAttention | 2022 | IO 感知精确注意力,不落显存,快 2–4× |
| Speculative Decoding | 2022 | 小模型起草、大模型验证,无损加速 |
| GQA | 2023 | 分组共享 KV 头,压缩 KV cache |
| vLLM / PagedAttention | 2023 | 用虚拟内存分页管理 KV cache,吞吐数倍 |

<span class="small">训练侧:并行 / 显存 / MoE　·　推理侧:FlashAttn / KV cache / 投机解码</span>

<!--
不用逐个讲,给一个框架:训练侧解决"装得下、算得快",推理侧解决"服务得起"。想深入的同学看 `references/paper_manifest.csv` 中 `08-systems` 阶段的 P1 清单。
-->

---

<!-- _class: divider -->

# 阶段九 · 前沿观察
## 2025–2026 · 暂不称经典

<div class="q">滚动更新区:可能 2–3 年后回看成为经典,<br>但现在下结论为时尚早</div>

<!--
诚实很重要:前沿不等于经典。这一区每季度回顾,证明持久影响力的才升级进主线。
-->

---

# 前沿观察清单(P2)

- **推理与 test-time scaling**:OpenAI o 系列、Kimi K1.5、s1(极简复现测试时扩展)
- **开源旗舰迭代**:Qwen3、Llama 4、Kimi K2(agentic 训练)
- **非 Transformer 路线**:Mamba / SSM 状态空间模型、混合架构
- **多模态原生化**:早期融合的 omni 模型
- **Agent RL**:端到端强化学习训练的搜索 / 编码 Agent

<span class="small">维护方式:每季度回顾,持久者升入对应阶段并定级 P1/P0</span>

<!--
给新人一个"如何持续跟进"的方法,而不是一份会过期的清单。重点是判断力:什么样的论文值得从 P2 升到 P0?——看它是否改变了后续所有人的做法。
-->

---

# 给应届生的学习路径

**1. 先建地图,再填细节** —— 先记住九个阶段和三条主线,再逐篇深入
**2. 每篇只问一件事** —— "它相对前作新增了什么?" 这是把论文串成线的钥匙
**3. 一手读经典,二手读综述** —— P0 必须读原文,P1/P2 可先读笔记
**4. 动手复现一行公式** —— Attention、Scaling Law、DPO 各手推一遍
**5. 用地图持续扩展** —— 前沿论文先进 P2,季度回顾再定级

<span class="small">配套:仓库内 12 周阅读计划 + 精读笔记模板,可直接照着走</span>

<!--
把"读论文"变成可执行的习惯。最想传递的是第 2 点:不要记结论,要理解每一步为什么必须发生。这样你面对任何新论文,都能自己判断它在地图上的位置。
-->

---

<!-- _class: cover -->
<!-- _paginate: false -->
<!-- _header: '' -->
<!-- _footer: '' -->

# 一张会生长的地图

## 表示 → 架构 → 规模 → 对齐 → 推理 → 工具 → 效率

<br>

**19 篇 P0 只是骨架,Atlas 会随你持续扩展**

<span class="small">仓库:精读笔记 · 原创图 · 论文 PDF · 阅读计划　|　欢迎补充与勘误</span>

<!--
收尾回收三条主线。留一句行动号召:这份 Atlas 不是我的,是我们团队的——欢迎每个人往里加论文、纠错、画新图。谢谢。
-->
