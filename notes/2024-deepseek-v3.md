# DeepSeek-V3 Technical Report（2024）

- **作者/机构**：DeepSeek-AI
- **链接**：arXiv:2412.19437 · `papers/P0-19_2024_deepseek-v3.pdf`
- **档位**：P0
- **所属阶段**：07-open-models-efficiency
- **精读日期**：2026-07-19（W11 提前）

> 成本提醒：常见的“557.6 万美元”是按 2 美元/H800 GPU-hour 估算的正式预训练、上下文扩展和后训练运行费用；明确不含前期研究、消融、数据、人员、硬件资本开支与线上推理，不能称为模型完整研发成本。

## 1. 历史问题

稠密模型每个 token 都激活全部参数，能力扩张会直接抬高训练与推理 FLOPs。MoE 能扩大总容量而只激活少数专家，却引入负载失衡、跨机通信和巨大 KV cache；低精度训练又可能不稳定。前沿开放模型想追赶闭源旗舰，瓶颈已经不是单个架构点子，而是算法、数值格式、通信拓扑与训练系统能否共同成立。

论文要证明：在 2,048 张 H800 上，能否用稀疏 671B 模型、14.8T tokens 和 FP8 大规模稳定训练，同时把每 token 激活量压到 37B，并给出可核验的正式运行成本。

## 2. 一句话创新

以 MLA、细粒度 DeepSeekMoE、动态偏置负载均衡、MTP、FP8 和 DualPipe 协同设计，让 671B 总参数模型每 token 只激活 37B，并用 2.788M H800 GPU-hours 完成官方训练流程。

## 3. 方法结构

### 3.1 671B 容量，37B 激活

- 61 层 Transformer，hidden size 7,168，128 个 attention heads。
- 前 3 个 FFN 为 dense，之后为 MoE。
- 每个 MoE 层含 1 个 shared expert + 256 个 routed experts，每 token 选择 8 个 routed experts，跨节点最多 4 个。
- 总参数 671B，但每 token 激活约 37B，兼顾容量与计算量。

### 3.2 MLA：压缩 KV cache

Multi-head Latent Attention 不缓存每个 head 的完整 K/V，而把它们联合压缩到低秩 latent `c_KV`，只额外保存解耦 RoPE key。推理时从 latent 投影恢复各 head 的 K/V，显著降低长上下文 KV cache。

### 3.3 路由均衡：主方法无全局辅助损失

传统 MoE 用 auxiliary loss 迫使专家均衡，可能干扰语言建模目标。V3 为每个专家维护 bias `b_i`：过载时下调，欠载时上调；bias 只影响 top-k 选择，不进入门控权重。需精确说明：主负载均衡是 auxiliary-loss-free，但仍保留极小的 sequence-wise auxiliary loss `α = 0.0001` 防止单序列极端失衡。

### 3.4 MTP、FP8 与 DualPipe

- **Multi-Token Prediction**：训练时同时预测下一个和再下一个 token（`D=1` 附加预测头），为表示提供更密集监督；常规推理可丢弃，也可用于 speculative decoding。
- **FP8 mixed precision**：在关键矩阵乘使用 FP8，并通过细粒度缩放与高精度累积维持稳定。
- **DualPipe**：双向流水调度重叠 forward/backward 的计算与跨节点 all-to-all；训练使用 16-way pipeline、64-way expert parallel、ZeRO-1 data parallel，无 tensor parallelism。

训练语料 14.8T tokens，128K BPE 词表；预训练 context 4K，随后以 YaRN 两阶段扩到 32K、128K。

## 4. 核心公式

MoE top-k 路由以亲和度和动态 bias 排序：

```text
s_i,t = sigmoid(u_t^T e_i)
g_i,t = s_i,t / Σ_(j in selected) s_j,t
selected = TopK(s_i,t + b_i)
```

`u_t` 是 token 表示，`e_i` 是 expert centroid，`b_i` 只决定是否入选；实际 mixture 权重仍由原始 `s_i,t` 归一化。训练中依据负载更新：

```text
b_i ← b_i - γ   if expert i is overloaded
b_i ← b_i + γ   if expert i is underloaded
```

MLA 的 KV 压缩可概括为：

```text
c_KV,t = W_DKV h_t        # 低秩缓存
k_t, v_t = projections(c_KV,t, decoupled RoPE key)
```

## 5. 实验证据

- **基础模型**：DeepSeek-V3-Base 在 MMLU 87.1、MMLU-Pro 64.4、BBH 87.5、HumanEval 65.2、MATH 61.6、C-Eval 90.1；多数任务胜过 Qwen2.5-72B、Llama-3.1-405B，但不是每项都领先。
- **对话模型**：MMLU-Pro 75.9、GPQA 59.1、HumanEval-Mul 82.6、SWE-bench Verified 42.0、AIME 2024 39.2、Arena-Hard 85.5。Arena/AlpacaEval 属于 LLM judge 指标，应与可验证任务分开解读。
- **训练稳定性**：14.8T-token 预训练中没有不可恢复的 loss spike，也无需 rollback；这是 FP8 + 大规模 MoE 系统可靠性的关键证据。
- **MTP 可复用**：第二 token 在 speculative decoding 中接受率约 85%–90%，评测中最高可达约 1.8× TPS；正常推理可直接移除 MTP 模块。
- **正式运行账本**：预训练 2.664M、上下文扩展 119K、后训练 5K H800 GPU-hours，总计 2.788M；按 2 美元/GPU-hour 为 5.576M 美元。

## 6. 相对前作新增内容

| 前作/组件 | 痛点 | V3 的整合 |
|---|---|---|
| Dense LLM | 全参数每 token 激活 | 671B 容量、37B 激活的细粒度 MoE |
| 标准 MHA/GQA | 长上下文 KV cache 大 | MLA 低秩联合压缩 K/V |
| MoE auxiliary loss | 均衡目标干扰主任务 | 动态 expert bias 主导全局均衡 |
| next-token prediction | 每 token 只有一个监督目标 | MTP 增加下一 token 之外的预测信号 |
| BF16 大规模训练 | 显存/通信成本高 | FP8 矩阵乘 + 高精度敏感路径 |
| 常规流水并行 | 通信气泡大 | DualPipe 重叠计算与 all-to-all |

MLA 首见于 DeepSeek-V2，MoE/FP8/MTP 也非单项首次；V3 的经典性在于把它们共同做成一套能稳定扩展、公开成本与权重的系统。

## 7. 后续影响

- 成为 DeepSeek-R1（[[2025-deepseek-r1]]）的 base model，证明强通用底座与 reasoning RL 可分层建设。
- 把“架构—并行—硬件拓扑—数值精度”的协同设计推到行业叙事中心，训练系统不再只是附录。
- MLA 与细粒度 MoE 成为开放模型降低推理内存、提升容量效率的重要参考。
- 透明 GPU-hour 账本促使公众重新比较模型成本，但也暴露“单次正式 run”与“完整研发成本”经常被混淆。
- MTP 从训练辅助目标延伸到 speculative decoding，连接训练密度与推理吞吐。

## 8. 局限

- **部署仍很重**：37B 激活不等于只需装下 37B；671B 总权重要常驻/分片。论文推荐的部署单元可达 40 nodes / 320 GPUs，普通团队难以自托管。
- **成本口径有限**：5.576M 美元排除探索、消融、失败实验、数据、人工、硬件采购和服务成本。
- **硬件/系统特化**：DualPipe、FP8 与路由策略依赖 H800、NVLink/IB 网络和大集群工程，异构环境难复刻同样效率。
- **MoE 复杂性**：expert routing、all-to-all、热点与容错增加训练和服务运维难度；低 batch 场景的利用率也可能不理想。
- **“无辅助损失”需限定**：全局均衡主机制不用 auxiliary loss，但仍有 `α=0.0001` 的 sequence-wise 辅助项。
- **消融边界**：多项架构消融主要在较小模型上完成，不能完全隔离 671B 规模下每个组件的因果贡献。
- **对话结果不只来自架构**：post-training 包含来自 R1 系列的 reasoning 数据蒸馏，chat benchmark 不能全归功于 V3 base architecture。
- **不是每项第一**：部分基准仍落后其他模型；LLM judge 指标还受评审模型偏好和长度影响。

## 9. 幻灯片保留的一张图

中央用 `671B total → 37B active/token` 定锚，周围四块连接 MLA/KV、1+256 experts/top-8、FP8+DualPipe、MTP；底部给出 GPU-hour 加法账本，并把“official runs only”做成醒目脚注。

- 原创图：[DeepSeek-V3：算法与系统协同把稀疏巨型模型训出来](../deck/assets/diagrams/2024-deepseek-v3-codesign.svg)
- 图文件：`deck/assets/diagrams/2024-deepseek-v3-codesign.svg`
- 论文原图备选：Fig. 2/3（架构与 MTP）、Fig. 4（DualPipe）、Table 1（成本）、Table 3/6（能力）。

## 附：分享时的三句防误读

- 671B 是总容量，37B 是每 token 激活量；显存部署仍需容纳/分片全部专家权重。
- 557.6 万美元只对应官方训练运行账本，不是完整研发或拥有成本。
- “auxiliary-loss-free”指主要的全局负载均衡方法，论文仍使用极小的序列级辅助损失。
