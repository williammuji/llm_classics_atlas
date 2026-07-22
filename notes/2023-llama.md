# LLaMA: Open and Efficient Foundation Language Models（2023）

- **作者/机构**：Hugo Touvron、Thibaut Lavril、Gautier Izacard 等（Meta AI）
- **链接**：arXiv:2302.13971 · `papers/P0-18_2023_llama.pdf`
- **档位**：P0
- **所属阶段**：07-open-models-efficiency
- **精读日期**：2026-07-19（W11）

> 许可提醒：LLaMA 初版是面向研究者的受控权重发布，采用非商业研究许可，并非 OSI 意义上的开源软件；准确说法是“开放权重研究发布”。

## 1. 历史问题

GPT-3、Chinchilla、PaLM 已证明 scaling 有效，但前沿模型的权重与训练数据大多不可获得。Chinchilla（[[2022-chinchilla]]）回答了固定训练 FLOPs 下怎样分配参数和 token，却没有直接回答部署期问题：如果一个模型会被调用亿万次，是否值得在训练时多喂数据，换取更小、更便宜的推理模型？

论文目标是只用公开可获得的数据，训练一组研究社区可访问、推理效率更高的基础模型，并验证“小模型训练得更久”能否追上闭源巨型模型。

## 2. 一句话创新

以公开数据把 7B–65B decoder-only Transformer 训练到 1.0–1.4T tokens，证明面向推理成本时应越过 Chinchilla 的训练最优点，让 13B 在多数基准匹敌或超过 GPT-3 175B。

## 3. 方法结构

### 3.1 一套后来成为主流的 decoder 配方

- Transformer decoder-only，使用 causal attention。
- **Pre-normalization + RMSNorm**：每个子层输入先归一化，改善深层训练稳定性。
- **SwiGLU**：替代 ReLU FFN，并调整隐藏维度控制参数量。
- **RoPE**：把相对位置信息旋转进 query/key。
- SentencePiece BPE tokenizer，训练上下文 2,048 tokens。

### 3.2 尺寸与训练量

| 模型 | 层数 | hidden | heads | 训练 tokens |
|---|---:|---:|---:|---:|
| 6.7B | 32 | 4,096 | 32 | 1.0T |
| 13.0B | 40 | 5,120 | 40 | 1.0T |
| 32.5B | 60 | 6,656 | 52 | 1.4T |
| 65.2B | 80 | 8,192 | 64 | 1.4T |

AdamW + cosine schedule，2k warmup，weight decay 0.1，gradient clipping 1.0，global batch 4M tokens。65B 在 2,048 张 A100-80GB 上约 380 token/s/GPU，1.4T tokens 约训练 21 天。

### 3.3 公开数据混合

总计约 1.4T tokens：CommonCrawl 67%、C4 15%、GitHub 4.5%、Wikipedia 4.5%、Books 4.5%、arXiv 2.5%、Stack Exchange 2%。大多数数据只看一遍，Wikipedia 与 Books 约两遍；GitHub 只保留 Apache/BSD/MIT 许可项目。

## 4. 核心公式

论文没有新 scaling loss；关键是把总生命周期成本拆开：

```text
Cost_lifecycle = Cost_train(N, D) + Q × Cost_inference(N)
```

`N` 是参数量，`D` 是训练 token 数，`Q` 是部署期总调用量。Chinchilla 优化固定训练预算下的 loss；LLaMA 强调当 `Q` 很大时，增加 `D`、减小 `N` 可能让总成本更低。

RMSNorm 与 SwiGLU 的代表形式：

```text
RMSNorm(x) = x / sqrt(mean(x²) + eps) ⊙ g
SwiGLU(x)  = (swish(xW1) ⊙ xW3) W2
```

## 5. 实验证据

- **13B 对 175B**：论文总结 LLaMA-13B 在多数评测上超过 GPT-3 175B，参数少约一个数量级；这是“多数所测基准”，不是所有能力的全面替代。
- **65B 对闭源旗舰**：LLaMA-65B 在常识推理多项任务上与 Chinchilla-70B、PaLM-540B 竞争；TriviaQA 0-shot 68.2、5-shot 72.6。
- **仍有明确短板**：MMLU 5-shot 平均分为 7B 35.1、13B 46.9、33B 57.8、65B 63.4（Table 9/16）；低于 Chinchilla 67.5 和 PaLM 69.3。
- **代码能力随规模增长**：HumanEval pass@1 从 13B 的 15.8 升到 65B 的 23.7；13B 以上在 HumanEval/MBPP 超过 LaMDA-137B。
- **训练效率可量化**：65B 正式训练约 1,022,362 GPU-hours、449 MWh；按论文假设估算为 173 tCO2e。该数字不等于完整研发探索成本。

## 6. 相对前作新增内容

| 前作/范式 | 优化目标 | LLaMA 的推进 |
|---|---|---|
| GPT-3 | 能力随参数/数据扩大 | 用 13B + 1T tokens 在多数基准追上 175B + 300B tokens |
| Chinchilla | 固定训练 FLOPs 的 compute-optimal | 为反复推理部署故意训练更久，不停在训练最优点 |
| PaLM 等闭源模型 | 能力强但外部难研究 | 研究许可下发布多个尺寸权重与训练细节 |
| 早期 Transformer decoder | LayerNorm/ReLU/绝对位置等 | 汇合 RMSNorm、SwiGLU、RoPE 为稳定高效配方 |

最重要的观念变化不是单个组件，而是把优化目标从“一次训练最省 FLOPs”改成“训练 + 长期推理总成本最低”。

## 7. 后续影响

- 13B/7B 的强性能让大学、创业团队和个人可在少量 GPU 上微调/部署基础模型，迅速催生 Alpaca、Vicuna 等生态。
- RMSNorm + SwiGLU + RoPE + decoder-only 成为大量开放权重模型的默认骨架。
- 强化“data quality、训练 token 与推理效率同等重要”，推动更小模型的长期训练和数据工程竞赛。
- 促进 LoRA/QLoRA、量化、本地推理、评测与模型服务工具链成熟。
- 为 LLaMA 2/3 的更开放商用许可与对齐版本铺路，也促使业界更精确区分 open weights、open source、open data。

## 8. 局限

- **许可受限**：初版不是 unrestricted open source；权重最初受控提供，随后未经官方许可流传，不能把“泄漏”当成官方发布策略。
- **只发布 base model**：未经 instruction tuning/RLHF，存在有害、偏见、误导和不可控输出。
- **数据透明度有限**：“公开可获得”不等于逐条可审计、无版权争议或无隐私风险；训练混合仍难完整复建。
- **英语中心**：数据和评测主要是英语，虽含 20 种语言，跨语言能力有限。
- **上下文短**：2K context 限制长文档、代码库和多轮交互。
- **13B 胜 GPT-3 有边界**：属于所测多数 benchmark；65B 在 MMLU 仍落后 Chinchilla/PaLM。
- **安全与真实性**：TruthfulQA 等结果显示仍会幻觉；RealToxicityPrompts、CrowS-Pairs/WinoGender 暴露毒性与社会偏见。
- **环境成本**：正式 65B run 约 173 tCO2e；论文还估计数月研发实验消耗，不能只报最终一次训练。

## 9. 幻灯片保留的一张图

左侧把 13B/1T 与 GPT-3 175B/300B 画成“更小模型、更多 token、推理更便宜”的对照；右侧展示公开数据混合与 RMSNorm/SwiGLU/RoPE 配方；底部明确 MMLU 反例和研究许可边界。

- 原创图：[LLaMA：训练更久，换取更便宜的长期推理](../deck/assets/diagrams/2023-llama-data-scale.svg)
- 图文件：`deck/assets/diagrams/2023-llama-data-scale.svg`
- 论文原图备选：Fig. 1（训练曲线）、Table 2（尺寸）、Table 3/9（常识/MMLU）。

## 附：分享时的三句防误读

- 初代 LLaMA 是开放权重研究发布，不是 OSI 开源，也不是最初就允许商业使用。
- “13B 超 GPT-3”只针对论文所测多数 benchmark；MMLU 是清楚的反例。
- LLaMA 并未推翻 Chinchilla：它换了目标函数，从训练最优转向生命周期/推理最优。
