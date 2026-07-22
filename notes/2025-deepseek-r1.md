# DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning（2025）

- **作者/机构**：DeepSeek-AI（Daya Guo、Dejian Yang、Haowei Zhang 等）
- **链接**：arXiv:2501.12948 · `papers/P0-15_2025_deepseek-r1.pdf`
- **档位**：P0
- **所属阶段**：05-alignment-reasoning
- **精读日期**：2026-07-19（W12 提前）

> 版本提醒：当前本地 PDF 报告 R1-Zero 的 AIME 2024 pass@1 从 15.6% 升到 77.9%、cons@16 为 86.7%，最终 R1 为 79.8%。网络上常见的 71% 来自较早版本/材料，引用时应标版本。

## 1. 历史问题

CoT（[[2022-cot]]）表明大模型可被 prompt 唤起多步推理，但推理链质量依赖底座和示例。OpenAI o1 又展示了 test-time reasoning 的潜力，却没有公开完整训练方法。传统 SFT 复制人写答案，可能把人的省略、固定风格和次优策略一起固化。

论文追问：如果只告诉模型最终答案是否正确，让它自己探索解题轨迹，是否会自然学会延长思考、回溯、自检与切换策略？这些长 CoT 又能否蒸馏给更小模型？

## 2. 一句话创新

在 DeepSeek-V3-Base 上用 GRPO 与规则可验证奖励进行大规模 RL，R1-Zero 无任何 reasoning SFT 即自发形成长思维链、反思和自我验证；完整 R1 再加入冷启动、多阶段 SFT/RL 与偏好奖励，修复可读性和通用能力。

## 3. 方法结构

### 3.1 R1-Zero：先验证“纯 RL 能否生长推理”

- 底座：DeepSeek-V3-Base，671B 总参数、每 token 激活 37B。
- Prompt 只要求 `<think>...</think><answer>...</answer>`，不提供解题示范。
- 对每题采样 16 个 outputs；以答案/代码测试正确性和格式作为规则奖励。
- 使用 GRPO 训练 10,400 steps、约 1.6 epochs；8.2k step 后最大输出从 32,768 提到 65,536 tokens。
- 不使用神经 RM，作者认为它在长期 reasoning RL 中易被 reward hacking。

### 3.2 GRPO：用组内相对分数代替 value model

同一问题采样一组答案，对奖励做组内标准化得到 advantage。相对 PPO，GRPO 省去与 policy 体量相近的 value model，特别适合只有最终 outcome reward 的长序列。

### 3.3 完整 R1：不是“纯 RL 一步到位”

R1-Zero 虽强，却有中英混杂、可读性差、通用指令能力不足等问题。最终 R1 的管线是：

1. 数千条高质量 long-CoT 冷启动数据做 SFT。
2. 第一阶段 reasoning RL，加规则奖励和语言一致性奖励。
3. Rejection sampling 生成约 600k reasoning 数据，并加入约 200k 非 reasoning 数据做第二次 SFT。
4. 第二阶段混合 RL：推理任务用规则奖励，通用任务用 helpfulness/safety RM，最后 400 steps 才加入通用偏好奖励。
5. 将高质量轨迹蒸馏到 Qwen/Llama 系列 1.5B–70B 小模型。

## 4. 核心公式

组内优势：

```text
A_i = (r_i - mean(r_1...r_G)) / std(r_1...r_G)
```

GRPO 对每个 output 使用 PPO-style clipped ratio，并减去 reference KL：

```text
J_GRPO = E[1/G Σ_i min(ratio_i A_i,
                       clip(ratio_i,1-eps,1+eps) A_i)
             - beta KL(pi_theta || pi_ref)]
```

R1-Zero 的规则奖励：

```text
R_rule = R_accuracy + R_format
```

关键不是某个新 loss，而是“同题多次 rollout + 可验证 outcome + 长期在线探索”。正确答案给方向，模型自己搜索产生答案的 token 轨迹。

## 5. 实验证据

- **R1-Zero 自我演化**：AIME 2024 pass@1 从 15.6% 升到 77.9%，self-consistency `cons@16` 达 86.7%；训练过程中平均回答长度与准确率同步上升。
- **行为涌现**：模型开始频繁使用 “wait” 重新检查推导，出现作者称为 “aha moment” 的反思与替代路线探索；这不是人工写入的具体策略。
- **最终 R1**：AIME 2024 79.8%、MATH-500 97.3%、GPQA Diamond 71.5%、LiveCodeBench 65.9%。
- **代码竞赛**：Codeforces rating 2029、percentile 96.3；SWE-bench Verified 49.2%，提升较小。
- **指令与偏好**：完整 R1 的 IF-Eval 83.3、ArenaHard 92.3；说明冷启动、通用 SFT 与第二阶段 RL 修复了 Zero 的产品可用性。
- **代价/反例**：R1-Zero 的 GPQA 75.8 反而高于最终 R1 71.5；冷启动 Dev1 还使 AIME 从 77.9 降到 59.0，展示多目标训练存在真实 trade-off。

## 6. 相对前作新增内容

| 前作 | DeepSeek-R1 新增 |
|---|---|
| CoT 用 prompt 唤起已有推理 | RL 直接提高产生有效长轨迹的概率 |
| InstructGPT 优化宽泛人类偏好 | 数学/代码用可自动验证的正确性奖励 |
| PPO 训练额外 value model | GRPO 以同题组内奖励估计 advantage |
| SFT 模仿人工 reasoning traces | R1-Zero 先让模型自由探索策略 |
| 单一大模型发布 | 同时公开 Zero、R1 与多尺寸蒸馏模型 |

论文真正的实验价值是把“纯 RL 可生长 reasoning behavior”与“可用产品仍需复杂多阶段后训练”同时展示出来。

## 7. 后续影响

- 提供 o1 风格 reasoning RL 的公开参考方案，使 outcome-verifiable RL 成为 2025 年主线。
- 把训练时在线 RL 与推理时 test-time compute 连接起来：模型学会按问题难度分配更多 token。
- GRPO 成为开源 reasoning 训练常用基线，省掉 value model 后更易扩展长序列。
- 蒸馏结果说明小模型可从强模型轨迹继承大量 reasoning 能力，推动高质量 synthetic CoT 数据生态。
- 把“可靠 verifier”提升为核心资源：数学答案、代码测试、形式证明、工具反馈成为可扩展奖励接口。
- 也使可见长 CoT 的安全、监控、隐藏和忠实性成为新的治理争议。

## 8. 局限

- **可验证性边界**：数学/代码易构造可靠奖励，写作、开放问答与价值判断难；模型 RM 长期训练又会被 hack。
- **最终模型不是纯 RL**：R1 使用冷启动、约 800k SFT 数据、多类 RM 与两阶段 RL；只能把“无 SFT”准确用于 R1-Zero。
- **token 效率**：简单问题仍可能 overthink，长输出提高延迟、显存、吞吐和费用。
- **语言混合**：主要优化中英文，其他语言可能在思考或回答中切到英文。
- **prompt 敏感**：论文称 few-shot 通常降低 R1 表现，建议 zero-shot 描述问题和输出格式。
- **工具/结构输出**：当前版本工具使用和结构化输出较弱，软件工程 RL 因评测耗时尚未充分扩展。
- **安全**：更强推理也让危险方案更可执行；公开权重可被继续微调绕过保护。
- **可复现性成本**：虽公开方法和权重，大规模 rollout/RL 基础设施与训练成本仍非普通团队可完整复现。

## 9. 幻灯片保留的一张图

一张双轴训练曲线：横轴 RL steps，左轴 AIME accuracy 从 15.6% 升到 77.9%，右轴平均 response length 同步增长；中间插入 “Wait… re-evaluate” 的 aha moment，底部补一句“R1-Zero 证明纯 RL，最终 R1 仍是多阶段系统”。

- 原创图：[R1-Zero：奖励正确答案，模型学会多想](../deck/assets/diagrams/2025-deepseek-r1-evolution.svg)
- 图文件：`deck/assets/diagrams/2025-deepseek-r1-evolution.svg`
- 论文原图备选：Fig. 1（准确率/长度曲线）、Fig. 2（完整 R1 管线）、Fig. 3（PPO vs GRPO）。

## 附：分享时的三句防误读

- R1-Zero 无 reasoning SFT；最终 DeepSeek-R1 明确包含冷启动和两轮 SFT/RL。
- “aha moment”是可观察到的文本行为变化，不等于已证明模型具有人的主观顿悟。
- 当前 PDF 的 AIME 数字是 15.6→77.9；旧版 71% 不应与新版表格混用。
