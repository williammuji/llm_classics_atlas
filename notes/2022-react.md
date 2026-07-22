# ReAct: Synergizing Reasoning and Acting in Language Models（2022）

- **作者/机构**：Shunyu Yao、Jeffrey Zhao、Dian Yu、Nan Du、Izhak Shafran、Karthik Narasimhan、Yuan Cao（Princeton / Google Research）
- **链接**：arXiv:2210.03629 · `papers/P0-17_2022_react.pdf`
- **档位**：P0
- **所属阶段**：06-rag-agents
- **精读日期**：2026-07-19（W10）

> 口径提醒：ReAct 不是一个新模型或训练算法，而是一种 few-shot prompting 范式。它在 HotpotQA 上单独使用并未超过 CoT；真正最强的是 ReAct 与 self-consistency CoT 的互补组合。

## 1. 历史问题

CoT（[[2022-cot]]）让语言模型写出中间推理，但知识只来自参数，错误事实无法被外界纠正；另一类 WebGPT、SayCan 等 agent 会搜索或操作环境，却常把规划隐含在 policy 内，行动失败后难解释、难恢复。

论文要弥合“推理”和“行动”：模型能否用自然语言规划下一步、调用搜索或环境动作，再根据真实 observation 修正推理？这把一次性生成变成了可观察的闭环过程。

## 2. 一句话创新

用 few-shot 轨迹让同一个语言模型交替生成 `Thought → Action → Observation`，以语言推理指导工具调用，再让环境反馈更新后续推理与行动。

## 3. 方法结构

### 3.1 扩展行动空间

设环境原行动集合为 `A`，语言空间为 `L`。ReAct 把二者合并为 `A_hat = A ∪ L`：

- **Thought** 属于 `L`，不会直接改变环境，用于拆解问题、跟踪进度、检查矛盾。
- **Action** 属于 `A`，会调用搜索、查询或具身动作并改变/读取环境。
- **Observation** 由环境返回，不是模型自由生成的事实；下一轮 Thought 必须吸收它。

### 3.2 知识任务：稀疏思考 + Wikipedia 工具

HotpotQA/FEVER 使用 PaLM-540B 和少量人工轨迹：HotpotQA 6 条、FEVER 3 条。工具只有 `Search[entity]`、`Lookup[string]`、`Finish[answer]`。模型只在需要分解或整合时输出 Thought，不要求每次检索都写长推理。

### 3.3 决策任务：密集循环

- **ALFWorld**：每步都 Thought + Action，在 134 个未见游戏中评估；prompt 每类任务提供 2 个示例。
- **WebShop**：在 1.18M 商品、12k 人类指令构成的网页环境中，用 1-shot 轨迹完成搜索、点击属性和购买；测试 500 条指令。

这两类任务说明 ReAct 不是“搜索插件”：Action 可以是任意可验证的环境接口。

## 4. 核心公式

论文的核心不是新 loss，而是交错轨迹：

```text
Thought_t = LM(history_t)
Action_t  = LM(history_t, Thought_t)
Observation_t = Env(Action_t)
history_(t+1) = history_t ⊕ Thought_t ⊕ Action_t ⊕ Observation_t
```

其中 Thought 不改变环境，Action 改变或查询环境，Observation 把外部状态写回上下文。相比纯 CoT，事实可被检索验证；相比纯 Act，行动有显式计划和工作记忆。

## 5. 实验证据

- **知识问答需看组合而非单项**：HotpotQA 上 Standard 28.7 EM、CoT 29.4、ReAct 27.4；`ReAct → CoT-SC` 达 35.1，说明 ReAct 的事实落地与 CoT-SC 的内部推理互补。FEVER 上 ReAct 60.9，组合最高 64.6。
- **幻觉减少但检索会失败**：成功轨迹中推理/事实正确率 ReAct 94%、CoT 86%；虚构推理或事实从 CoT 的 14% 降到 ReAct 的 6%。但无信息搜索占 ReAct 错误的 23%。
- **ALFWorld**：ReAct best-of-6 成功率 71%，高于 Act 的 45% 和 BUTLER best-of-8 的 37%，分别高 26 和 34 个百分点。
- **WebShop**：ReAct score 66.6、成功率 40.0%；Act 为 62.3/30.1，先前 IL+RL 成功率 28.7。ReAct 相比此前最好成功率提高约 10 个百分点，但仍远低于人类 59.6%。

## 6. 相对前作新增内容

| 范式 | 会推理 | 能读真实反馈 | 典型失败 |
|---|---:|---:|---|
| Standard prompting | 否 | 否 | 直接猜答案 |
| CoT | 是 | 否 | 推理流畅但事实可能虚构 |
| Act-only | 否 | 是 | 缺少高层规划、重复试错 |
| RAG（原始） | 隐式 | 一次检索 | 检索与生成主要是单轮边缘化 |
| ReAct | 是 | 多轮 | 可规划、搜索、修正，也可能循环 |

ReAct 的关键增量是把推理 token 变成 action selection 的工作区，把 observation 变成下一轮推理的证据，而不是简单给 CoT 外挂一次搜索。

## 7. 后续影响

- 奠定现代 LLM agent 的最小循环：思考状态、选择工具、读取结果、继续执行。
- 影响工具调用、浏览器 agent、代码 agent、具身 agent 与工作流框架的 trajectory 设计；LangChain 等采用了相近的 ReAct agent 模式。
- 与 function calling 互补：function calling 约束 Action 的结构，ReAct 负责何时调用、如何解释 Observation。
- 使 agent 评估从“最终答案”扩展到轨迹质量、工具正确率、恢复能力、步骤成本与安全边界。
- 承接 RAG（[[2020-rag]]）：RAG 提供外部记忆，ReAct 让模型在推理过程中主动、多轮地决定查什么。

## 8. 局限

- **不是所有任务都更强**：HotpotQA 上 ReAct 单独 27.4 低于 CoT 29.4；需要按任务混合 internal reasoning 与 external acting。
- **搜索失败与循环**：错误 query、无信息页面或歧义实体会让 agent 重复相同 Thought/Action，论文中无信息搜索占 23% 错误。
- **长程能力受 context 限制**：复杂行动空间需要更多 demonstrations，轨迹越长越容易挤爆上下文并累积错误。
- **依赖工具契约**：API 变化、超时、恶意 observation、prompt injection 和权限过宽都可能破坏闭环。
- **评测规模与模型可得性**：主要结果来自 PaLM-540B，且 few-shot 轨迹由人手写；可复现性、prompt 方差和跨模型稳定性有限。
- **可解释不等于忠实**：可见 Thought 可能是事后合理化，并不能证明它就是模型产生 Action 的真实因果过程。
- **安全/隐私**：论文只在 Wikipedia、WebShop 等沙盒环境验证；真实系统的外部写操作需要最小权限、确认与审计。

## 9. 幻灯片保留的一张图

中央画 `Thought → Action → Observation` 闭环，左侧对比 CoT“只想不查”和 Act“只做不想”，底部同时保留成功与反例数字，避免把 ReAct 讲成全面胜利。

- 原创图：[ReAct：让推理与环境反馈闭环](../deck/assets/diagrams/2022-react-loop.svg)
- 图文件：`deck/assets/diagrams/2022-react-loop.svg`
- 论文原图备选：Fig. 1（范式对比）、Table 1（QA）、Table 3/4（ALFWorld/WebShop）。

## 附：分享时的三句防误读

- ReAct 是 prompting / trajectory 范式，不是单独训练出的新基础模型。
- ReAct 单独并非处处优于 CoT；HotpotQA 最好结果来自二者组合。
- 可见 Thought 提升可调试性，但不能自动保证推理忠实、安全或正确。
