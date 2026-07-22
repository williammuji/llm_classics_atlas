# Scaling Laws for Neural Language Models(2020)

- **作者/机构**:Jared Kaplan、Sam McCandlish、Tom Henighan、Tom B. Brown、Benjamin Chess、Rewon Child、Scott Gray、Alec Radford、Jeffrey Wu、Dario Amodei(Johns Hopkins University / OpenAI)
- **链接**:arXiv:2001.08361 · `papers/P0-09_2020_scaling-laws.pdf`
- **档位**:P0
- **所属阶段**:04-scaling
- **精读日期**:2026-07-19(W6)

> 口径提醒:论文中的 `N` 是**不含 token/position embedding 的参数量**,`D` 是 token 数,loss 是按 token 平均的 cross-entropy(nats)。直接把公式常数搬到不同 tokenizer、数据与架构上没有意义,更有迁移价值的是幂律形状与指数。

## 1. 历史问题

到 2019 年,Transformer LM 已从 GPT-1 的约 117M 扩到 GPT-2 的 1.5B,但“做多大、喂多少数据、训练多久”主要依靠经验。扩大模型常能提高表现,却缺少能回答投资决策的定量规律:

- 参数翻倍能降低多少 loss?
- 固定数据时何时过拟合?
- 固定算力时,预算应花在更大模型、更多 token、更多训练 step 还是更大 batch?
- 小模型完整训练的结果能否预测昂贵大模型?
- 深度、宽度、head 数等结构细节,与纯规模相比有多重要?

论文把语言模型训练看成一个响应面 `L(N,D,C)`,在多数量级实验上寻找简单可外推的经验定律。

## 2. 一句话创新

语言模型测试损失在不被其他资源卡住时,会随参数量、数据量和最优训练算力分别按平滑幂律下降,从而能用小规模实验预测大模型表现并估计固定算力下的资源分配。

## 3. 方法结构

### 3.1 实验坐标系

- 主体是 Decoder-only Transformer,另有 LSTM 与 Universal Transformer 对照。
- 数据为 WebText2,50,257 BPE vocabulary,context length 1,024。
- 系统改变非 embedding 参数量 `N`、训练数据 token 数 `D`、batch `B` 与更新步数 `S`。
- 训练计算量近似为 `C ≈ 6NBS`;1 PF-day = `8.64×10^19` FLOPs。
- 使用 test cross-entropy 而非某一任务 accuracy,避免 benchmark-specific ceiling 与离散性。
- 对固定数据的实验跟踪 test loss 并 early stop,把过拟合效应显式纳入。

论文覆盖约六个数量级参数量、两个数量级数据量和八个数量级的最优计算量。作者发现,在“合理范围”内改变 depth/width/head 数,影响远小于改变总规模。

### 3.2 三条单变量幂律

当另外两个因素足够大、不构成瓶颈时:

```text
L(N) = (N_c / N)^alpha_N        alpha_N ≈ 0.076
L(D) = (D_c / D)^alpha_D        alpha_D ≈ 0.095
L(C_min) = (C_c / C_min)^alpha_C alpha_C ≈ 0.050
```

指数很小意味着收益稳定但递减。例如参数翻倍,loss 只乘 `2^-0.076 ≈ 0.95`,约下降 5%;但只要趋势跨越足够多数量级,累计收益仍很大。

`C_min` 是校正到小于 critical batch、以计算效率为主的最小训练算力,不是某次运行实际消耗的朴素 `C`。论文也报告固定 batch 的 `alpha_C≈0.057`,两者不可混用。

### 3.3 参数与数据的联合瓶颈

论文用一个联合函数拟合“模型容量有限”与“数据有限”两种极限:

```text
L(N,D) = [ (N_c/N)^(alpha_N/alpha_D) + D_c/D ]^alpha_D
```

经验上过拟合惩罚主要取决于 `N^(alpha_N/alpha_D)/D ≈ N^0.74/D`。因此在该论文拟合下,模型参数增大 8 倍时,数据约增大 `8^0.74 ≈ 4.7` 倍即可维持相似过拟合程度。固定小数据继续加参数会进入收益饱和区。

### 3.4 固定算力的 Kaplan 配方

结合 learning curve 与 critical batch 拟合,论文给出当时的 compute-efficient allocation:

```text
N_opt ∝ C_min^0.73
B_opt ∝ C_min^0.24
S_min ∝ C_min^0.03
D_used = B × S ∝ C_min^0.27
```

其含义是:算力增长时主要扩大参数量与 batch,串行更新 step 几乎不增加;训练一个很大的模型,并在离收敛尚远时停止。Appendix B 进一步给出 compute-efficient 模型应停在约比其无限训练 loss 高 10% 的位置。

这条资源分配结论直接塑造 GPT-3([[2020-gpt3]])的 175B 参数 / 300B tokens 设计,但后来被 Chinchilla([[2022-chinchilla]])用更广数据-模型联合实验修正。应区分两类结论:

- **仍很稳健**:loss 呈平滑幂律、规模比细微形状更重要、大模型样本效率更高。
- **后来被修正**:固定算力主要加参数、数据只按 `C^0.27` 增长的最优配比。

## 4. 核心公式

最适合分享保留的是:

```text
L(X) ∝ X^-alpha,  X ∈ {N, D, C}
```

在 log-log 坐标上:

```text
log L = constant - alpha · log X
```

所以幂律会变成直线,斜率就是 `-alpha`。这也是为什么可以用便宜的小模型点拟合直线,再外推昂贵大模型。

训练算力的工程近似:

```text
C ≈ 6 N D
```

这里将 `D=B×S` 视作训练中处理的 token 数。系数 6 来自 Transformer 每参数每 token 的 forward + backward 近似;attention 与 embedding 等细节被简化,适合数量级规划而非精确账单。

## 5. 实验证据

- **直线跨多个数量级**:Figure 1 的 compute/data/parameter 三个 log-log 图都近似直线;论文称最优计算趋势跨 8 个数量级、参数跨 6 个数量级。
- **参数幂律**:`alpha_N≈0.076`;从小模型到近十亿参数没有观察到高端明显偏离,但作者明确承认最终必然因自然语言非零熵而变平。
- **数据瓶颈可预测**:Figure 9 中固定 `D` 时,loss 随 `N` 先按直线下降、后趋平;不同数据规模的过拟合点可按 `N^0.74/D` 对齐。
- **大模型更省样本**:达到同一 loss 时,更大模型所需优化 steps 与数据样本更少;这不是说总训练便宜,而是每 token 学得更有效。
- **模型形状是二级变量**:在合理 width/depth 范围,aspect ratio、attention head 等改变只造成几个百分点影响,总参数与计算规模主导。
- **最优模型随算力快速增长**:Figure 14 拟合 `N_opt∝C^0.73`;算力增 10 倍,最优参数约增 `10^0.73≈5.4` 倍,处理的数据约增 2 倍。

## 6. 相对前作新增内容

相对 GPT-1/BERT/T5 等模型论文,它不提出新的下游接口或网络模块,而是把“模型为什么越来越大”从个别榜单经验变成可复现实验规律:

| 过去常见做法 | Scaling Laws 的新增 |
|---|---|
| 报告一个最大模型 | 训练一族不同规模模型拟合连续曲线 |
| 用最终 accuracy 比较 | 用无上限感更强的 cross-entropy 建模 |
| 参数、数据、算力混在一起 | 分别研究 N、D、C 及联合瓶颈 |
| 大模型训练完成后才知道结果 | 用早期/小模型曲线预测最终 loss |
| 架构创新是论文主角 | 证明一定范围内 scale 比 shape 更主导 |

它为 GPT-3 提供了直接工程决策:扩大到 175B,只训练 300B tokens,显著早停。GPT-3 论文 Figure 3.1 又把同一 loss 幂律向上延伸了约两个数量级。

## 7. 后续影响

- **Scaling 成为研发方法**:先用小模型拟合曲线,再决定大训练 run 的参数、数据与预算。
- **可预测性成为治理与产品问题**:能力、成本与风险可能在训练前估计,后续 GPT-4 等继续强调 predictable scaling。
- **推动超大模型投资**:GPT-3 直接采用“非常大模型 + 远未收敛早停”的 Kaplan 配方。
- **催生 compute-optimal 修正**:Chinchilla 重新估计固定算力下参数与数据分配,证明当时主流大模型普遍欠训练。
- **扩展到多模态与生成模型**:图像、语音、代码与跨模态训练都开始寻找类似 loss/compute 幂律。
- **形成 scaling critique**:数据质量、推理成本、环境成本、benchmark 饱和以及涌现能力是否真不连续,都成为后续研究主题。

## 8. 局限

- **数据与时代局限**:主要基于 WebText2、英语、Decoder-only Transformer 与 1,024 context;指数不是自然常数。
- **优化目标仅是 cross-entropy**:更低 loss 通常有益,却不能保证事实性、可控性、公平性、推理可靠性或人类偏好。
- **最优配比后来失准**:Kaplan 的计算效率分析推导出数据增长太慢;Chinchilla 证明同算力应显著增加 token、缩小模型。
- **只考察合理架构邻域**:“shape 影响小”不能外推为 attention、MoE、retrieval 或新目标永远不重要。
- **外推必然有边界**:作者在 Figure 15 主动指出公式最终彼此矛盾,幂律必须在约 `10^12` 参数/token 的高度不确定区域前后发生变化。
- **训练最优不等于部署最优**:没有把推理延迟、显存、并发和模型生命周期计入目标;更大模型可能训练 loss 更优却难以服务。
- **没有直接研究下游涌现**:连续 loss 幂律不能单独证明每种离散任务能力也连续,后续 GPT-3 的算术跳变就是重要提醒。

## 9. 幻灯片保留的一张图

使用 W6 合并图左半:三个 log-log 资源轴对应三条平滑下降线,强调“直线意味着可外推”;中间把 Kaplan 配方连到 GPT-3 的 175B / 300B tokens;右半展示同一模型通过 prompt 做 zero/one/few-shot 且不更新权重。

- 原创图:[Scaling Laws 到 GPT-3 ICL](../deck/assets/diagrams/2020-scaling-to-icl.svg)
- 图文件:`deck/assets/diagrams/2020-scaling-to-icl.svg`
- 论文原图备选:Fig.1(三条幂律)或 Fig.14(固定算力的最优参数与 step)。

## 附:金句摘录与个人疑问

- 最值得记住的不是某个常数,而是“performance depends strongly on scale, weakly on model shape”的限定版结论:只在论文测试的合理架构范围内成立。
- `大模型更 sample-efficient`不等于“大模型更 compute-efficient at convergence”;论文的关键恰恰是**不要训练到收敛**。
- 分享时必须提前埋伏笔:Kaplan 正确发现了 scaling,却给错了后来业界最关心的数据-参数最优配比;W7 用 Chinchilla 完成反转。
