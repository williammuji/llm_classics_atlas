# Neural Machine Translation by Jointly Learning to Align and Translate(2015)

- **作者/机构**:Dzmitry Bahdanau(Jacobs University Bremen), Kyunghyun Cho, Yoshua Bengio(Université de Montréal)
- **链接**:arXiv:1409.0473 · ICLR 2015 · `papers/P0-04_2015_bahdanau-attention.pdf`
- **档位**:P0
- **所属阶段**:02-seq2seq-attention
- **精读日期**:2026-07-18(W2)

> 年份口径:论文 2014 年 9 月提交 arXiv,正式发表于 ICLR 2015,本项目按会议年份记为 2015。
> 历史口径:可微“attention”思想此前已见于 Graves(2013)的手写生成;本文的关键地位是提出用于神经机器翻译的**内容寻址软对齐(additive attention)**,并把对齐与翻译端到端联合训练。

## 1. 历史问题

基础 Encoder-Decoder([[2014-seq2seq]])把任意长源句压成一个固定维度向量,Decoder 每一步都只能反复依赖这一份摘要。句子越长,Encoder 越难让早期细节、局部词义和重排序关系同时留在一个向量里。Cho et al.(2014b)已观察到:基础模型的翻译性能会随输入长度快速下降。

传统 SMT 有显式词/短语对齐,知道生成某个目标词时应查看源句哪里;早期神经翻译却把“对齐”藏进固定向量,既难学也不可解释。问题因此变成:能否让 Decoder 在生成每个目标词时,动态访问源句最相关的位置,同时保持整套系统可微、可联合优化?

## 2. 一句话创新

把源句编码成一串双向上下文表示,并让 Decoder 在每个生成步通过可学习的软对齐权重动态加权读取它们,从而用“按需检索”替代“整句压进一个固定向量”。

## 3. 方法结构

论文称模型为 **RNNsearch**,由三个协同部分组成:

1. **双向 Encoder 生成 annotations**
   - 正向 RNN 从左到右读源句,反向 RNN 从右到左读。
   - 位置 `j` 的 annotation `h_j=[→h_j;←h_j]` 同时包含前后文,但最聚焦于 `x_j` 附近。
2. **Alignment model 打分**
   - 生成第 `i` 个目标词前,用前一 Decoder 状态 `s_{i-1}` 与每个 `h_j` 经过一个小前馈网络计算兼容性 `e_{ij}`。
   - 对所有源位置做 softmax,得到和为 1 的权重 `α_{ij}`。这不是离散选择,而是可反向传播的软对齐。
3. **Decoder 动态读取**
   - 用 `α_{ij}` 对全部 `h_j` 加权求和得到本步上下文 `c_i`。
   - Decoder 根据 `y_{i-1}`、`s_{i-1}` 和**随步骤变化的** `c_i` 更新状态并预测 `y_i`。

```text
源端: x1 ─ x2 ─ x3 ─ ... ─ xS
       ↓    ↓    ↓          ↓
      h1   h2   h3   ...    hS     (BiRNN annotations)
       ↘   ↓   ↙             │
        αi1 αi2 αi3 ... αiS  │     (本步 soft alignment)
              \              /
               c_i = Σ αij h_j
                       ↓
         (s_{i-1}, y_{i-1}) → Decoder → y_i
```

“soft-search”不是只挑一个词,而是取所有位置表示的期望。若把 `α_{ij}`理解为目标词 `y_i` 与源词 `x_j` 对齐的概率,`c_i`就是该对齐分布下的期望 annotation。整个 alignment model 没有单独标注,只靠翻译似然端到端学出。

## 4. 核心公式

每个目标步都有独立的动态上下文(论文式 5–6):

```text
e_ij = a(s_{i-1}, h_j)
     = v_a^T tanh(W_a s_{i-1} + U_a h_j)

α_ij = exp(e_ij) / Σ_{k=1}^{T_x} exp(e_ik)
c_i  = Σ_{j=1}^{T_x} α_ij h_j
```

- `h_j`:BiRNN 对源位置 `j` 的上下文化 annotation。
- `s_{i-1}`:生成第 `i` 个目标词前的 Decoder 状态。
- `e_{ij}`:目标步骤 `i` 与源位置 `j` 的可学习兼容性分数。
- `α_{ij}`:对源位置归一化后的注意力/软对齐权重。
- `c_i`:本步读取到的动态上下文。

这就是后来所谓 **additive attention**。它与 Transformer 的 scaled dot-product attention 打分函数不同,但“query 与一组 key 比较→softmax 权重→对 value 加权求和”的计算骨架已经完整出现:这里的 query 是 `s_{i-1}`,key/value 都来自 `h_j`。

## 5. 实验证据

- **总体 BLEU 大幅提升**(WMT'14 En→Fr,Table 1):训练到收敛的 RNNsearch-50* 在全测试集得到 **28.45 BLEU**,固定向量 RNNencdec-50 只有 **17.82**,绝对提升 10.63。由于 30k 词表造成大量 `UNK`,Moses 在全测试集仍为 33.30。
- **排除未登录词后追平传统系统**:无 `UNK` 子集上,RNNsearch-50* 为 **36.15 BLEU**,略高于 Moses 的 35.63;固定向量基线为 26.71。注意这只是筛选后的子集,不能把 36.15 当成完整测试集成绩。
- **长句鲁棒性**(Fig.2):RNNencdec 的 BLEU 在约 20–30 词后快速下滑;RNNsearch-50 到 50 词以上仍基本保持约 26–27 BLEU。甚至只用最长 30 词训练的 RNNsearch-30 也胜过用到 50 词训练的 RNNencdec-50。
- **可解释软对齐**(Fig.3):注意力矩阵大体呈对角线,又能学到英法非单调重排,例如将 `European Economic Area` 对齐到词序不同的 `zone économique européenne`;生成法语冠词时还会同时关注英语 `the` 和后续名词。

## 6. 相对前作新增内容

相对固定向量 **Seq2Seq / RNN Encoder-Decoder**([[2014-seq2seq]]):

| 维度 | 固定向量 Encoder-Decoder | Bahdanau RNNsearch |
|---|---|---|
| 源端表示 | 整句只有一个 `v` | 每个源位置一个双向 `h_j` |
| Decoder 访问 | 每步反复读同一个 `v` | 每步生成新的 `c_i` |
| 对齐 | 隐式挤在状态中 | 显式、连续、可视化的 `α_{ij}` |
| 信息路径 | 所有细节必须穿过最终状态 | 任一步都可直接读取任一源位置 |
| 长句表现 | 随句长快速退化 | 到 50+ 词仍较稳定 |

相对传统 SMT 的**硬对齐**:不需要把目标词离散绑定到一个源词或 `NULL`;软权重可以同时读取多个词,自然处理冠词选择、一对多/多对一和短语重排,而且无需单独的对齐标注或训练阶段。

相对 **Graves(2013)**:Graves 用高斯混合窗口做单调向前的注意,适合手写轨迹;本文对每个目标步重新以内容给全部源位置打分,允许非单调跳转,更适合语言间重排序。

## 7. 后续影响

- **Attention 成为序列建模的标准部件**:Luong Attention(2015)随后系统化 dot/general/concat 打分及 global/local 变体。
- **Transformer([[2017-transformer]])的直接概念前驱**:保留“相关性打分→softmax→加权和”,将 RNN 状态查询改成 Q/K/V,再把注意力从 Decoder 辅助模块提升为整套网络的主计算。
- **跨模态扩展**:图像描述、语音识别、视觉问答等任务都采用“生成一步、软读取输入不同区域”的范式。
- **可解释性入口**:对齐矩阵让人能检查模型在生成某词时查看哪里;虽然“注意力权重是否等于解释”后来有争议,它仍是诊断模型的重要信号。
- **记忆/检索视角**:源端 `h_j` 像外部可微记忆,Decoder 按内容寻址。这条思想延伸到 memory networks、cross-attention 和检索增强模型。

## 8. 局限

- **仍是 RNN 主体**:Encoder/Decoder 时间步都必须串行,训练无法像 Transformer 那样充分并行;远距离状态传递仍受递归路径限制。
- **每步扫描全源句**:论文明确指出,每个目标词都要计算全部源位置权重,复杂度约为 `O(T_x T_y)`;翻译句长通常只有 15–40 词尚可,对超长序列可能成为瓶颈。
- **词表与稀有词失败**:每种语言只保留 30k 词,完整测试集被 `UNK` 严重拖累。论文把 rare/unknown words 处理列为首要未来工作。
- **注意力不是“真正理解”保证**:`α`由翻译目标间接学得,通常呈合理对齐,但它不等同于人工因果解释。
- **实验比较需保持口径**:RNNsearch-50* 是额外训练至开发集不再改善的版本;36.15 只来自无 `UNK` 子集,不能直接与完整测试集 SOTA 混用。

## 9. 幻灯片保留的一张图

**一页上下组合的原创重画**:

- 上半部:左边“一个红色瓶颈 `v`”,右边“每个目标词用一组连线动态读取 `h_1...h_S`”,标题写“compress once → retrieve on demand”。
- 下半部:根据原论文 Fig.2 重画两条句长曲线,只保留结论:RNNencdec 随长度坠落,RNNsearch 基本持平。

若只能用论文原图,选 **Fig.3 的英法软对齐热力图**;它展示注意力不仅提高分数,还学会了语言重排。引用时标注“Bahdanau et al., ICLR 2015, Fig.3”。

- W2 原创对比图:[从固定瓶颈到动态注意力](../deck/assets/diagrams/2015-bahdanau-attention-bottleneck.svg)
- 图文件:`deck/assets/diagrams/2015-bahdanau-attention-bottleneck.svg`

## 附:金句摘录与个人疑问

- §3.1 最重要的解释:把 `α_{ij}` 看成对齐概率时,`c_i`就是所有 annotations 在该分布下的期望值;这句话把“soft attention 为何可微”说透了。
- 分享时可问:Bahdanau Attention 与 Transformer Attention 是不是同一个公式?答:打分函数和输入角色不同,但选择流程相同;前者以 RNN Decoder 状态查询 BiRNN annotations,后者用矩阵化 Q/K/V 并可同时处理所有位置。
- 容易误讲之处:“Attention 解决了长程依赖”只对信息访问路径成立;Bahdanau 模型本身仍有递归计算和二次位置对扫描,Transformer 才进一步解决并行性。
