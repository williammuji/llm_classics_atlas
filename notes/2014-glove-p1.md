# GloVe: Global Vectors for Word Representation（P1 扫读，2014）

- **论文**：Jeffrey Pennington、Richard Socher、Christopher D. Manning（Stanford）
- **定位**：P1 · 01-foundations
- **原文**：`papers/P1-01_2014_glove.pdf`
- **扫读日期**：2026-07-19

## 1. 为什么补读

Word2Vec（[[2013-word2vec]]）证明局部窗口预测能高效学出线性语义，却没有直接解释这些线性关系来自什么统计结构。GloVe 从全局共现矩阵出发，把传统矩阵分解与局部预测方法连接起来，是静态词向量时代另一条主流路线。

## 2. 核心贡献

- 以共现概率比 `P(k|ice)/P(k|steam)` 表示“上下文 k 更能区分哪个词”，从比原始概率更干净的统计量推导向量差。
- 将词向量点积拟合为共现次数的对数，并用加权最小二乘抑制罕见共现噪声与超高频词支配。
- 只在非零共现项上训练；先聚合重复窗口，再优化矩阵项，兼得全局统计效率与线性向量结构。

## 3. 关键机制 / 公式

```text
J = Σ_i,j f(X_ij) · (w_i^T w~_j + b_i + b~_j - log X_ij)²

f(x) = (x/x_max)^α,  x < x_max
       1,              otherwise
```

论文统一采用 `x_max=100`、`α=3/4`。最终常将 word vector 与 context vector 相加；在对称共现矩阵下，两组参数承担近似对称角色。

## 4. 最值得记的证据

- 6B-token 同口径、300 维类比任务：GloVe 71.7%，作者重训的 Skip-gram 69.1%、CBOW 65.7%。
- 42B Common Crawl、300 维模型达到语义 81.9%、句法 69.3%、总准确率 75.0%；但它使用更多数据，不能拿来作为对 6B baselines 的纯算法归因。
- 训练语料还覆盖 1B/1.6B Wikipedia、4.3B Gigaword；常用设置为 400k vocabulary、左右各 10 words 的递减权重窗口。

## 5. 放回主线的位置

```text
LSA / 共现矩阵分解 ─┐
                     ├─ GloVe：加权分解 log 共现矩阵
Word2Vec / 局部预测 ─┘
                     → ELMo / BERT：同一词随上下文改变表示
```

它与 Word2Vec 不是简单的“新模型淘汰旧模型”，而是说明两类方法都在利用词—上下文统计，只是优化视角不同。

## 6. 局限与扫读结论

- 每个词仍只有一个静态向量，无法区分 `bank` 的金融/河岸词义。
- 固定 vocabulary 对未登录词不友好；子词和字符结构未进入核心模型。
- 类比正确率受词表覆盖、数据规模与 3CosAdd 评测规则影响，不等于下游理解能力。
- 显式共现矩阵对超大词表需要较多内存与预处理，在线更新不如流式窗口自然。

**扫读结论**：保留 P1。它是解释静态 embedding 统计基础的最佳补充，但不必挤入 19 篇 P0 主线。
