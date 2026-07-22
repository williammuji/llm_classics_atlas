# Effective Approaches to Attention-based Neural Machine Translation（P1 扫读，2015）

- **论文**：Minh-Thang Luong、Hieu Pham、Christopher D. Manning（Stanford）
- **定位**：P1 · 02-seq2seq-attention
- **原文**：`papers/P1-02_2015_luong-attention.pdf`
- **扫读日期**：2026-07-19

## 1. 为什么补读

Bahdanau Attention（[[2015-bahdanau-attention]]）提出“边翻译边对齐”，但架构较复杂、只验证一种 alignment function。Luong 等人把注意力整理成 global/local、四种打分函数与 input-feeding 的可组合组件，奠定了教材和工程中常见的注意力写法。

## 2. 核心贡献

- **Global attention**：每个目标步对全部源位置加权，结构路径比 Bahdanau 模型更直接。
- **Local attention**：只在预测位置 `p_t` 附近窗口 `[p_t-D,p_t+D]` 计算，兼顾 soft attention 可微性与较低成本；包含单调 `local-m` 和学习位置的 `local-p`。
- 系统比较 `dot / general / concat / location` alignment functions。
- **Input feeding**：把上一步 attentional vector 喂给下一步，让模型记住既往对齐，近似 coverage 状态。

## 3. 关键机制 / 公式

Global context：

```text
a_t(s) = softmax(score(h_t, h~_s))
c_t = Σ_s a_t(s) h~_s
h_t_att = tanh(W_c [c_t ; h_t])
```

Local-p 先预测中心：

```text
p_t = S · sigmoid(v_p^T tanh(W_p h_t))
a_t(s) ∝ score(h_t,h~_s) · exp(-(s-p_t)² / 2σ²)
```

`S` 为源句长度，窗口半径实验设 `D=10`，`σ=D/2`。

## 4. 最值得记的证据

- WMT'14 英德：reverse+dropout 非注意力 baseline 14.0 BLEU；加 global attention 16.8、input feeding 18.1、local-p 19.0、unknown replacement 20.9。
- 也就是说在已含 reverse/dropout 的强 baseline 上，local attention + input feeding 带来整整 **+5.0 BLEU**。
- 8-model ensemble 在 WMT'15 英德达到 25.9 NIST BLEU，超过当时 NMT+5-gram reranker 的 24.9。
- 实验使用 4.5M sentence pairs、50k 双语词表、4-layer 1000-cell LSTM；单 K40 训练一个模型需 7–10 天。

## 5. 放回主线的位置

```text
Bahdanau additive attention：首次联合对齐与翻译
        ↓
Luong attention：global/local + 多种 score + input feeding
        ↓
Transformer：dot-product attention 成为唯一序列交互机制
```

今天常说的 dot-product attention 与 attention score taxonomy，更多沿用 Luong 的工程化整理；但历史原创优先级仍应给 Bahdanau。

## 6. 局限与扫读结论

- 注意力改善了信息瓶颈，但 encoder/decoder 仍是逐步运行的 LSTM，训练无法像 Transformer 那样全序列并行。
- 25.9 是 8 模型 ensemble，还叠加 unknown replacement，不是单个 attention 模型的纯提升。
- local attention 依赖翻译中较强的近单调对齐假设，复杂重排语言对未必适用。
- 50k 词表与 `<unk>` replacement 是词级 NMT 时代的方案，后来被 subword tokenization 取代。

**扫读结论**：保留 P1。适合在讲 Bahdanau 后用一页说明“Attention 如何从论文思想变成标准组件”。
