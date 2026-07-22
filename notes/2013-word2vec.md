# Efficient Estimation of Word Representations in Vector Space(Word2Vec, 2013)

- **作者/机构**:Tomas Mikolov, Kai Chen, Greg Corrado, Jeffrey Dean(Google)
- **链接**:arXiv:1301.3781 · `papers/P0-02_2013_word2vec.pdf`
- **档位**:P0
- **所属阶段**:01-foundations
- **精读日期**:2026-07-18(W1)

> 注:本文(ICLR'13 workshop 版)提出 CBOW / Skip-gram 两个架构与类比评测集。
> 负采样(negative sampling)与子采样其实是同年 NIPS 的姊妹篇 *Distributed Representations of Words and Phrases*(文末引用 [21]);本文用的加速手段是**层次 softmax(Huffman 树)**。精读时二者常合称 "Word2Vec"。

## 1. 历史问题

NNLM([[2003-nnlm]])证明了联合学习词向量可行,但**太慢**:瓶颈在投影层→非线性隐藏层→|V| 输出层的 `N×D×H + H×V` 计算。当时最好的词向量要么来自这类带非线性隐藏层的 NNLM/RNNLM(训练动辄数周),要么维度低、语料小。结果是:高质量词向量无法在十亿词级语料上训练,词的相似性只能停留在"France 和 Italy 相近"这种直觉展示,缺乏严格的量化评测。

## 2. 一句话创新

**砍掉非线性隐藏层**,用两个极简的 log-linear 架构(CBOW / Skip-gram)在十亿词级语料上高效学出高质量词向量——并发现这些向量支持 `vec(King) − vec(Man) + vec(Woman) ≈ vec(Queen)` 这样的线性类比。

## 3. 方法结构

训练复杂度统一写作 `O = E × T × Q`(E=epoch 数,T=语料词数,Q=每样本复杂度)。核心是把 Q 压到最小:

**CBOW(Continuous Bag-of-Words)**:用上下文预测中心词。
- 去掉非线性隐藏层,投影层对所有上下文词**共享并求和**(词序被丢弃,故称 bag-of-words)。
- `Q = N×D + D×log₂(V)`。

**Skip-gram**:用中心词预测周围的词。
- 对当前词,预测前后各 C 范围内的词;实现上对每个词随机取窗口 R∈[1,C],做 R×2 次分类。
- `Q = C×(D + D×log₂(V))`。
- 论文用 C=10。

两者都用**层次 softmax + Huffman 树**把输出层从 |V| 降到约 log₂(V);在 DistBelief 上做异步 mini-batch SGD + Adagrad 分布式训练。

```
   CBOW:  [w_{t-2},w_{t-1},w_{t+1},w_{t+2}] → SUM → 预测 w_t
   Skip-gram:  w_t → 分别预测 w_{t-2},w_{t-1},w_{t+1},w_{t+2}
```

## 4. 核心公式

Skip-gram 的训练目标(最大化上下文对数概率,本文用层次 softmax 近似):

```
maximize  (1/T) Σ_{t=1}^{T} Σ_{-c≤j≤c, j≠0}  log P(w_{t+j} | w_t)
```

线性类比的求解(论文 §4 的 word offset 技巧):

```
X = vec("biggest") − vec("big") + vec("small")
answer = argmax_w  cos(vec(w), X)     # 排除输入的三个词
```

## 5. 实验证据

在自建的 **Semantic-Syntactic Word Relationship** 测试集(8869 语义 + 10675 句法类比题,精确匹配才算对):

- **架构对比**(相同 320M 词、640 维,Table 3):Skip-gram 语义准确率 **55%** 远超 NNLM(23%)、RNNLM(9%);CBOW 句法准确率 **64%** 最高。
- **规模化**(DistBelief 6B 词,Table 6):Skip-gram 1000 维总准确率 **65.6%**,CBOW 1000 维 63.7%,而 NNLM 100 维仅 50.8% 且训练慢一个量级(14×180 CPU·天 vs 2.5×125)。
- **数据 vs 维度**(Table 2):准确率随语料量和维度**同时**上升,但单加其一会饱和——预示了 scaling 需要多因素协同([[2020-scaling-laws]] 的前奏)。
- **效率**:1.6B 词训练 CBOW < 1 天;Skip-gram 约 3 天。
- **类比示例**(Table 8):France→Paris 得 Japan→Tokyo;copper→Cu 得 zinc→Zn;Einstein→scientist 得 Messi→midfielder。

## 6. 相对前作新增内容

相对 **NNLM**([[2003-nnlm]]):去掉了最贵的非线性隐藏层,把"学词向量"和"学语言模型"解耦——本文只学词向量本身,用简单得多的目标换来百倍数据吞吐。这是"**简单模型 + 海量数据 > 复杂模型 + 小数据**"的明确宣言(§1),也是 scaling 思想的一次早期预演。

相对 **RNNLM**(Mikolov 自己的博士工作):RNNLM 在 320M 词上训练约 8 周;本文同数据下 Skip-gram 几天完成且类比准确率更高。

相对此前所有词向量工作:首次提供了**线性类比**这一严格量化评测(而非"看最近邻直觉判断"),并证明向量空间里蕴含可代数操作的语义/句法正则性。

## 7. 后续影响

- **词向量成为 NLP 标配**:预训练词向量 + 下游任务,是"预训练表示"范式的雏形,直接通往 ELMo/BERT/GPT。
- `king − man + woman ≈ queen` 成为深度学习最广为人知的演示,进入无数教科书与分享。
- 催生 GloVe([[glove]])等后继;Google 开源的 C++ 代码(每小时数十亿词)让词向量迅速普及工业界。
- "简单目标 + 大数据"的经验直接影响后来 scaling law 的信念。

## 8. 局限

- **一词一向量**:静态表示,无法处理一词多义(bank=河岸/银行)——ELMo/BERT 的上下文相关表示才解决。
- **忽略词序**:CBOW 的 bag-of-words 丢弃了顺序信息。
- **评测的形态学盲区**:精确匹配 + 无词形输入,论文自陈 100% 准确率不可能达到(表 8 的合理答案按精确匹配也只约 60%)。
- 只是词级表示,不建模句子/篇章。

## 9. 幻灯片保留的一张图

**两选一**:
1. 经典的 `king/queen/man/woman` 向量平行四边形图(自画,最直观)。
2. 论文 Fig.1:CBOW vs Skip-gram 的输入-投影-输出对比图(讲清两个架构的差异)。

分享建议:主图用平行四边形讲"向量里有语义",副位小图放 CBOW/Skip-gram 结构。
- 原创图:[Word2Vec:向量空间里出现了语义代数](../deck/assets/diagrams/2013-word2vec-analogy.svg)
- 图文件:`deck/assets/diagrams/2013-word2vec-analogy.svg`

## 附:金句摘录与个人疑问

- §1 核心信念:简单模型在海量数据上训练,胜过复杂系统在少量数据上训练。
- 疑问:CBOW 句法强、Skip-gram 语义强(Table 3),为何?(直觉:Skip-gram 对每个中心词做多次预测、对低频词更充分,利于语义;CBOW 平均上下文、训练快,利于高频句法模式。分享时可留作互动问题。)
