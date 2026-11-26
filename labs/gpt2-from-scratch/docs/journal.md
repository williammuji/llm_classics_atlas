# 实现日志

按 `step-XX` 记录每一步做了什么、哪里容易错、实测数字是多少。
环境:Apple M1 Max / 32GB,Python 3.12,PyTorch 2.10。

## step-00 · 搭架子

- 核心实现只依赖 `torch`;`regex` 用于预分词,`safetensors` 读权重。
- `transformers` 只在 `tests/` 里当"标准答案"用,核心代码不 import —— 这是面试题的约束,也是讲课的约束。
- 官方词表(`vocab.json` / `merges.txt`)和本机 HF 缓存里的权重都不入库,用脚本获取。
