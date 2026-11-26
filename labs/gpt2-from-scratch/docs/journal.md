# 实现日志

按 `step-XX` 记录每一步做了什么、哪里容易错、实测数字是多少。
环境:Apple M1 Max / 32GB,Python 3.12,PyTorch 2.10。

## step-00 · 搭架子

- 核心实现只依赖 `torch`;`regex` 用于预分词,`safetensors` 读权重。
- `transformers` 只在 `tests/` 里当"标准答案"用,核心代码不 import —— 这是面试题的约束,也是讲课的约束。
- 官方词表(`vocab.json` / `merges.txt`)和本机 HF 缓存里的权重都不入库,用脚本获取。

## step-01 · byte-level BPE tokenizer

- `tokenizer.py` 约 170 行,包括编码、解码、特殊 token 和教学版 `train_bpe()`。
- 验收:9 类样本(英文缩写、首尾空格、数字、中文、emoji、制表/换行、代码、`<|endoftext|>`、空串)与 HF `tokenizers` 逐 token 一致,且往返无损。
- 坑 1:**BPE 不跨"词"合并**。先用正则预分词,再在每个词内部合并;空格归到后一个词的开头(`Ġworld`)。
- 坑 2:**合并顺序看 rank,不看频次**。编码时每轮选 merges.txt 里最靠前的 pair,而不是当前词里最频繁的 pair;训练时才看频次。
- 坑 3:**一个 token 可能只是半个汉字**。"你" 是 3 个 UTF-8 字节,被切成 `ä½` + `ł` 两个 token。逐 token 解码会出现乱码,必须攒够字节再 `decode`。
- 坑 4:`transformers` 5.x 的 `GPT2TokenizerFast(vocab_file=..., merges_file=...)` 返回空结果,测试改用 `tokenizers` 库按 GPT-2 方式组装参考实现。
- 观察:中文在 GPT-2 词表里很"贵"。`你好,世界。` 6 个字符编码成 10 个 token,英文大约 4 个字符 1 个 token。
