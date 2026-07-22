# Slides · 公司内部分享稿

约 37 页的 LLM 经典论文分享稿,面向应届毕业生。源文件用 [Marp](https://marp.app/)(Markdown 幻灯片)编写,含每页演讲者备注(talk track)。在原 34 页基础上保留全部内容,新增 Transformer 三页加深专题。

## 文件

- `LLM经典论文分享.md` — 唯一源文件(可版本管理、可编辑)
- `LLM经典论文分享.pptx` / `.pdf` — 导出产物(已在 `.gitignore` 中,由脚本生成,不入库)

## 结构(约 37 页)

1. 封面
2. 阅读方法(三档分级 + 九字段)
3. 全景演进逻辑
4. 时间线(19 篇 P0)
5. 三条主线叙事
6–10. 基础与序列建模
11–17. Transformer / GPT-1 / BERT / T5；Transformer 图后新增 QKV 手推、Multi-head/Mask/Cross-attention、复杂度专题
18–31. 规模、对齐与推理、知识与工具、开源与效率
32–33. 系统工程分隔页 + 全景表(P1)
34–35. 前沿观察分隔页 + P2 清单
36–37. 学习路径建议 + 收尾

满版图页直接复用 `../assets/figures/*.png`(1600×900),每张图本身就是一页完整幻灯片。

## 导出

需要 `marp`(`npm i -g @marp-team/marp-cli`):

```bash
cd slides
# PPTX(可在 PowerPoint / Keynote 打开继续编辑)
marp LLM经典论文分享.md --pptx --allow-local-files -o LLM经典论文分享.pptx
# PDF(直接放映 / 打印)
marp LLM经典论文分享.md --pdf  --allow-local-files -o LLM经典论文分享.pdf
# 本地预览(热更新)
marp -s .
```

> 演讲者备注写在每页的 HTML 注释里,导出 PPTX 后进入 PowerPoint 的备注栏。

## 修改建议

- 改内容:直接编辑 `.md`,重新导出即可。
- 改配色/字号:改文件顶部 frontmatter 的 `style` 段。
- 换图:重画 `assets/diagrams/*.svg` → 用 `rsvg-convert` 重生成 PNG → 重新导出。
