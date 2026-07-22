# Slides · Marp 版分享稿

约 37 页的 LLM 经典论文分享稿,面向应届毕业生。它是 `deck/` HTML 放映稿之外的 Marp Markdown 版本,包含演讲者备注,适合导出 PPTX/PDF 后继续编辑或离线放映。

## 文件

- `LLM经典论文分享.md`:唯一入库的 Marp 源文件。
- `LLM经典论文分享.pptx` / `.pdf`:本地导出物,由 `.gitignore` 排除。
- `../deck/assets/diagrams/*.svg`:与 HTML deck 共用的 16 张讲解图。

## 内容结构

1. 导入、阅读方法与全景演进逻辑。
2. 基础与序列建模。
3. Transformer、预训练与三页 Transformer 专题。
4. 规模、对齐、推理、RAG/Agent、开源效率。
5. 系统工程、前沿观察、学习路径与收尾。

满版图页直接引用 `../deck/assets/diagrams/*.svg`,不再维护单独的 PNG 副本。

## 导出

需要 [Marp CLI](https://github.com/marp-team/marp-cli):

```bash
npm install -g @marp-team/marp-cli
cd slides

# PowerPoint / Keynote 可继续编辑
marp LLM经典论文分享.md --pptx --allow-local-files -o LLM经典论文分享.pptx

# 直接放映或打印
marp LLM经典论文分享.md --pdf --allow-local-files -o LLM经典论文分享.pdf

# 本地预览,支持热更新
marp -s . --allow-local-files
```

演讲者备注写在每页的 HTML 注释中,导出 PPTX 后会进入 PowerPoint 的备注栏。

## 修改

- 改内容:编辑 `LLM经典论文分享.md`,然后重新导出。
- 改配色或字号:修改 Markdown 顶部 front matter 的 `style`。
- 改图:编辑 `../deck/assets/diagrams/*.svg`;HTML deck 与 Marp 稿会共同使用更新后的 SVG。
