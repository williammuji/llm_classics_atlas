# Deck · LLM 经典论文演进史

面向公司内新人的放映材料,目前包含两门课:

- **LLM 经典论文演进史**:内容来自本仓库 `notes/` 与 `00-overview/` 的精读成果,包含 19 篇 P0 主线论文和 16 张原创讲解图。
- **自己实现 GPT-2**:配套 [`labs/gpt2-from-scratch/`](../labs/gpt2-from-scratch/README.md),27 页,按 `step-00` … `step-05` 六个 git tag 讲从零实现、对拍和训练。

## 交付物

| 文件 | 作用 |
|------|------|
| `LLM-Evolution-Slides.dc.html` | 37 页、16:9 的放映幻灯片,每页在 `data-speaker-notes` 中嵌入讲者备注 |
| `LLM-Evolution-Speaker-Script.dc.html` | 按 37 页幻灯片组织的约 30 分钟演讲稿,适合阅读或打印为 PDF |
| `GPT2-From-Scratch-Slides.dc.html` | 《自己实现 GPT-2》27 页放映幻灯片,讲者备注同样嵌在 `data-speaker-notes` 中 |
| `GPT2-From-Scratch-Speaker-Script.dc.html` | 《自己实现 GPT-2》约 45 分钟演讲稿,含讲前准备与现场演示命令 |
| `assets/diagrams/*.svg` | 讲解图,也是仓库内唯一维护的图源:16 张论文图 + 4 张 `gpt2-lab-*` 实现图 |
| `deck-stage.js` | 幻灯片缩放、翻页、缩略图轨和打印样式 |
| `doc-page.js` | 演讲稿分页与打印样式 |
| `support.js` | `.dc.html` 组件运行时,负责加载 React 和本地组件 |

## 目录结构

```text
deck/
├── LLM-Evolution-Slides.dc.html
├── LLM-Evolution-Speaker-Script.dc.html
├── GPT2-From-Scratch-Slides.dc.html
├── GPT2-From-Scratch-Speaker-Script.dc.html
├── deck-stage.js
├── doc-page.js
├── support.js
├── README.md
└── assets/
    └── diagrams/             # 16 张论文讲解图 + 4 张 gpt2-lab-*.svg
```

幻灯片使用 `assets/diagrams/<name>.svg` 相对路径。移动 HTML、运行时脚本或 `assets/` 时必须保持上述相对结构。

## 启动

不要直接双击 `file://` 打开。`support.js` 会通过 `fetch()` 加载本地组件,因此应从仓库根目录启动静态服务器:

```bash
cd /path/to/llm_classics_atlas
python3 -m http.server 8000
```

浏览器访问:

- 幻灯片:`http://localhost:8000/deck/LLM-Evolution-Slides.dc.html`
- 演讲稿:`http://localhost:8000/deck/LLM-Evolution-Speaker-Script.dc.html`
- GPT-2 幻灯片:`http://localhost:8000/deck/GPT2-From-Scratch-Slides.dc.html`
- GPT-2 演讲稿:`http://localhost:8000/deck/GPT2-From-Scratch-Speaker-Script.dc.html`

无需安装 npm 依赖或执行构建。运行时会从 `unpkg.com` 加载 React/ReactDOM,字体来自 Google Fonts,首次打开需要网络。

## 放映操作

| 操作 | 按键或方式 |
|------|------------|
| 下一页 | `→`、`↓`、`PageDown` 或空格 |
| 上一页 | `←`、`↑` 或 `PageUp` |
| 首页/末页 | `Home` / `End` |
| 回到首页 | `R` |
| 跳到第 1–10 页 | 数字键 `1`–`9`,数字键 `0` 对应第 10 页 |
| 跳转页面 | 点击左侧缩略图 |

窄屏下缩略图轨会隐藏。触摸设备可点击画面左半侧/右半侧翻页。

## 打印与导出

- 幻灯片:在浏览器中执行“打印 → 存储为 PDF”,每张幻灯片会单独分页。
- 演讲稿:同样使用浏览器打印;`doc-page.js` 会按纸张尺寸分页。
- 讲者备注不会在独立的放映界面中展开显示;放映时请配合演讲稿使用。

## 内容维护

- 改幻灯片内容或讲者备注:`LLM-Evolution-Slides.dc.html`。
- 改展开台词:`LLM-Evolution-Speaker-Script.dc.html`。
- 改讲解图:`assets/diagrams/*.svg`。
- 增删或改名图文件后,同步检查幻灯片中的 `<img src="assets/diagrams/...">`。
- `gpt2-lab-training.svg` 由 `labs/gpt2-from-scratch/scripts/plot_loss.py` 从训练日志生成,重新训练后重跑脚本即可;其余三张 `gpt2-lab-*` 图手工维护。
- 代码块写在 `<pre class="code">` 里时,不要让两个 `<span>` 之间只隔一个换行:运行时会删掉纯空白文本节点,两行代码会被并成一行。

主线为:表示 → 架构 → 规模 → 对齐 → 推理 → 工具 → 效率。论文笔记见仓库 `notes/`,完整阶段地图见 `00-overview/LLM经典论文演进史.md`。
