"""把 out/log.csv 画成讲义用的 SVG(纯标准库,不依赖 matplotlib)。

用法:python scripts/plot_loss.py [out/log.csv] [../../deck/assets/diagrams/gpt2-lab-training.svg]
"""
import csv
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
src = Path(sys.argv[1]) if len(sys.argv) > 1 else LAB / "out" / "log.csv"
dst = Path(sys.argv[2]) if len(sys.argv) > 2 else LAB.parents[1] / "deck" / "assets" / "diagrams" / "gpt2-lab-training.svg"

rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(src))]
steps = [r["step"] for r in rows]
train = [r["train_loss"] for r in rows]
val = [r["val_loss"] for r in rows]
best_i = min(range(len(val)), key=val.__getitem__)

# 画布与坐标
X0, Y0, W, H = 150, 200, 980, 560   # 绘图区左上角与宽高
y_max, y_min = 11.0, 0.0
x_max = max(steps)
sx = lambda s: X0 + W * s / x_max
sy = lambda v: Y0 + H * (y_max - v) / (y_max - y_min)


def polyline(vals, color, dash=""):
    pts = " ".join(f"{sx(s):.1f},{sy(v):.1f}" for s, v in zip(steps, vals))
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="4" stroke-linejoin="round"{d}/>'


grid = []
for v in range(0, 12, 2):
    grid.append(f'<line x1="{X0}" y1="{sy(v):.1f}" x2="{X0 + W}" y2="{sy(v):.1f}" stroke="#e2e8f0" stroke-width="1.5"/>')
    grid.append(f'<text x="{X0 - 16}" y="{sy(v) + 6:.1f}" class="ax" text-anchor="end">{v}</text>')
tick = 500 if x_max > 1000 else 100
for s in range(0, int(x_max) + 1, tick):
    grid.append(f'<text x="{sx(s):.1f}" y="{Y0 + H + 32}" class="ax" text-anchor="middle">{s}</text>')

bs, bv = steps[best_i], val[best_i]
import math
ln_v = math.log(50257)
svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900" role="img" aria-labelledby="title desc">
  <title id="title">小 GPT 在本仓库笔记上的训练曲线</title>
  <desc id="desc">train 与 val loss 随步数变化:val 在第 {int(bs)} 步达到最低 {bv:.2f},之后 train 继续下降而 val 回升,出现过拟合。</desc>
  <style>
    text {{ font-family: 'Noto Sans SC', 'PingFang SC', sans-serif; fill: #141414; }}
    .T {{ font-family: 'Noto Serif SC', 'Songti SC', serif; font-size: 40px; font-weight: 700; }}
    .S {{ font-size: 22px; fill: #3b4654; }}
    .ax {{ font-family: 'IBM Plex Mono', Menlo, monospace; font-size: 18px; fill: #64748b; }}
    .H {{ font-size: 26px; font-weight: 700; }}
    .note {{ font-size: 20px; fill: #334155; }}
    .sm {{ font-size: 18px; fill: #64748b; }}
    .big {{ font-family: 'Noto Serif SC', 'Songti SC', serif; font-size: 44px; font-weight: 700; }}
  </style>
  <defs><linearGradient id="top" x1="0" x2="1"><stop offset="0" stop-color="#dde1e6"/><stop offset="1" stop-color="#d2d7dd"/></linearGradient>
  <filter id="shadow" x="-10%" y="-10%" width="120%" height="130%"><feDropShadow dx="0" dy="8" stdDeviation="12" flood-color="#111c28" flood-opacity="0.12"/></filter></defs>
  <rect width="1600" height="900" fill="#f8fafc"/>
  <rect width="1600" height="124" fill="url(#top)"/>
  <text x="70" y="64" class="T">Step 05 · 从零训练:loss 会降,也会过拟合</text>
  <text x="72" y="101" class="S">4 层 · 256 维 · 4 头 · ctx 256 · 在本仓库 25 篇中文笔记(12 万 token)上训练 {int(x_max)} 步</text>
  <rect x="52" y="146" width="1130" height="700" rx="24" fill="#ffffff" filter="url(#shadow)"/>
  {''.join(grid)}
  <line x1="{X0}" y1="{sy(ln_v):.1f}" x2="{X0 + W}" y2="{sy(ln_v):.1f}" stroke="#cbd5e1" stroke-width="2" stroke-dasharray="6 6"/>
  <text x="{X0 + W - 8}" y="{sy(ln_v) - 10:.1f}" class="sm" text-anchor="end">ln(50257) = {ln_v:.2f}:随机猜的起点</text>
  <rect x="{sx(bs) - 2:.1f}" y="{Y0}" width="{sx(x_max) - sx(bs) + 2:.1f}" height="{H}" fill="#fff7ed" opacity="0.6"/>
  <text x="{sx(bs) + 14:.1f}" y="{Y0 + 30}" class="note" fill="#c2410c">val 不再下降 → 开始背训练集</text>
  {polyline(train, "#5685ba")}
  {polyline(val, "#c2410c")}
  <circle cx="{sx(bs):.1f}" cy="{sy(bv):.1f}" r="9" fill="#c2410c"/>
  <text x="{sx(bs):.1f}" y="{sy(bv) - 22:.1f}" class="note" text-anchor="middle">最佳 val {bv:.2f} @ {int(bs)}</text>
  <text x="{X0 + W / 2}" y="{Y0 + H + 66}" class="ax" text-anchor="middle">step</text>
  <text x="{X0 - 70}" y="{Y0 + H / 2}" class="ax" text-anchor="middle" transform="rotate(-90 {X0 - 70} {Y0 + H / 2})">cross-entropy (nats / token)</text>
  <rect x="{X0 + W - 230}" y="{Y0 + 70}" width="210" height="88" rx="12" fill="#ffffff" stroke="#e2e8f0" stroke-width="2"/>
  <line x1="{X0 + W - 210}" y1="{Y0 + 100}" x2="{X0 + W - 170}" y2="{Y0 + 100}" stroke="#5685ba" stroke-width="4"/><text x="{X0 + W - 158}" y="{Y0 + 107}" class="note">train</text>
  <line x1="{X0 + W - 210}" y1="{Y0 + 136}" x2="{X0 + W - 170}" y2="{Y0 + 136}" stroke="#c2410c" stroke-width="4"/><text x="{X0 + W - 158}" y="{Y0 + 143}" class="note">val</text>

  <rect x="1206" y="146" width="342" height="700" rx="24" fill="#ffffff" filter="url(#shadow)"/>
  <text x="1236" y="200" class="sm">起点</text>
  <text x="1236" y="250" class="big">{train[0]:.2f}</text>
  <text x="1236" y="282" class="sm">≈ ln V,初始化健康</text>
  <line x1="1236" y1="312" x2="1518" y2="312" stroke="#e2e8f0" stroke-width="2"/>
  <text x="1236" y="354" class="sm">最佳 val loss</text>
  <text x="1236" y="404" class="big" fill="#c2410c">{bv:.2f}</text>
  <text x="1236" y="436" class="sm">第 {int(bs)} 步,保存为 ckpt.pt</text>
  <line x1="1236" y1="466" x2="1518" y2="466" stroke="#e2e8f0" stroke-width="2"/>
  <text x="1236" y="508" class="sm">终点 train / val</text>
  <text x="1236" y="558" class="big">{train[-1]:.2f} / {val[-1]:.2f}</text>
  <text x="1236" y="590" class="sm">差距越拉越大 = 过拟合</text>
  <line x1="1236" y1="620" x2="1518" y2="620" stroke="#e2e8f0" stroke-width="2"/>
  <text x="1236" y="662" class="H">数据才是瓶颈</text>
  <text x="1236" y="698" class="note">12 万 token 对 1600 万参数</text>
  <text x="1236" y="730" class="note">远远不够;GPT-2 用了</text>
  <text x="1236" y="762" class="note">40GB 的 WebText</text>
  <text x="1518" y="822" class="sm" text-anchor="end">数据:out/log.csv</text>
</svg>
'''
dst.write_text(svg, encoding="utf-8")
print(f"wrote {dst}  (best val {bv:.3f} @ step {int(bs)})")
