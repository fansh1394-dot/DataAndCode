# -*- coding: utf-8 -*-
"""生成论文用图表（纯 Python SVG，无第三方依赖）。
输出到 docs/figs/*.svg，并汇总成 docs/figs/index.html 便于查看。
"""
import json, os, math

ROOT = r"c:\Users\不如喝茶去\Desktop\双光谱毕设"
FIGS = os.path.join(ROOT, "docs", "figs")
os.makedirs(FIGS, exist_ok=True)

with open(os.path.join(ROOT, "docs", "_figdata.json"), encoding="utf-8") as f:
    D = json.load(f)

ARMS = D["arms"]
ARM_LABEL = {"v2_N0_s0": "N0 (baseline)", "v2_S5_s0": "S5 (reliable+p=0.3)",
             "v2_S6a_s0": "S6a (gated)", "v2_S7_s0": "S7 (gated+distill, B3)",
             "v2_S8a_s0": "S8a (gated+p=0.2+w_fuse2, B4a)", "v2_S4_s0": "S4 (reliable+p=0.5)"}
ARM_COLOR = {"v2_N0_s0": "#2b6cb0", "v2_S5_s0": "#2f855a", "v2_S6a_s0": "#805ad5",
             "v2_S7_s0": "#c53030", "v2_S8a_s0": "#dd6b20", "v2_S4_s0": "#718096"}


def esc(s):
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def line_chart(title, series, ylabel, xlabel="epoch", W=760, H=420,
               ymin=None, ymax=None, yline=None, fname="fig.svg"):
    """series: list of (label, color, xs, ys)"""
    pad_l, pad_r, pad_t, pad_b = 70, 200, 46, 52
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    allx = [x for _, _, xs, _ in series for x in xs]
    ally = [y for _, _, _, ys in series for y in ys if y is not None]
    x0, x1 = min(allx), max(allx)
    y0 = ymin if ymin is not None else min(ally)
    y1 = ymax if ymax is not None else max(ally)
    if y1 - y0 < 1e-6:
        y1 = y0 + 1e-3

    def sx(x): return pad_l + (x - x0) / (x1 - x0) * pw
    def sy(y): return pad_t + (1 - (y - y0) / (y1 - y0)) * ph

    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="Segoe UI, Arial, sans-serif">']
    p.append(f'<rect width="{W}" height="{H}" fill="white"/>')
    p.append(f'<text x="{W/2}" y="26" text-anchor="middle" font-size="15" font-weight="700">{esc(title)}</text>')
    # y grid + ticks
    nticks = 6
    for i in range(nticks + 1):
        yv = y0 + (y1 - y0) * i / nticks
        yy = sy(yv)
        p.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l+pw}" y2="{yy:.1f}" stroke="#eee"/>')
        p.append(f'<text x="{pad_l-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#555">{yv:.4f}</text>')
    # x ticks
    for i in range(nticks + 1):
        xv = x0 + (x1 - x0) * i / nticks
        xx = sx(xv)
        p.append(f'<text x="{xx:.1f}" y="{pad_t+ph+18}" text-anchor="middle" font-size="11" fill="#555">{int(xv)}</text>')
    # axis labels
    p.append(f'<text x="{pad_l+pw/2}" y="{H-14}" text-anchor="middle" font-size="12" fill="#333">{esc(xlabel)}</text>')
    p.append(f'<text x="16" y="{pad_t+ph/2}" text-anchor="middle" font-size="12" fill="#333" transform="rotate(-90 16 {pad_t+ph/2})">{esc(ylabel)}</text>')
    # optional hline
    if yline is not None and y0 <= yline <= y1:
        yy = sy(yline)
        p.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l+pw}" y2="{yy:.1f}" stroke="#999" stroke-dasharray="4 3"/>')
    # series polylines
    for label, color, xs, ys in series:
        pts = []
        for x, y in zip(xs, ys):
            if y is None:
                continue
            pts.append(f"{sx(x):.1f},{sy(y):.1f}")
        if pts:
            p.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(pts)}"/>')
    # legend
    lx = pad_l + pw + 14
    ly = pad_t + 6
    for label, color, _, _ in series:
        p.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+18}" y2="{ly}" stroke="{color}" stroke-width="2.5"/>')
        p.append(f'<text x="{lx+24}" y="{ly+4}" font-size="11" fill="#222">{esc(label)}</text>')
        ly += 19
    p.append('</svg>')
    out = os.path.join(FIGS, fname)
    open(out, "w", encoding="utf-8").write("\n".join(p))
    return fname


def bar_chart(title, labels, values, colors, ylabel, W=760, H=420, ymin=0.0, ymax=1.0,
              fname="bar.svg", val_fmt="{:.4f}", hline=None):
    pad_l, pad_r, pad_t, pad_b = 70, 30, 46, 78
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    n = len(values)

    def sy(y): return pad_t + (1 - (y - ymin) / (ymax - ymin)) * ph
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="Segoe UI, Arial, sans-serif">']
    p.append(f'<rect width="{W}" height="{H}" fill="white"/>')
    p.append(f'<text x="{W/2}" y="26" text-anchor="middle" font-size="15" font-weight="700">{esc(title)}</text>')
    nticks = 6
    for i in range(nticks + 1):
        yv = ymin + (ymax - ymin) * i / nticks
        yy = sy(yv)
        p.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l+pw}" y2="{yy:.1f}" stroke="#eee"/>')
        p.append(f'<text x="{pad_l-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#555">{yv:.2f}</text>')
    bw = pw / n * 0.55
    for i, (lab, val, col) in enumerate(zip(labels, values, colors)):
        cx = pad_l + pw * (i + 0.5) / n
        yv = sy(val)
        ybase = sy(ymin)
        p.append(f'<rect x="{cx-bw/2:.1f}" y="{yv:.1f}" width="{bw:.1f}" height="{ybase-yv:.1f}" fill="{col}" opacity="0.85"/>')
        p.append(f'<text x="{cx:.1f}" y="{yv-5:.1f}" text-anchor="middle" font-size="11" fill="#111">{val_fmt.format(val)}</text>')
        # x label (wrap)
        words = lab.split(" ")
        for wi, wd in enumerate(words):
            p.append(f'<text x="{cx:.1f}" y="{pad_t+ph+20+wi*13:.1f}" text-anchor="middle" font-size="10.5" fill="#333">{esc(wd)}</text>')
    if hline is not None and ymin <= hline <= ymax:
        yy = sy(hline)
        p.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l+pw}" y2="{yy:.1f}" stroke="#c53030" stroke-dasharray="5 3"/>')
    p.append(f'<text x="16" y="{pad_t+ph/2}" text-anchor="middle" font-size="12" fill="#333" transform="rotate(-90 16 {pad_t+ph/2})">{esc(ylabel)}</text>')
    p.append('</svg>')
    out = os.path.join(FIGS, fname)
    open(out, "w", encoding="utf-8").write("\n".join(p))
    return fname


made = []

# 图1：both/fuse 收敛曲线（各臂）
series = []
for a in ["v2_N0_s0", "v2_S5_s0", "v2_S6a_s0", "v2_S7_s0", "v2_S8a_s0", "v2_S4_s0"]:
    d = ARMS.get(a)
    if not d:
        continue
    series.append((ARM_LABEL[a], ARM_COLOR[a], d["epochs"], d["both_fuse"]))
made.append(line_chart("Fig.1  Fused-branch mAP50-95 on 'both' frames (per epoch)",
                       series, "mAP50-95 (fuse/both)", ymin=0.55, ymax=0.72, fname="fig1_both_fuse_curves.svg"))

# 图2：gain_over_rgb 曲线
series = []
for a in ["v2_N0_s0", "v2_S5_s0", "v2_S6a_s0", "v2_S7_s0", "v2_S8a_s0"]:
    d = ARMS.get(a)
    if not d:
        continue
    series.append((ARM_LABEL[a], ARM_COLOR[a], d["epochs"], d["gain"]))
made.append(line_chart("Fig.2  Fusion gain over RGB (per epoch)",
                       series, "mAP gain (fuse - rgb)", ymin=-0.03, ymax=0.02, yline=0.0,
                       fname="fig2_gain_over_rgb.svg"))

# 图3：mask ablation（fuse 在 drop_rgb_term 下的下降）
sm = D["summary"]
labels = ["N0*", "S4", "S5", "S6a", "S7", "S8a"]
delta = [-0.4710, -0.4710, -0.5594, -0.7123, None, None]  # N0 探针不适用(no-op)，与 S4 同值仅占位
# 用真实已知值：S4 -0.4710, S6a -0.7123, S5 -0.5594；S7/S8a 未跑探针 -> 标注
drop_vals = {"S4": 0.4710, "S5": 0.5594, "S6a": 0.7123}
labels2 = ["S4\n(conv p=0.5)", "S5\n(conv p=0.3)", "S6a\n(gated)"]
vals2 = [0.4710, 0.5594, 0.7123]
colors2 = [ARM_COLOR["v2_S4_s0"], ARM_COLOR["v2_S5_s0"], ARM_COLOR["v2_S6a_s0"]]
made.append(bar_chart("Fig.3  fuse mAP drop under drop_rgb_term (pseudo-fusion extent)",
                      labels2, vals2, colors2, "Δ mAP50-95 (drop)", ymin=0.0, ymax=0.8,
                      val_fmt="-{:.4f}",
                      fname="fig3_mask_drop.svg", hline=0.15))

# 图4：可解码性 AUC
auc = D.get("decode_s6a", {}).get("AUC", {})
labels4 = ["RGB half\n(pre-fusion)", "IR half\n(pre-fusion)", "fused out\n(post)"]
vals4 = [auc.get("rgb", 0), auc.get("ir", 0), auc.get("out", 0)]
colors4 = ["#2b6cb0", "#c53030", "#2f855a"]
made.append(bar_chart("Fig.4  Linear decodability (AUC) of fusion-neck features",
                      labels4, vals4, colors4, "AUC", ymin=0.5, ymax=1.0,
                      val_fmt="{:.4f}", fname="fig4_decodability_auc.svg", hline=0.5))

# 图5：S7 vs S8a（B3 失败 vs B4a 部分有效）——both/fuse 与 gain 双图并排
series = []
for a in ["v2_S7_s0", "v2_S8a_s0"]:
    d = ARMS.get(a)
    if d:
        series.append((ARM_LABEL[a], ARM_COLOR[a], d["epochs"], d["gain"]))
made.append(line_chart("Fig.5  B3 (S7) vs B4a (S8a): fusion gain over RGB",
                       series, "mAP gain (fuse - rgb)", ymin=-0.03, ymax=0.02, yline=0.0,
                       fname="fig5_s7_vs_s8a_gain.svg"))

# 图6：cls_loss_fuse 曲线（监督强度）
series = []
for a in ["v2_S6a_s0", "v2_S7_s0", "v2_S8a_s0"]:
    d = ARMS.get(a)
    if d:
        series.append((ARM_LABEL[a], ARM_COLOR[a], d["epochs"], d["cls_fuse"]))
made.append(line_chart("Fig.6  Fused-branch classification loss (training pressure)",
                       series, "cls_loss (fuse)", ymin=0.3, ymax=2.0, fname="fig6_cls_loss_fuse.svg"))

# index.html
html = ["<!doctype html><meta charset='utf-8'><title>论文图表</title>",
        "<body style='font-family:Segoe UI,Arial;max-width:900px;margin:24px auto'>",
        "<h2>伪融合因果诊断 — 论文图表</h2>",
        "<p style='color:#666'>纯 SVG，可直接插入论文或转 PDF/PNG。数据源：v2 正式实验 results.csv 与 diag_*AUC.json。</p>"]
for f in made:
    html.append(f"<h3>{esc(f)}</h3><img src='{f}' style='max-width:100%;border:1px solid #eee'>")
html.append("</body>")
open(os.path.join(FIGS, "index.html"), "w", encoding="utf-8").write("\n".join(html))
print("FIGURES:", made)
print("OUT DIR:", FIGS)
