"""Generate paper figures from exported results (run locally after syncing results)."""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLORS = ["#8f9bb3", "#ef6c3b", "#4353ff", "#0ea5a4"]


def fig_framework(out):
    fig, ax = plt.subplots(figsize=(11.2, 3.0), dpi=220)
    ax.set_xlim(0, 11.2); ax.set_ylim(0, 3.0); ax.axis("off")

    def box(x, y, w, h, title, sub, fc="#f4f6ff", ec="#9aa7c2"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1c2434")
        ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=8.2, color="#5a6780")

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, lw=1.3, color="#7a88a6"))

    box(0.05, 1.0, 1.35, 1.0, "输入图像", "224×224 RGB")
    box(1.85, 1.0, 1.55, 1.0, "ResNet-50", "conv1~layer2 冻结")
    box(3.85, 1.0, 1.55, 1.0, "语义解耦", "s_c = h ⊙ e_c", fc="#eef0ff", ec="#4353ff")
    # loss cluster
    ax.add_patch(FancyBboxPatch((5.85, 0.28), 2.65, 2.42, boxstyle="round,pad=0.02,rounding_size=0.14",
                                fc="#ffffff", ec="#4353ff", lw=1.3, ls="--"))
    ax.text(7.17, 2.46, "多分支联合优化", ha="center", va="center", fontsize=10, fontweight="bold", color="#4353ff")
    tags = [("Partial BCE", "仅已知标签位置", "#f1f3fa"), ("ILRB", "批次内语义混合 (α)", "#f1f3fa"),
            ("PLRB + GMM", "高斯原型混合 (β)", "#e8fbf4"), ("Partial SupCon", "类别语义对比 (τ)", "#e8fbf4")]
    for i, (t, s, c) in enumerate(tags):
        y = 1.95 - i * 0.5
        ax.add_patch(FancyBboxPatch((6.05, y), 2.25, 0.4, boxstyle="round,pad=0.02,rounding_size=0.08", fc=c, ec="#c5cfe6", lw=0.9))
        ax.text(6.2, y + 0.2, t, ha="left", va="center", fontsize=8.8, fontweight="bold", color="#1c2434")
        ax.text(7.45, y + 0.2, s, ha="left", va="center", fontsize=7.6, color="#5a6780")
    box(9.0, 1.0, 1.0, 1.0, "分类器", "共享超平面")
    ax.text(10.35, 1.5, "→ 20 类概率", ha="center", va="center", fontsize=9.5, color="#1c2434")
    box(9.0, 0.05, 2.05, 0.62, "原型库更新", "KMeans / 自适应 GMM", fc="#fff8ef", ec="#ef6c3b")

    arrow(1.4, 1.5, 1.85, 1.5); arrow(3.4, 1.5, 3.85, 1.5); arrow(5.4, 1.5, 6.05, 1.5)
    arrow(8.5, 1.5, 9.0, 1.5); arrow(10.0, 1.5, 10.1, 1.5)
    arrow(7.17, 0.28, 7.17, 0.02); arrow(9.0, 0.36, 7.7, 0.36)
    ax.text(5.6, 2.78, "训练阶段", fontsize=8.5, color="#8a97ae")
    fig.tight_layout(pad=0.1)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_ratio_mAP(payload, out):
    methods, ratios = payload["methods"], payload["ratios"]
    fig, ax = plt.subplots(figsize=(6.4, 4.5), dpi=220)
    x = np.arange(len(ratios)); w = 0.19
    for i, m in enumerate(methods):
        vals = [m["values"].get(str(r), {}).get("mAP", np.nan) * 100 for r in ratios]
        bars = ax.bar(x + (i - 1.5) * w, vals, w * 0.92, label=m["label"], color=COLORS[i], edgecolor="white")
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.7, "%.1f" % v, ha="center", va="bottom", fontsize=7.6, color="#33405a")
    if payload.get("full_label"):
        f = payload["full_label"]["mAP"] * 100
        ax.axhline(f, color="#0b8f6f", ls="--", lw=1.2)
        ax.text(-0.42, f + 0.8, "全监督参考 %.1f%%" % f, ha="left", va="bottom", fontsize=8.2, color="#0b8f6f")
    ax.set_xticks(x); ax.set_xticklabels(["%d%%" % r for r in ratios])
    ax.set_xlabel("已知标签比例"); ax.set_ylabel("测试集 mAP (%)")
    ax.set_ylim(60, 92)
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7.6, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_curves(payload, out):
    curves = payload.get("curves", {})
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=220)
    for i, (name, arr) in enumerate(curves.items()):
        ep = np.arange(1, len(arr) + 1)
        ax.plot(ep, np.array(arr) * 100, marker="o", ms=3.2, lw=1.8, color=COLORS[i % len(COLORS)], label=name)
    ax.set_xlabel("训练轮次 (epoch)"); ax.set_ylabel("测试集 mAP (%)")
    ax.grid(ls=":", alpha=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7.8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_gmm_viz(viz_data, out, cls="person"):
    if cls not in viz_data["classes"]:
        cls = viz_data["classes"][0]
    idx = viz_data["classes"].index(cls)
    viz, stat = viz_data["viz"][idx], viz_data["stats"][idx]
    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=220)
    pts = np.array(viz["points"])
    ax.scatter(pts[:, 0], pts[:, 1], s=7, c="#8f9bb3", alpha=0.45, label="语义特征样本", edgecolors="none")
    palette = ["#ef6c3b", "#4353ff", "#0ea5a4", "#a855f7", "#eab308"]
    for i, (m, cov) in enumerate(zip(viz["gmm_means"], viz["gmm_covs"])):
        m = np.array(m); cov = np.array(cov)
        vals, vecs = np.linalg.eigh(cov)
        order = vals.argsort()[::-1]
        vals, vecs = vals[order], vecs[:, order]
        ang = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
        w, h = 2 * 1.5 * np.sqrt(np.maximum(vals, 1e-9))
        ax.add_patch(Ellipse(m, w, h, angle=ang, fc=palette[i % 5], ec=palette[i % 5], lw=1.6, alpha=0.22))
        ax.add_patch(Ellipse(m, w, h, angle=ang, fc="none", ec=palette[i % 5], lw=1.6, label="GMM 分量 %d" % (i + 1)))
        ax.scatter([m[0]], [m[1]], marker="D", s=46, c=palette[i % 5], edgecolors="white", zorder=5)
    km = np.array(viz["kmeans_means"])
    ax.scatter(km[:, 0], km[:, 1], marker="P", s=60, c="#111827", edgecolors="white", label="KMeans 质心")
    ax.set_xlabel("主成分 1"); ax.set_ylabel("主成分 2")
    ax.set_title("类别 “%s”：已知正样本 %d，GMM 有效分量 %d，ε=%.1e" % (
        cls, stat["n_samples"], stat["eff_components"], stat["reg_covar"]), fontsize=9.5)
    ax.grid(ls=":", alpha=0.35)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7.4, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=os.path.join(ROOT, "results", "all_results.json"))
    p.add_argument("--viz", default=os.path.join(ROOT, "app", "static", "data", "prototypes_viz.json"))
    p.add_argument("--out-dir", default=os.path.join(ROOT, "paper", "figures"))
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    payload = json.load(open(args.results, encoding="utf-8"))
    fig_framework(os.path.join(args.out_dir, "fig1_framework.png"))
    fig_ratio_mAP(payload, os.path.join(args.out_dir, "fig2_ratio_mAP.png"))
    fig_curves(payload, os.path.join(args.out_dir, "fig3_curves.png"))
    if os.path.exists(args.viz):
        viz = json.load(open(args.viz, encoding="utf-8"))
        fig_gmm_viz(viz, os.path.join(args.out_dir, "fig4_gmm_viz.png"))
    print("figures saved to", args.out_dir)


if __name__ == "__main__":
    main()
