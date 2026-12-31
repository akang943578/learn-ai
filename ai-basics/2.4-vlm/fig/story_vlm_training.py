"""Draw the LLaVA training diagrams. Usage: python story_vlm_training.py OUTPUT_DIR"""

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch


INK = "#162d40"
MUTED = "#4d6072"
GREEN = "#006747"
GREY = "#edf0f2"
MINT = "#d9f2dc"


def canvas(title, subtitle, height):
    fig, ax = plt.subplots(figsize=(10, height), dpi=160)
    fig.subplots_adjust(0.02, 0.025, 0.98, 0.975)
    ax.set(xlim=(0, 10), ylim=(0, height))
    ax.axis("off")
    ax.text(0.14, height - 0.4, title, fontsize=20, color=INK, weight="bold")
    ax.text(0.15, height - 0.77, subtitle, fontsize=12, color=MUTED)
    return fig, ax


def card(ax, x, y, width, height, label, fill, color=INK):
    ax.add_patch(FancyBboxPatch((x, y), width, height,
                                boxstyle="round,pad=0.015,rounding_size=0.08",
                                linewidth=0, facecolor=fill))
    ax.text(x + width / 2, y + height / 2, label, ha="center", va="center",
            fontsize=13, color=color, linespacing=1.5)


def save(fig, ax, path):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = [(text.get_text(), text.get_window_extent(renderer)) for text in ax.texts]
    for name, rect in labels:
        if not (fig.bbox.contains(*rect.min) and fig.bbox.contains(*rect.max)):
            raise ValueError(f"Clipped label: {name}")
    for (name, rect), (other, bounds) in combinations(labels, 2):
        if rect.overlaps(bounds):
            raise ValueError(f"Overlapping labels: {name} / {other}")
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"{path.name}: {len(labels)} labels, none overlapping or clipped")


def stages(directory):
    fig, ax = canvas("两次训练，各改哪一段权重？", "LLaVA-1.5　·　绿色更新，灰色冻结；两种颜色都参加计算。", 3.42)
    for y, stage, modules in [
        (1.42, "①　图片配文", [("图像编码器", False), ("接头", True), ("语言模型", False)]),
        (0.44, "②　指令问答", [("图像编码器", False), ("接头", True), ("语言模型", True)]),
    ]:
        ax.text(0.16, y + 0.35, stage, va="center", color=INK, fontsize=14)
        for x, (label, updated) in zip([2.02, 4.17, 6.32], modules):
            state = "更新" if updated else "冻结"
            card(ax, x, y, 1.62, 0.76, f"{label}\n{state}", MINT if updated else GREY,
                 GREEN if updated else MUTED)
            ax.annotate("", xy=(x + 2.07, y + 0.38), xytext=(x + 1.7, y + 0.38),
                        arrowprops={"arrowstyle": "-|>", "color": MUTED})
        ax.text(8.52, y + 0.38, "下个词的概率", va="center", fontsize=13, color=INK)
    save(fig, ax, directory / "train_stages.png")


def targets(directory):
    fig, ax = canvas("想检查“红”，先让模型看到什么？", "公交车颜色题　·　用三个中文 token 示意，省略聊天格式。", 4.6)
    ax.text(0.17, 3.35, "每一步可读的条件", color=MUTED, fontsize=13, weight="bold")
    ax.text(7.51, 3.35, "要预测的标准词", color=GREEN, fontsize=13, weight="bold")
    words = ["白", "和", "红", "结束符"]
    for i, target in enumerate(words):
        y = 2.58 - i * 0.7
        card(ax, 0.18, y, 3.0, 0.54, "公交车图像行 ＋ 颜色问题", GREY, MUTED)
        for j, prefix in enumerate(words[:i]):
            card(ax, 3.48 + j * 0.85, y, 0.71, 0.54, prefix, "#e5effb")
        ax.annotate("", xy=(7.36, y + 0.27), xytext=(6.55, y + 0.27),
                    arrowprops={"arrowstyle": "-|>", "color": GREEN})
        card(ax, 7.50, y, 1.65, 0.54, target, MINT, GREEN)
    save(fig, ax, directory / "train_targets.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    output = parser.parse_args().output_dir
    output.mkdir(parents=True, exist_ok=True)
    family = "Noto Sans CJK JP"
    font_manager.findfont(family, fallback_to_default=False)
    plt.rcParams["font.family"] = family
    stages(output)
    targets(output)
