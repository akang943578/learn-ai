"""从 2.4-vlm 目录运行 python fig/story_vlm_input.py [输出目录]。"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

from chk import chk


HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
OUT.mkdir(exist_ok=True, parents=True)
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 14})
INK, TEAL, AMBER = "#182e42", "#076967", "#86541a"


def canvas(height):
    fig, ax = plt.subplots(figsize=(9, height), dpi=140)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.set_axis_off()
    return fig, ax


def label(ax, x, y, text, color=INK, size=14, weight="normal", align="left"):
    ax.text(x, y, text, va="center", ha=align, fontsize=size, color=color,
            fontweight=weight)


def save(fig, name):
    chk(fig)
    fig.savefig(OUT / f"{name}.png", facecolor="white")
    plt.close(fig)


def regions():
    fig, ax = canvas(4.6)
    label(ax, 4, 91, "同一张照片，可以留下怎样的记录？", size=20, weight="bold")
    photo = np.asarray(Image.open(HERE.parent / "coco1000.jpg"))
    # 保持 4:3；六格仅用于说明位置，不代表真实切块数。
    left, right, bottom, top = 4, 44, 24, 24 + 40 * 9 / 4.6 * 3 / 4
    ax.imshow(photo, extent=(left, right, bottom, top), aspect="auto")
    for x in np.linspace(left, right, 4)[1:-1]:
        ax.plot([x, x], [bottom, top], color="white", lw=2)
    ax.plot([left, right], [(top + bottom) / 2] * 2, color="white", lw=2)
    label(ax, 4, 16, "白线标出六个示意区域", size=12)
    label(ax, 50, 75, "人写一句配文", AMBER, 16, "bold")
    label(ax, 50, 62, "“一群人在网球场上。”", size=15)
    label(ax, 50, 43, "视觉编码器保留各块的输出", TEAL, 16, "bold")
    label(ax, 50, 30, "左上块 → 一行数", size=15)
    label(ax, 50, 18, "上排中间块 → 另一行数……", size=15)
    save(fig, "story_regions")


def seats():
    fig, ax = canvas(4.9)
    label(ax, 4, 92, "把视觉向量填入预留的位置", size=20, weight="bold")
    label(ax, 4, 78, "顺序", size=13)
    label(ax, 17, 78, "先排好位置", size=13)
    label(ax, 50, 78, "送入语言模型的四行数", size=13)
    patches = np.array([[1, 2], [2, 1]])
    weights = np.array([[1, 0], [0, 1], [1, -1]])
    rows = np.array([[0, 0, 0], [0, 0, 0], [0, 3, 1], [-2, 1, 0]])
    rows[:2] = patches @ weights.T
    positions = ["留给图块甲", "留给图块乙", "问题的词元甲", "问题的词元乙"]
    for i, (position, row) in enumerate(zip(positions, rows)):
        y = 66 - i * 15
        color, fill = (TEAL, "#e6f3f0") if i < 2 else (AMBER, "#fff1de")
        ax.add_patch(Rectangle((3, y-6), 93, 12, color=fill))
        label(ax, 6, y, str(i + 1))
        label(ax, 17, y, position, color)
        label(ax, 49, y, "[ " + ",   ".join(map(str, row)) + " ]", size=15)
        label(ax, 75, y, "投影结果" if i < 2 else "文字查表", color, 13)
    label(ax, 4, 8, "逐行往下读：每行都是三个数，前两行随照片而变。", size=12)
    save(fig, "story_seats")


if __name__ == "__main__":
    regions()
    seats()
