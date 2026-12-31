"""Run: python fig/story_clip_training.py [output_directory]. No weights needed."""

import contextlib
import io
from pathlib import Path
import runpy
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np


def check_layout(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    bounds = [t.get_window_extent(renderer) for t in labels]
    for i, box in enumerate(bounds):
        if not (fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1)):
            raise ValueError(f"文字出界：{labels[i].get_text()}")
        for j, other in enumerate(bounds[:i]):
            if box.overlaps(other):
                raise ValueError(f"文字重叠：{labels[i].get_text()} / {labels[j].get_text()}")
    print(f"检查 {len(labels)} 个文字框：无重叠、无出界。")


def main():
    source = Path(__file__).resolve().parents[1] / "hand2.py"
    with contextlib.redirect_stdout(io.StringIO()):
        scores = np.array(runpy.run_path(str(source))["S"])
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 16})
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), dpi=160)
    fig.subplots_adjust(left=.04, right=.98, top=.84, bottom=.08, wspace=.16)
    columns = [
        ("固定狗图，横读第 2 行", scores[1, :], ["猫句", "狗句", "汽车句"], 1, 0),
        ("固定猫句，竖读第 1 列", scores[:, 0], ["猫图", "狗图", "汽车图"], 0, 1),
    ]
    for ax, (title, values, names, paired, wrong) in zip(axes, columns):
        shares = np.exp(values) / np.exp(values).sum()
        ax.set(xlim=(-.24, .70), ylim=(-.6, 2.6))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, loc="left", weight="bold")
        ax.axis("off")
        for i, (name, share) in enumerate(zip(names, shares)):
            color = "#16735b" if i == paired else "#bd571f" if i == wrong else "#8e99a8"
            label = "原配" if i == paired else ""
            ax.text(-.04, 2-i, name, ha="right", va="center")
            ax.barh(2-i, share, color=color, height=.44)
            ax.text(share+.014, 2-i, f"{share:.3f} {label}".strip(), va="center", fontsize=14)
    check_layout(fig)
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    fig.savefig(output / "story_clip_training.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
