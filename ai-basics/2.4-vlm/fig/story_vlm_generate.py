"""Illustrate next-token generation using the recorded tennis answer.

Run: python fig/story_vlm_generate.py [output.png]
The pieces are a retokenization of the decoded text, not a generation trace.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

from chk import chk


directory = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path, nargs="?", default=directory / "story_vlm_generate.png")
args = parser.parse_args()
font_manager.findfont("Noto Sans CJK JP", fallback_to_default=False)
plt.rcParams["font.family"] = "Noto Sans CJK JP"
log = (directory.parent / "vlm_cpu.out").read_text(encoding="utf-8")
question = "图里有几个人,他们在做什么?"
answer = log.split("-- img 1000 | " + question + "\n")[1].splitlines()[0].strip()
assert answer.startswith("图中有13")

fig = plt.figure(figsize=(12, 4.8), dpi=145, facecolor="#faf9f5")
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, 1), ylim=(0, 1))
ax.set_axis_off()
ax.text(.035, .875, "每次只写一小段，刚写出的也会成为下一步的输入", fontsize=21, color="#193744")
ax.text(.035, .745, "网球合影这一问的实际回答：" + answer, fontsize=14, color="#394f57")

blue = ("#e5f0f6", "#154c6a")
orange = ("#ffebd8", "#794016")
cards = [
    ("第一次读入", "照片、问题", "和聊天格式", blue),
    ("给候选打分，选一段", "「图」", "示意的第一小段", orange),
    ("把编号放回输入", "读入「图」", "沿用前面的图文", blue),
    ("重新打分，再选一段", "「中有」", "接到「图」后面", orange),
]
for i, (title, main, detail, (fill, ink)) in enumerate(cards):
    x = .035 + .249 * i
    width = .183
    ax.add_patch(FancyBboxPatch((x, .30), width, .32, boxstyle="round,pad=0.008,rounding_size=0.014",
                                facecolor=fill, edgecolor="none"))
    center = x + width / 2
    ax.text(center, .546, title, ha="center", fontsize=12, color=ink)
    ax.text(center, .433, main, ha="center", fontsize=20, color=ink)
    ax.text(center, .344, detail, ha="center", fontsize=12, color=ink)
    if i < len(cards) - 1:
        ax.annotate("", xy=(x + .236, .459), xytext=(x + .196, .459),
                    arrowprops={"arrowstyle": "-|>", "color": "#59656b", "lw": 1.6})

ax.text(.035, .167, "把回答重新分词，开头可读作「图 / 中有 / 1 / 3」。蓝色是输入，橙色是新选的小段。",
        fontsize=13, color="#233e4c")
ax.text(.035, .080, "日志保存了完整回答，没有记录每一步实际选中的编号或候选概率。", fontsize=12, color="#465a64")
chk(fig)
fig.savefig(args.output)
plt.close(fig)
