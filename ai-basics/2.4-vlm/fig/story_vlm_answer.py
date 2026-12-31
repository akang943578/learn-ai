"""Compare two Qwen2-VL answers with the original COCO photos.

Run: python fig/story_vlm_answer.py [output.png]
Photos: o0bsessed (CC BY 2.0), DocChewbacca (CC BY-SA 2.0).
Composite: CC BY-SA 2.0. Photo links and licenses appear in the article.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

from chk import chk


chapter = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path, nargs="?", default=chapter / "fig/story_vlm_answer.png")
args = parser.parse_args()
font = "Noto Sans CJK JP"
font_manager.findfont(font, fallback_to_default=False)
plt.rcParams["font.family"] = font
fig = plt.figure(figsize=(11, 6.6), dpi=145, facecolor="#faf9f5")
fig.text(.035, .93, "先看照片，再核对回答里的数量和动作", fontsize=22, color="#192e35")

photos = [
    (.035, chapter / "coco1000.jpg", "网球场上的人", "图中有13个人，他们在打网球。",
     "12 个人站着合影，中间的人捧着奖杯。", "#9c411f", "o0bsessed · CC BY 2.0"),
    (.52, chapter.parent / "2.3-clip/data/cats.jpg", "沙发上的猫", "图里有两只猫，它们在沙发上休息。",
     "一左一右，两只猫都躺着。", "#00695e", "DocChewbacca · CC BY-SA 2.0"),
]
log = (chapter / "vlm_cpu.out").read_text(encoding="utf-8").splitlines()
for x, path, title, answer, evidence, color, credit in photos:
    assert "  " + answer in log, "Answer differs from vlm_cpu.out"
    fig.text(x, .85, title, fontsize=16, color="#263d46")
    ax = fig.add_axes([x, .295, .45, .535], anchor="W")
    with Image.open(path) as image:
        ax.imshow(image)
    ax.set_axis_off()
    fig.text(x, .247, credit, fontsize=10, color="#576570")
    fig.text(x, .168, "回答  " + answer, fontsize=14, color="#192e35")
    fig.text(x, .092, "核对  " + evidence, fontsize=14, color=color)

chk(fig)
fig.savefig(args.output)
plt.close(fig)
