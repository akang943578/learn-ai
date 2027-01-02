"""Create the two article figures and check text bounding boxes."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from gan import CENTERS, assess


def save(fig, labels, path):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(renderer) for t in labels]
    for i, box in enumerate(boxes):
        assert fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max)
        assert all(not box.overlaps(other) for other in boxes[:i])
    fig.savefig(path, facecolor='white')
    plt.close(fig)


def draw(results, dest):
    dest.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'figure.dpi': 120})
    fig = plt.figure(figsize=(8, 3.25))
    labels = []
    rows = [('① 更新判别器 D', '真点与生成点', 'D 打分', '纠正真假判断'),
            ('② 更新生成器 G', '噪声经 G 成点', 'D 打分', '让生成点得高分')]
    for y, (title, *steps), color in zip((.85, .42), rows, ('#15546d', '#8e3f1d')):
        labels.append(fig.text(.03, y, title, color=color, size=21, va='center'))
        for x, s in zip((.20, .50, .80), steps):
            labels.append(fig.text(x, y-.20, s, ha='center', va='center', size=16))
        for x in (.36, .64):
            labels.append(fig.text(x, y-.20, '→', color=color, ha='center', va='center', size=19))
    save(fig, labels, dest/'updates.png')

    fig, axes = plt.subplots(1, 3, figsize=(8, 3.28))
    fig.subplots_adjust(left=.012, right=.988, bottom=.15, top=.84, wspace=.08)
    labels = []
    for ax, name, title, color in zip(axes, results, ('真点', '基准训练', 'G 学得更快'),
                                      ('#165a6b', '#165a6b', '#ac4123')):
        pts = results[name][:512]
        ax.scatter(*pts.T, s=6, c=color, alpha=.55, linewidths=0)
        for center in CENTERS:
            ax.add_patch(Circle(center, .25, fill=False, lw=.8, color='#3c4951'))
        ax.set(xlim=(-3.1, 3.1), ylim=(-3.1, 3.1), aspect='equal', xticks=[], yticks=[])
        labels.append(ax.set_title(title, size=18))
        covered, _, _ = assess(results[name])
        labels.append(ax.set_xlabel(f'覆盖 {covered}/8', size=16))
    save(fig, labels, dest/'samples.png')
