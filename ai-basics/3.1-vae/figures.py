import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text


def save(fig, path):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = [item for item in fig.findobj(Text) if item.get_visible() and item.get_text().strip()]
    boxes = []
    for label in labels:
        box = label.get_window_extent(renderer)
        if box.width <= 1 or box.height <= 1:
            continue
        assert fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max), label.get_text()
        for other in boxes:
            assert not box.overlaps(other), label.get_text()
        boxes.append(box)
    fig.savefig(path, dpi=180, facecolor='white')
    plt.close(fig)


def draw_all(directory, originals, reconstructions, generated, mu, colors):
    directory.mkdir(parents=True, exist_ok=True)
    font_manager.findfont('Noto Sans CJK JP', fallback_to_default=False)
    plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'font.size': 13, 'axes.unicode_minus': False})
    fig = plt.figure(figsize=(6.5, 2.75))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
    for y, left, mid, right, color in [(.65, '输入原图', '编码后取中心', '解码 · 重建', '#13665e'),
                                        (.22, '没有原图', '随机抽坐标', '解码 · 生成', '#894313')]:
        for x, text in zip((.14, .50, .86), (left, mid, right)):
            ax.text(x, y, text, ha='center', va='center', color=color, size=16,
                    bbox=dict(boxstyle='round,pad=.32', facecolor='#f6f8f8', edgecolor=color))
        for a, b in ((.26, .355), (.645, .725)):
            ax.annotate('', xy=(b, y), xytext=(a, y), arrowprops=dict(arrowstyle='->', color=color))
    ax.text(.5, .92, '同一个解码器，两种起点', ha='center', va='center', weight='bold', size=17)
    save(fig, directory/'routes.png')

    fig = plt.figure(figsize=(6.5, 3.05))
    for i, (label, images) in enumerate([('原图', originals), ('重建', reconstructions), ('生成', generated)]):
        y = .69 - i*.315
        fig.text(.025, y+.125, label, va='center', size=16)
        for j, image in enumerate(images):
            ax = fig.add_axes([.155+.138*j, y, .12, .255])
            ax.imshow(image.reshape(28, 28), cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            ax.set_axis_off()
    save(fig, directory/'digits.png')

    fig, ax = plt.subplots(figsize=(6.5, 4.9))
    fig.subplots_adjust(left=.13, right=.85, bottom=.15, top=.88)
    cmap = plt.get_cmap('tab10')
    for i in range(10):
        points = mu[colors == i].numpy()
        ax.scatter(points[:, 0], points[:, 1], s=13, alpha=.7, color=cmap(i), label=str(i), linewidth=0)
    ax.set_xticks([-2, 0, 2]); ax.set_yticks([-2, 0, 2])
    ax.set_aspect('equal', adjustable='box'); ax.set_xlabel('中心的第一维'); ax.set_ylabel('中心的第二维')
    ax.set_title('每个点是一张测试图的编码中心', size=17, pad=10)
    ax.legend(loc='center left', bbox_to_anchor=(1.02,.5), frameon=False, handletextpad=.1,
              borderaxespad=0, labelspacing=.15, fontsize=12, markerscale=2)
    save(fig, directory/'latent.png')
