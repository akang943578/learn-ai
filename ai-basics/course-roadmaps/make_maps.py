"""绘制并校验「AI 基础」教材路线图。用法见 README.md。"""

import argparse
import json
import re
import warnings
from itertools import combinations
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import FancyBboxPatch
from PIL import Image


CHAPTERS = [*(f'0.{i}' for i in range(1, 8)), *(f'1.{i}' for i in range(1, 9)),
            '2.1', '2.3', '2.4']
DATA = Path(__file__).resolve().with_name('chapters.json')
WIDTH, HEIGHT, DPI = 1280, 720, 100
INK, TEAL = '#152f3b', '#00665e'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def font(pixels, bold=False):
    name = FontProperties(family='Noto Sans CJK JP', weight='bold' if bold else 'normal')
    return FontProperties(fname=findfont(name, fallback_to_default=False), size=pixels * 72 / DPI)


def render(chapter, destination):
    title, steps = chapter['title'], chapter['steps']
    if not (isinstance(title, str) and title.strip() and isinstance(steps, list)
            and len(steps) == 4 and all(isinstance(pair, list) and len(pair) == 2
            and all(isinstance(s, str) and s.strip() for s in pair) for pair in steps)):
        raise ValueError(f'章节标题和四组步骤名、问题必须是非空文字：{chapter}')

    fig = Figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI, facecolor='#f6f6ef')
    canvas = FigureCanvasAgg(fig)
    measure = canvas.get_renderer().get_text_width_height_descent
    heading, label, body = font(49, True), font(46, True), font(44)
    # 优先在冒号或短句边界换行，再按实际字宽折行；英文单词不拆开。
    def wrap(text, prop, width):
        if measure(text, prop, False)[0] <= width:
            return [text]
        for match in re.finditer(r'[:：，,？！、]|(?=为什么|怎样|怎么|会不会|该从|该拿|需要|要算|要用|有几|有多|在哪|从哪)', text):
            parts = [text[:match.end()].rstrip(), text[match.end():].lstrip()]
            widths = [measure(s, prop, False)[0] for s in parts]
            if width * 0.36 <= min(widths) and max(widths) <= width:
                return parts
        lines, line = [], ''
        for token in re.findall(r'[A-Za-z0-9]+(?:[.\-][A-Za-z0-9]+)*|\s+|.', text):
            if line and measure(line + token, prop, False)[0] > width:
                if token in '，。！？；：、,.:;?!）】」》' and len(line.rstrip()) >= 2:
                    split = re.search(r'(?:[A-Za-z0-9]+|.)$', line.rstrip()).start()
                    if split:
                        lines.append(line[:split].rstrip())
                        line = line[split:].lstrip()
                else:
                    lines.append(line.rstrip())
                    line = ''
            line = (line + token).lstrip()
        return lines + [line.rstrip()]

    margin, gap = 32, 20
    titles = wrap(title, heading, WIDTH - 2 * margin)
    grid_top = 36 + 66 * len(titles)
    card_width = (WIDTH - 2 * margin - gap) / 2
    card_height = (HEIGHT - grid_top - gap - margin) / 2
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT, 0), frameon=False)
    ax.set_axis_off()
    texts = []

    def text(x, y, value, prop, color, bounds):
        artist = ax.text(x, y, value, fontproperties=prop, color=color, va='top',
                         parse_math=False)
        texts.append((artist, bounds))

    header = (margin, 0, WIDTH - margin, grid_top)
    for i, line in enumerate(titles):
        text(margin, 12 + 66 * i, line, heading, INK, header)

    for idx, (name, question) in enumerate(steps):
        row, col = divmod(idx, 2)
        left = margin + col * (card_width + gap)
        top = grid_top + row * (card_height + gap)
        bounds = (left, top, left + card_width, top + card_height)
        ax.add_patch(FancyBboxPatch((left, top), card_width, card_height,
                                    boxstyle='round,pad=0,rounding_size=16',
                                    ec='#b7c9c5', fc='white', lw=1.4))
        names = wrap(name, label, card_width - 118)
        questions = wrap(question, body, card_width - 48)
        y = top + 24
        text(left + 22, y, f'{idx + 1:02d}', label, TEAL, bounds)
        for i, line in enumerate(names):
            text(left + 94, y + 63 * i, line, label, INK, bounds)
        y += 63 * len(names) + 12
        for i, line in enumerate(questions):
            text(left + 24, y + 59 * i, line, body, INK, bounds)

    canvas.draw()
    boxes = []
    for artist, bounds in texts:
        box = artist.get_window_extent(canvas.get_renderer())
        left, top, right, bottom = bounds
        if not (left <= box.x0 <= box.x1 <= right and top <= HEIGHT-box.y1 <= HEIGHT-box.y0 <= bottom):
            raise ValueError(f'{title}：文字超出区域：{artist.get_text()}')
        boxes.append((artist.get_text(), box))
    for (a, box_a), (b, box_b) in combinations(boxes, 2):
        if box_a.overlaps(box_b):
            raise ValueError(f'{title}：文字重叠：{a!r}, {b!r}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.print_png(destination)
    print(f'{destination}  {WIDTH}×{HEIGHT}  布局检查通过')


def contact_sheets(paths, out):
    for start in range(0, len(paths), 3):
        thumbs = []
        for path in paths[start:start + 3]:
            with Image.open(path) as im:
                thumbs.append(im.convert('RGB').resize((390, round(390 * im.height / im.width)),
                                                       Image.Resampling.LANCZOS))
        sheet = Image.new('RGB', (400 * len(thumbs), max(t.height for t in thumbs)), '#c5ccca')
        for i, thumb in enumerate(thumbs):
            sheet.paste(thumb, (400 * i + 5, 0))
        sheet.save(out / f'review-{start // 3 + 1:02d}.png')


def main():
    warnings.filterwarnings('error', message=r'Glyph .* missing from font')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--drafts', type=Path, help='读取各章 item.json 和 road.json')
    parser.add_argument('--out', type=Path, required=True, help='输出目录')
    parser.add_argument('--ready', action='store_true', help='只画已有作者稿，不更新仓库数据')
    parser.add_argument('--pack', action='store_true', help='全量通过后才更新仓库 chapters.json')
    parser.add_argument('--review', action='store_true', help='另存 390px 宽手机预览拼图')
    args = parser.parse_args()
    if (args.ready or args.pack) and not args.drafts or (args.ready and args.pack):
        parser.error('--ready 和 --pack 只能配合 --drafts 单独使用')
    if args.drafts:
        chapters = {}
        for num in CHAPTERS:
            path = args.drafts / num / 'road.json'
            if args.ready and not path.exists():
                continue
            title = read_json(path.with_name('item.json'))['title']
            chapters[num] = {'title': title, 'steps': read_json(path)}
    else:
        chapters = read_json(DATA)
        if set(chapters) != set(CHAPTERS):
            parser.error('chapters.json 未涵盖指定的 18 章')
    if not chapters:
        parser.error('未找到任何作者稿')
    paths = []
    for num, chapter in chapters.items():
        if not chapter['title'].startswith(num + ' '):
            parser.error(f'{num}：章节标题与编号不符')
        path = args.out / num / 'road.png'
        render(chapter, path)
        paths.append(path)
    if args.review:
        contact_sheets(paths, args.out)
    if args.pack:
        temp = DATA.with_suffix('.json.new')
        temp.write_text(json.dumps(chapters, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        temp.replace(DATA)


if __name__ == '__main__':
    main()
