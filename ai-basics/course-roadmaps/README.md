# AI 基础 · 章节路线图

每张图采用 1280 × 720 的横版画布，保留文章的完整标题。按编号先读上排（左 01、右 02），再读下排（左 03、右 04）。每一步给出一个读完相应内容后应能回答的问题。覆盖 0.1–0.7、1.1–1.8、2.1、2.3、2.4；公开图片随文章托管在 EdgeEver，仓库只保存绘图程序 `make_maps.py` 和文字数据 `chapters.json`。

## 从仓库数据重画

在本目录运行，需要 Python 3.10+、Matplotlib 3.7+、Pillow 9.1+ 及 **Noto Sans CJK JP** 字体（常规和粗体；Debian/Ubuntu 的软件包名为 `fonts-noto-cjk`）。安装了 `uv` 时可直接运行：

```bash
uv run --with 'matplotlib>=3.7' --with 'Pillow>=9.1' python make_maps.py --out ~/ai-roadmaps --review
```

也可在已有依赖的 Python 环境中直接运行 `python make_maps.py --out ~/ai-roadmaps --review`。例如 0.1 的原图写到 `~/ai-roadmaps/0.1/road.png`。命令逐图检查文字包围框是否全部在标题区或相应卡片内，并检查任意两段文字是否相交。`--review` 将原图缩到手机宽度（390 像素），每三张汇成一张 `review-*.png`，供人工检查字体、顺序和换行。这些 PNG 不提交。

## 从作者稿更新

作者稿每章一个目录。`0.1/item.json` 的 `title` 字段含编号和完整文章标题，`0.1/road.json` 是四组 `[步骤名, 问题]`。下面的 `drafts` 应设为这些章节目录的上一级。两条命令都只读取作者的 JSON：

```bash
drafts=~/ai-course-drafts
python make_maps.py --drafts "$drafts" --out "$drafts" --ready --review
python make_maps.py --drafts "$drafts" --out "$drafts" --pack --review
```

`--ready` 供编辑期间试画，仅处理已存在 `road.json` 的目标章节。`--pack` 要求 18 章全部到齐，且布局检查全部通过，才整体替换本目录的 `chapters.json`。每次定稿后检查对应的最新拼图；已有作者稿和文章均不会被改写。
