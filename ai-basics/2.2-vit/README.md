# 2.2 ViT：把图片当作 token 序列

[文章：把图片当作 token 序列](https://edgeever.jklands.com/share/ai-2-2-vit)

## 重画文章里的分类、注意力和位置示意图

三张图都能在 CPU 上离线重画，不用下载模型，也不需要 Hugging Face 缓存或 `vit_out.npz`。分类概率来自仓库保存的原始推理日志；四块注意力权重是手设的，位置图只示意猫图和狗图如何共用位置表。

从仓库根目录运行。请在 Python 环境中安装下列依赖，并确保系统有 `Noto Sans CJK JP` 中文字体（Ubuntu 软件包 `fonts-noto-cjk`）。命令为本次输出新建一个本地目录，不覆盖仓库的日志或照片。

```bash
cd ai-basics/2.2-vit
python -m pip install matplotlib numpy Pillow
figdir="$PWD/fig"
out=$(mktemp -d)
python "$figdir/story_vit_predictions.py" "$out/story_vit_predictions.png"
python "$figdir/story_vit_attention.py" "$out/story_vit_attention.png"
(cd "$out" && python "$figdir/story_vit_positions.py")
echo "$out"
```

| 输出 PNG | 输入及含义 |
| --- | --- |
| `story_vit_predictions.png` | 读 `vit_infer.out` 和 `img/` 里的猫、狗、自行车照片，逐张画出分数最高的三个类别。 |
| `story_vit_attention.png` | 用手设的一行五个权重演示如何去掉 `[CLS]` 自身，再把其余四项排回 2×2 网格。 |
| `story_vit_positions.png` | 读 `img/cat.jpg`、`img/dog.jpg`，标出两张图上查同一行位置表的块。脚本写入当前目录。 |

猫照为 Wikimedia Commons 的 *Felis catus-cat on snow.jpg*，Von.grzanka 摄，CC BY-SA 3.0；`cat224.png` 是裁成正方形并缩放的版本。狗照为 *Golden Retriever Dukedestiny01 drvd.jpg*，Janneke Vreugdenhil 原图、Anka Friedrich 裁剪，公有领域。自行车照为 *Left side of Flying Pigeon.jpg*，齐健摄，CC BY 2.0。

## 原始实验索引

训练和推理数字均来自原稿在 2 核 ARM CPU、约 11 GB 内存上的实测。这次重画没有重新训练。按主题列出文件，旧脚本名中的 `s1`、`s2`、`s3` 是原稿分组。

| 主题 | 脚本、数据和输出 |
| --- | --- |
| 切块、投影、打乱顺序 | `patch.py` 读 `cat224.png`；`patch.out` 保存线性层和步长 16 卷积的验证，两种输出最大差 `2.62e-06`。 |
| 手算 | `toy.py`、`toy.out`：4×4 小图切块、位置相加和三个 token 的注意力展开（rollout）。 |
| CIFAR-10 训练 | `train_vit.py` 对比参数量约 81 万的 ViT 和 ResNet；`train_vit_cpu.out` 保存测试集前 2,000 张的准确率。训练取训练集前 1 万张，原运行限时 45 分钟，ResNet 第 4 轮没跑完。统一取第 3 轮：patch 4 为 38.90%，patch 8 为 35.65%，ResNet 为 52.10%。 |
| 预训练 ViT 分类及内部数据 | `vit_infer.py` 读 `img/`，用 `google/vit-base-patch16-224` 分类；`vit_infer.out` 保留原输出（略去下载提示）。脚本另写未入库的 `vit_out.npz`，供实测热图使用。 |
| 原稿图 | `fig/p_map.py`（路线图）、`fig/fig_s1.py`（切块和结构）、`fig/fig_s2.py`（训练曲线）、`fig/fig_s3.py`（预训练、注意力热图、位置相似度）、`fig/fig_new.py`（手算与对照图，含相邻章节的 `cats.npy`，可用环境变量 `CATS` 指定绝对路径）。`fig/base.py` 和 `fig/chk.py` 管理绘图样式和文字重叠检查。 |

原实测热图在包括 `[CLS]` 的 197 个位置上做注意力归一化；去掉 `[CLS]` 列后不再归一化，均分基准为 `1/197`。`s3_attn` 各面板独立调色；rollout 估计跨层路径权重，不衡量类别贡献。位置表中 `(7,7)` 和 `(7,8)` 的余弦为 0.800，同行或同列平均 0.455，其余不同位置平均 −0.062。

## 复跑原始实验（可选）

从本章目录 `ai-basics/2.2-vit` 运行，保留原始 `.out`，新结果打印到终端。`train_vit.py` 首次运行要下载 CIFAR-10 到 `data/`；`vit_infer.py` 首次要下载约 330 MB 模型，再次推理可复用本地缓存。

```bash
python -m pip install -r ../../requirements.txt
python patch.py
python toy.py
python train_vit.py 4 10000 2000
python vit_infer.py
(cd fig && python p_map.py && python fig_s1.py && python fig_s2.py && python fig_new.py && python fig_s3.py)
```

缩小版训练在原机器上全部跑完估计超过 50 分钟，换机器后准确率和耗时可能变化。`python train_vit.py 20` 为完整数据集的 20 轮配置，原稿未实测。`fig_s2.py` 默认读入库的训练日志；`fig_s3.py` 需要推理生成的数组。旧绘图命令会在 `fig/` 写入本地 PNG。
