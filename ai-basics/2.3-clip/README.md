# 2.3 CLIP：图文对齐

[文章：CLIP 图文对齐](https://edgeever.jklands.com/share/ai-2-3-clip)

## 重画长颈鹿、图文配对和猫狗候选的示例

从仓库根目录运行。绘图只需 Python、下列库和 `Noto Sans CJK JP` 中文字体（Ubuntu 软件包 `fonts-noto-cjk`）。不用下载 CIFAR-10、加载模型或准备本地权重缓存。以下命令只把 PNG 写到本次新建的本地目录，不覆盖仓库的日志或照片。

```bash
cd ai-basics/2.3-clip
python -m pip install matplotlib numpy Pillow
out=$(mktemp -d)
python fig/story_clip_compare.py "$out/story_clip_compare.png"
python fig/story_clip_towers.py "$out/story_clip_towers.png"
python fig/story_clip_training.py "$out"
python fig/story_clip_use.py "$out/story_clip_use.png"
echo "$out"
```

| 输出 PNG | 输入及含义 |
| --- | --- |
| `story_clip_compare.png` | 用 `giraffe.jpg`、`fixed_class.out` 和 `shapes.out` 对读同一张长颈鹿照片的结果：ResNet 的固定类别与 CLIP 对两个候选句子的余弦。 |
| `story_clip_towers.png` | 示意两路编码器各自概括输入，投影为 512 维单位向量后再比较。不读照片或日志。 |
| `story_clip_training.png` | 从 `hand2.py` 取手设的 3×3 相似度表，分别横读一行、竖读一列计算配对份额。它接收输出**目录**，不运行 CLIP 训练。 |
| `story_clip_use.png` | 从 `clip_zeroshot.out` 读出同一张猫图的分数。十选一保留原份额，二选一只取猫和狗的原份额再归一化。 |

## 原始实验索引

模型分类、检索和玩具训练结果都来自原稿在 2 核 ARM CPU（约 11 GB 内存）上的实测，这次重画没有重新训练。表中用主题定位，旧图文件名中的 `s1`、`s2`、`s3` 是原稿分组。

| 主题 | 脚本、输入和原输出 |
| --- | --- |
| 固定类别与自由写候选 | `fixed_class.py`、`shapes.py` 读 `giraffe.jpg`。`fixed_class.out` 中没有长颈鹿这一类，前三名为岩蟒 0.253、孔雀 0.130、披肩榛鸡 0.108。`shapes.out` 中图像输出 `(1, 768)`，图像和文本投影矩阵分别为 `(768, 512)`、`(512, 512)`；图像与长颈鹿句、猫句的余弦为 0.324、0.207。 |
| 配对、双向损失、温度 | `hand2.py`（3×3 表逐行逐列）、`grad.py`（负梯度）、`hand.py`（改变温度）、`bound.py`（单行损失下界）。结果在同名 `.out`；下界不代表整批可达的最小值。温度 1、0.5、0.1、0.07 时总损失为 0.754、0.499、0.018、0.004。 |
| 玩具 CLIP | `toy.py` 手写对比损失，训练两个投影矩阵；温度可固定或学习。各组日志见下表。 |
| 零样本分类、检索与误判 | `clip_zeroshot.py` 和 `clip_zeroshot.out`。实验没有用 CIFAR-10 的带标签训练样本拟合参数。测试集前 1,000 张，类名、单模板、八模板平均的准确率为 87.6%、89.5%、91.5%。供对照的 CNN（49.8%、141,354 个参数）见 `../2.1-cnn-resnet`，使用训练集前 1 万张，在 CPU 上训练 3 轮。 |
| 原稿配图 | `fig/p_map.py`（路线图）、`fig/f_s1.py`（长颈鹿、共同空间、双编码器）、`fig/f_s2.py`（训练前后、批大小）、`fig/f_new.py`（投影、配对、损失、温度、玩具模型与分类流程）、`fig/f_onecat.py`（猫和熊猫）、`fig/f_search.py`（检索）、`fig/f_ipod.py`（苹果贴字）。公共样式和文字检查在 `fig/base.py`、`fig/chk.py`。 |

`toy.py` 参数顺序是 `N 噪声 [温度] [末次迭代编号]`。温度 0 表示从 0.07 开始学习；迭代从 0 起，含末次。

| `python toy.py` 后接的参数 | 原始日志 | 对照目的 |
| --- | --- | --- |
| `32 1` / `32 1 1.0` | `toy_N32.out` / `toy_N32_T1.out` | 学习温度与固定温度 1 |
| `32 2` / `32 2 1.0` | `toy_N32_noise2.out` / `toy_N32_noise2_T1.out` | 增大噪声，再比温度 |
| `8 2` / `64 2` | `toy_N8_noise2.out` / `toy_N64_noise2.out` | 同为 501 次更新，准确率分别为 0.825、0.923 |
| `8 2 0 4000` | `toy_N8_noise2_4000.out` | 4,001 次更新后为 0.900；接近 N=64 组看过的总对数，但更新次数不同 |

`toy_N32.out` 的 0、500 是更新前的编号，当批损失从 8.118 到 0.012；对应的 100 选 1 准确率（0.012、0.998）和温度（0.071、0.049）在各次更新后测量。矩阵图对比任何更新之前和 501 次更新之后。

熊猫照片与狗句的余弦始终是 0.2269；只有十句时，狗的份额是 0.6139，同时加入熊猫、红苹果、浣熊后降到 0.0002，熊猫占 0.9997。两只猫的四个候选中「two cats」最高（0.5384）；苹果贴字前后 iPod 的份额从 0.0026 升到 0.9818。`clip_zeroshot.out` 中的 100.00 是 `exp(logit_scale)`，模型参数本身约 4.605；`clip_out.json` 的 `logit_scale` 字段沿用旧名，存放的是倍数。

## 复跑原始实验（可选）

从本章目录 `ai-basics/2.3-clip` 运行。ResNet-18 和 `openai/clip-vit-base-patch32` 首次分别下载约 45 MB、600 MB 权重，已下载的模型可复用本地缓存。程序输出打印到终端，保留原始 `.out`。整套检索实验还需要 CIFAR-10 测试集；苹果贴字示例使用 `/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf`（Ubuntu 软件包 `fonts-dejavu-core`）。

```bash
python -m pip install -r ../../requirements.txt
python fixed_class.py giraffe.jpg
python shapes.py giraffe.jpg
python hand2.py
python grad.py
python hand.py
python bound.py
python toy.py 32 1
curl -fL https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz -o data/cifar-10-python.tar.gz
tar -xzf data/cifar-10-python.tar.gz -C data
python clip_zeroshot.py
(cd fig && python p_map.py && python f_s1.py && python f_s2.py && python f_new.py && python f_onecat.py && python f_search.py && python f_ipod.py)
```

`toy.py` 写 `toy_mat_N*_noise*.pt`；`clip_zeroshot.py` 写 `clip_out.json`、`search.npz` 和 `data/apple_ipod.jpg`。这些是生成物，旧绘图脚本会读取它们并将 PNG 写入 `fig/`。

长颈鹿照片由 Giles Laurent 摄，Wikimedia Commons，CC BY-SA 4.0，仓库使用宽 960 像素的缩略图。`data/panda.jpg` 来自 [Grosser Panda.JPG](https://commons.wikimedia.org/wiki/File:Grosser_Panda.JPG)，J. Patrick Fischer 摄，CC BY-SA 3.0；`data/apple.jpg` 来自 [Red Apple.jpg](https://commons.wikimedia.org/wiki/File:Red_Apple.jpg)。沙发猫图直接使用 `data/cats.jpg`（[COCO val2017 #39769](https://cocodataset.org/#explore?id=39769)，DocChewbacca 摄，CC BY-SA 2.0）。三张照片均已入库。
